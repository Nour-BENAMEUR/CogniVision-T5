import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from transformers import T5TokenizerFast
from lavis.models.blip2_models.blip2 import Blip2Base
from eva_vit_3d import create_eva_vit_g
from torch.nn import functional as F
from lavis.models.blip2_models.modeling_t5 import T5Config, T5ForConditionalGeneration
from projection_layer import EnhancedMultimodalProjection
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="fairscale.*")

class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)

class MedBLIPReportGeneratorT5SingleModality(Blip2Base):
    def __init__(
        self,
        modality="mri",
        vit_model="eva_clip_g",
        img_size=(128,128,128),
        patch_size=(16,16,16),
        drop_path_rate=0.4,
        use_grad_checkpoint=True,
        vit_precision="fp32",
        freeze_vit=True,
        num_query_token=128,
        t5_model="google/flan-t5-base",
        max_txt_len=512,
        embed_dim=768,
    ):
        super().__init__()
        
        self.modality = modality
        print(f"Initializing MedBLIP for {modality.upper()}-only ablation study")

        # 1. Initialisation des composants visuels
        self.visual_encoder = create_eva_vit_g(
            img_size=img_size,
            patch_size=patch_size,
            pretrained=True,
            precision=vit_precision,
            drop_path_rate=drop_path_rate,
            use_checkpoint=use_grad_checkpoint
        )
        
        if not hasattr(self.visual_encoder, 'num_features'):
            self.visual_encoder.num_features = self.visual_encoder.embed_dim

        self.ln_vision = LayerNorm(self.visual_encoder.num_features)

        # 2. Initialisation Q-Former
        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, self.visual_encoder.num_features
        )
        self.Qformer.cls = None

        # 3. Initialisation T5
        self.tokenizer = T5TokenizerFast.from_pretrained(t5_model)
        t5_config = T5Config.from_pretrained(t5_model)
        t5_config.dense_act_fn = "gelu"
        self.t5_model = T5ForConditionalGeneration.from_pretrained(
            t5_model,
            config=t5_config,
            torch_dtype=torch.float32
        )

        # 4. Initialisation de la couche de projection
        self.proj = EnhancedMultimodalProjection(
            qformer_dim=768,
            t5_dim=768,  
            hidden_dim=1024,
            num_attention_heads=8,
            num_fusion_layers=2,
            dropout=0.2
        )

        self.max_txt_len = max_txt_len

        if freeze_vit:
            for param in self.visual_encoder.parameters():
                param.requires_grad = False
            # Dégeler les derniers blocs
            for block in self.visual_encoder.blocks[-4:]:
                for param in block.parameters():
                    param.requires_grad = True

        # Configurer les gradients pour les autres composants
        self.query_tokens.requires_grad = True
        
        # Configurer les gradients T5
        for i, layer in enumerate(self.t5_model.encoder.block):
            layer.requires_grad_(i >= 6)  # Unfreeze last 6/12 layers

        for i, layer in enumerate(self.t5_model.decoder.block):
            layer.requires_grad_(i >= 3)  # Unfreeze last 3/12 layers

        # Vérification finale
        self._verify_initialization()

    def _verify_initialization(self):
        print(f"\n VÉRIFICATION - Modèle {self.modality.upper()}-only")
        print("="*50)
        
        # Visual encoder
        visual_params = list(self.visual_encoder.parameters())
        if visual_params:
            visual_count = sum(p.numel() for p in visual_params)
            print(f"✅ Visual encoder: {visual_count:,} paramètres")
        
        # Projection layer
        proj_params = list(self.proj.parameters())
        if proj_params:
            proj_count = sum(p.numel() for p in proj_params)
            print(f"✅ Projection layer: {proj_count:,} paramètres")
        
        # T5 model
        t5_params = list(self.t5_model.parameters())
        if t5_params:
            t5_count = sum(p.numel() for p in t5_params)
            print(f"✅ T5 model: {t5_count:,} paramètres")
        
        print("="*50)

    def forward(self, samples, generate=False):
        # 1. Préparation robuste de l'image MRI
        if self.modality == "mri":
            image = samples["mri"].to(self.device).float()
        else:
            raise ValueError(f"Unknown modality: {self.modality}")
        
        # Nettoyage agressif des valeurs
        image = torch.nan_to_num(image, nan=0.0, posinf=3.0, neginf=-3.0)
        image = torch.clamp(image, -3, 3)
        
        # Vérification après nettoyage
        if torch.isnan(image).any() or torch.isinf(image).any():
            print("🚨 Valeurs invalides persistantes dans MRI, remplacement par zéros")
            image = torch.zeros_like(image)
        
        clinical_text = samples["clinical_text"]
        reports = samples.get("reports", [""])

        # 2. Encodage visuel avec stabilisation numérique
        try:
            with torch.cuda.amp.autocast(enabled=False):
                image_feats = self.visual_encoder(image)
                image_feats = self.ln_vision(image_feats)
                image_feats = torch.clamp(image_feats, -5, 5)
                
                # Vérification des features
                if torch.isnan(image_feats).any() or torch.isinf(image_feats).any():
                    print("🚨 NaN/Inf dans image_feats, réinitialisation...")
                    image_feats = torch.zeros_like(image_feats)
                    
        except Exception as e:
            print(f"Erreur encodeur visuel: {e}")
            return {"loss": torch.tensor(2.0, device=self.device, requires_grad=True)}

        # 3. Q-Former avec gestion d'erreur améliorée
        try:
            query_tokens = self.query_tokens.expand(image_feats.shape[0], -1, -1)
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_feats,
                return_dict=True
            )
            
            # Projection avec vérification
            img_feats, _ = self.proj(query_output.last_hidden_state)
            img_feats = torch.clamp(img_feats, -5, 5)
            
            # Vérification finale
            if torch.isnan(img_feats).any():
                print("🚨 NaN après projection, utilisation de fallback")
                img_feats = torch.zeros_like(img_feats)
                
        except Exception as e:
            print(f"Erreur Q-Former: {e}")
            return {"loss": torch.tensor(2.0, device=self.device, requires_grad=True)}

        # 4. Tokenization et traitement T5
        try:
            clinical_tokens = self.tokenizer(
                clinical_text,
                padding="max_length",
                truncation=True,
                max_length=self.max_txt_len // 2,
                return_tensors="pt"
            ).to(self.device)

            if not generate:
                report_tokens = self.tokenizer(
                    reports,
                    padding="longest",
                    truncation=True,
                    max_length=self.max_txt_len // 2,
                    return_tensors="pt"
                ).to(self.device)

            # Embeddings textuels avec vérification
            txt_embeds = self.t5_model.encoder.embed_tokens(clinical_tokens.input_ids)
            
            # Vérification avant concaténation
            if torch.isnan(txt_embeds).any() or torch.isnan(img_feats).any():
                print("🚨 NaN détecté dans les embeddings")
                txt_embeds = torch.nan_to_num(txt_embeds, nan=0.0)
                img_feats = torch.nan_to_num(img_feats, nan=0.0)
            
            # Concaténation avec ratios équilibrés (comme le baseline)
            inputs_embeds = torch.cat([img_feats, txt_embeds], dim=1)
            attention_mask = torch.cat([
                torch.ones(img_feats.shape[:2], dtype=torch.long, device=self.device),
                clinical_tokens.attention_mask
            ], dim=1)

            if generate:
                # Génération avec paramètres stables (comme le baseline)
                generated_ids = self.t5_model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    do_sample=False,  # Désactiver l'échantillonnage initialement
                    max_new_tokens=200,
                    num_beams=3,
                    temperature=1.0,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id
                )
                predictions = self.tokenizer.batch_decode(
                    generated_ids,
                    skip_special_tokens=True
                )
                return {"predictions": predictions}
            else:
                labels = report_tokens.input_ids.masked_fill(
                    report_tokens.input_ids == self.tokenizer.pad_token_id, -100
                )
                
                # Forward T5 avec gestion d'erreur
                outputs = self.t5_model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_dict=True
                )
                
                # Vérification et stabilisation de la loss
                if torch.isnan(outputs.loss) or torch.isinf(outputs.loss):
                    print("🚨 Loss NaN/Inf, utilisation de fallback")
                    return {"loss": torch.tensor(2.0, device=self.device, requires_grad=True)}
                    
                return {"loss": outputs.loss}

        except Exception as e:
            print(f"Erreur T5: {e}")
            return {"loss": torch.tensor(2.0, device=self.device, requires_grad=True)}
    @torch.no_grad()
    def generate_report(self, samples, max_new_tokens=300, temperature=0.8):
        if self.modality == "mri":
            image = samples["mri"].to(self.device)
        elif self.modality == "pet":
            image = samples["pet"].to(self.device)
        else:
            raise ValueError(f"Unknown modality: {self.modality}")
            
        clinical_text = samples["clinical_text"]

        with autocast(enabled=self.t5_model.dtype == torch.float16):
            image_feats = self.ln_vision(self.visual_encoder(image))

            # Q-Former processing - single modality
            query_tokens = self.query_tokens.expand(image_feats.shape[0], -1, -1)
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_feats,
                return_dict=True
            )
            img_feats, _ = self.proj(query_output.last_hidden_state)

        # Tokenize clinical context
        clinical_tokens = self.tokenizer(
            clinical_text,
            padding="longest",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt"
        ).to(self.device)

        # Combine image features and clinical text
        inputs_embeds = self.t5_model.encoder.embed_tokens(clinical_tokens.input_ids)
        inputs_embeds = torch.cat([img_feats, inputs_embeds], dim=1)
        attention_mask = torch.cat([
            torch.ones(img_feats.shape[:2], dtype=torch.long, device=self.device),
            clinical_tokens.attention_mask
        ], dim=1)

        # Generate report
        generated_ids = self.t5_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id
        )

        reports = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

        formatted_reports = [self._format_report(r) for r in reports]
        return formatted_reports

    def _format_report(self, raw_text: str):
            return raw_text.strip()        
    @property
    def device(self):
        return next(self.parameters()).device
