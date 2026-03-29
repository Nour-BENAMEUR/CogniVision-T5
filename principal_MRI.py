import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from t5_MRI_modality import MedBLIPReportGeneratorT5SingleModality
from mri_dataset import ImageTextContrastiveDatasetMRI, ImageTextContrastiveCollatorMRI
from mri_dataset import ZeroShotImageDatasetMRI, ZeroShotImageCollator
from trainer_MRI_modality import Trainer  

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'

def get_dataloaders(train_config, modality="mri"):
    traindata = ImageTextContrastiveDatasetMRI(
        csv_path=r"E:\data_nour\train_all.csv")
    trainloader = DataLoader(
        traindata,
        batch_size=train_config['train_batch_size'],
        collate_fn=ImageTextContrastiveCollatorMRI(),  
        shuffle=True,
        pin_memory=True,
        num_workers=2,
        drop_last=True
    )

    valdata = ZeroShotImageDatasetMRI(
        csv_path=r"E:\data_nour\val_all.csv",
        )
    valloader = DataLoader(
        valdata,
        batch_size=train_config['eval_batch_size'],
        collate_fn=ZeroShotImageCollator(),  
        shuffle=False,
        pin_memory=True,
        num_workers=2,
    )

    return trainloader, valloader

def train_single_modality_model(model, trainloader, valloader, config, output_path):
    model.cuda()
    
    trainer = Trainer()
    trainer.train(
        model=model,
        dataloader=trainloader,
        eval_dataloader=valloader,
        warmup_ratio=config['warmup'],
        epochs=config['num_epochs'],
        optimizer_params={'lr': config['lr']},
        output_path=output_path,
        weight_decay=config['weight_decay'],
        accumulation_steps=config['accumulation_steps'],
        use_amp=False,  
    )

def main():
    set_seed(42)
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    modality = "mri"
    print(f" Starting {modality.upper()}-only ablation study")

    train_config = {
        'num_epochs': 50,
        'use_amp': False,  
        'warmup': 0.1,
        'lr': 5e-5,  
        'weight_decay': 0.01,
        'train_batch_size': 5, 
        'eval_batch_size': 6,
        'accumulation_steps': 4,  
        'gradient_clip': 1.0,
        'eval_steps': 100,
        'lr_scheduler': 'linear',  
        'warmup_steps': 1000,                   
        'temperature': 0.7,            
        'repetition_penalty': 1.5,     
        'max_new_tokens': 200,
        'gradient_accumulation_steps': 2,
        'save_steps': 1000,
    }

    trainloader, valloader = get_dataloaders(train_config, modality=modality)

    print(f" Initializing {modality.upper()}-only MedBLIP model...")
    
    model = MedBLIPReportGeneratorT5SingleModality(
        modality=modality,
        t5_model="google/flan-t5-base",
    )
    
    output_path = f"E:/data_nour/checkpoints/ablation_{modality}_only"
    train_single_modality_model(model, trainloader, valloader, train_config, output_path)
    
    print(f"✅ {modality.upper()}-only training completed!")
    print(f"📁 Model saved in: {output_path}")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()