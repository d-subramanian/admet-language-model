"""
Training script for SMILES property prediction model.
"""

import argparse
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup
import numpy as np
from tqdm import tqdm
import wandb

from model import SMILESPropertyPredictor
from data_utils import load_huggingface_dataset, filter_valid_smiles


class SMILESDataset(Dataset):
    """
    Dataset for SMILES strings and their properties.
    """
    
    def __init__(
        self,
        smiles: list,
        properties: list,
        tokenizer,
        max_length: int = 512,
    ):
        self.smiles = smiles
        self.properties = properties
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.smiles)
    
    def __getitem__(self, idx):
        smiles = str(self.smiles[idx])
        property_value = float(self.properties[idx])
        
        # Tokenize SMILES
        encoded = self.tokenizer(
            smiles,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(property_value, dtype=torch.float32),
        }




def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    device: torch.device,
    use_wandb: bool = False,
) -> Dict[str, float]:
    """
    Train for one epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        
        # Forward pass
        predictions = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = nn.MSELoss()(predictions.squeeze(), labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if scheduler:
            scheduler.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({"loss": loss.item()})
        
        if use_wandb:
            wandb.log({"batch_loss": loss.item()})
    
    avg_loss = total_loss / num_batches
    return {"train_loss": avg_loss}


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate the model.
    """
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_labels = []
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            predictions = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = nn.MSELoss()(predictions.squeeze(), labels)
            
            total_loss += loss.item()
            num_batches += 1
            
            all_predictions.extend(predictions.squeeze().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / num_batches
    
    # Calculate metrics
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    mae = np.mean(np.abs(all_predictions - all_labels))
    rmse = np.sqrt(np.mean((all_predictions - all_labels) ** 2))
    
    # R² score
    ss_res = np.sum((all_labels - all_predictions) ** 2)
    ss_tot = np.sum((all_labels - np.mean(all_labels)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    return {
        "val_loss": avg_loss,
        "val_mae": mae,
        "val_rmse": rmse,
        "val_r2": r2,
    }


def main():
    parser = argparse.ArgumentParser(description="Train SMILES property prediction model")
    
    # Data arguments
    parser.add_argument("--dataset_name", type=str, required=True,
                       help="HuggingFace dataset name")
    parser.add_argument("--smiles_column", type=str, default="SMILES",
                       help="Name of SMILES column in dataset")
    parser.add_argument("--property_column", type=str, default="property",
                       help="Name of property column in dataset")
    parser.add_argument("--train_split", type=str, default="train",
                       help="Training split name")
    parser.add_argument("--val_split", type=str, default="validation",
                       help="Validation split name")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, default="bert-base-uncased",
                       help="HuggingFace model name for backbone")
    parser.add_argument("--num_properties", type=int, default=1,
                       help="Number of properties to predict")
    parser.add_argument("--freeze_backbone", action="store_true",
                       help="Freeze the language model backbone")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=10,
                       help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                       help="Learning rate")
    parser.add_argument("--max_length", type=int, default=512,
                       help="Maximum sequence length")
    parser.add_argument("--warmup_steps", type=int, default=100,
                       help="Number of warmup steps")
    parser.add_argument("--dropout", type=float, default=0.1,
                       help="Dropout rate")
    
    # Other arguments
    parser.add_argument("--output_dir", type=str, default="./checkpoints",
                       help="Output directory for checkpoints")
    parser.add_argument("--save_steps", type=int, default=1000,
                       help="Save checkpoint every N steps")
    parser.add_argument("--use_wandb", action="store_true",
                       help="Use Weights & Biases for logging")
    parser.add_argument("--wandb_project", type=str, default="smiles-property-prediction",
                       help="W&B project name")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize wandb if requested
    if args.use_wandb:
        wandb.init(project=args.wandb_project, config=vars(args))
    
    # Load datasets
    print("Loading training data...")
    train_smiles, train_properties = load_huggingface_dataset(
        args.dataset_name,
        smiles_column=args.smiles_column,
        property_column=args.property_column,
        split=args.train_split,
    )
    
    # Filter valid SMILES
    train_smiles, train_properties = filter_valid_smiles(train_smiles, train_properties)
    
    print("Loading validation data...")
    try:
        val_smiles, val_properties = load_huggingface_dataset(
            args.dataset_name,
            smiles_column=args.smiles_column,
            property_column=args.property_column,
            split=args.val_split,
        )
        val_smiles, val_properties = filter_valid_smiles(val_smiles, val_properties)
    except:
        print(f"Validation split '{args.val_split}' not found. Using 10% of training data for validation.")
        split_idx = int(0.9 * len(train_smiles))
        val_smiles = train_smiles[split_idx:]
        val_properties = train_properties[split_idx:]
        train_smiles = train_smiles[:split_idx]
        train_properties = train_properties[:split_idx]
    
    # Initialize model
    print(f"Initializing model: {args.model_name}")
    model = SMILESPropertyPredictor(
        model_name=args.model_name,
        num_properties=args.num_properties,
        dropout=args.dropout,
        freeze_backbone=args.freeze_backbone,
    )
    model.to(device)
    
    # Create datasets
    train_dataset = SMILESDataset(
        train_smiles,
        train_properties,
        model.tokenizer,
        max_length=args.max_length,
    )
    val_dataset = SMILESDataset(
        val_smiles,
        val_properties,
        model.tokenizer,
        max_length=args.max_length,
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
    )
    
    # Setup optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
    )
    
    total_steps = len(train_loader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
    )
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    
    # Training loop
    best_val_loss = float("inf")
    
    for epoch in range(args.num_epochs):
        print(f"\nEpoch {epoch + 1}/{args.num_epochs}")
        
        # Train
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            use_wandb=args.use_wandb,
        )
        
        # Evaluate
        val_metrics = evaluate(model, val_loader, device)
        
        # Print metrics
        print(f"Train Loss: {train_metrics['train_loss']:.4f}")
        print(f"Val Loss: {val_metrics['val_loss']:.4f}")
        print(f"Val MAE: {val_metrics['val_mae']:.4f}")
        print(f"Val RMSE: {val_metrics['val_rmse']:.4f}")
        print(f"Val R²: {val_metrics['val_r2']:.4f}")
        
        # Log to wandb
        if args.use_wandb:
            metrics = {**train_metrics, **val_metrics, "epoch": epoch + 1}
            wandb.log(metrics)
        
        # Save checkpoint
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            checkpoint_path = os.path.join(args.output_dir, "best_model.pt")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_metrics["val_loss"],
                "val_metrics": val_metrics,
                "config": {
                    "model_name": args.model_name,
                    "num_properties": args.num_properties,
                    "dropout": args.dropout,
                    "freeze_backbone": args.freeze_backbone,
                },
            }, checkpoint_path)
            print(f"Saved best model to {checkpoint_path}")
        
        # Save periodic checkpoint
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch + 1}.pt")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_metrics["val_loss"],
                "val_metrics": val_metrics,
                "config": {
                    "model_name": args.model_name,
                    "num_properties": args.num_properties,
                    "dropout": args.dropout,
                    "freeze_backbone": args.freeze_backbone,
                },
            }, checkpoint_path)
    
    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()

