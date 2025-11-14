"""
Inference script for SMILES property prediction.
"""

import argparse
import torch
from model import SMILESPropertyPredictor
import json
from pathlib import Path


def load_model(checkpoint_path: str, device: torch.device) -> SMILESPropertyPredictor:
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Try to get model config from checkpoint or use defaults
    if "config" in checkpoint:
        config = checkpoint["config"]
        model = SMILESPropertyPredictor(**config)
    else:
        # Default config - adjust if needed
        model = SMILESPropertyPredictor(
            model_name="bert-base-uncased",
            num_properties=1,
        )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    return model


def predict_single(model: SMILESPropertyPredictor, smiles: str, device: torch.device) -> float:
    """
    Predict property for a single SMILES string.
    
    Args:
        model: Trained model
        smiles: SMILES string
        device: Device to run inference on
        
    Returns:
        Predicted property value
    """
    model.eval()
    with torch.no_grad():
        encoded = model.tokenizer(
            smiles,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        
        prediction = model(input_ids=input_ids, attention_mask=attention_mask)
        return prediction.squeeze().cpu().item()


def predict_batch(model: SMILESPropertyPredictor, smiles_list: list, device: torch.device, batch_size: int = 32) -> list:
    """
    Predict properties for a batch of SMILES strings.
    
    Args:
        model: Trained model
        smiles_list: List of SMILES strings
        device: Device to run inference on
        batch_size: Batch size for inference
        
    Returns:
        List of predicted property values
    """
    model.eval()
    predictions = []
    
    for i in range(0, len(smiles_list), batch_size):
        batch_smiles = smiles_list[i:i + batch_size]
        
        encoded = model.tokenizer(
            batch_smiles,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        
        with torch.no_grad():
            batch_predictions = model(input_ids=input_ids, attention_mask=attention_mask)
            predictions.extend(batch_predictions.squeeze().cpu().tolist())
    
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Run inference on SMILES strings")
    
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--smiles", type=str, default=None,
                       help="Single SMILES string to predict")
    parser.add_argument("--input_file", type=str, default=None,
                       help="File with SMILES strings (one per line)")
    parser.add_argument("--output_file", type=str, default=None,
                       help="Output file for predictions")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for inference")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    print("Model loaded successfully")
    
    # Run inference
    if args.smiles:
        # Single prediction
        prediction = predict_single(model, args.smiles, device)
        print(f"SMILES: {args.smiles}")
        print(f"Predicted property: {prediction:.4f}")
        
    elif args.input_file:
        # Batch prediction from file
        with open(args.input_file, "r") as f:
            smiles_list = [line.strip() for line in f if line.strip()]
        
        print(f"Predicting for {len(smiles_list)} SMILES strings...")
        predictions = predict_batch(model, smiles_list, device, args.batch_size)
        
        # Save results
        results = list(zip(smiles_list, predictions))
        
        if args.output_file:
            with open(args.output_file, "w") as f:
                f.write("SMILES,Prediction\n")
                for smiles, pred in results:
                    f.write(f"{smiles},{pred:.6f}\n")
            print(f"Predictions saved to {args.output_file}")
        else:
            # Print results
            for smiles, pred in results:
                print(f"{smiles}: {pred:.4f}")
    else:
        print("Please provide either --smiles or --input_file")
        return


if __name__ == "__main__":
    main()

