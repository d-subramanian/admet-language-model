"""
SMILES-based property prediction model using a language model backbone.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig
from typing import Optional, Dict, Any


class SMILESPropertyPredictor(nn.Module):
    """
    A model that uses a language model to encode SMILES strings and predict molecular properties.
    
    Args:
        model_name: HuggingFace model name (e.g., 'bert-base-uncased', 'scibert-scivocab-uncased')
        num_properties: Number of property values to predict
        dropout: Dropout rate for the prediction head
        freeze_backbone: Whether to freeze the language model backbone
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_properties: int = 1,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_properties = num_properties
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add special tokens if not present (for SMILES)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        
        # Load the language model backbone
        self.backbone = AutoModel.from_pretrained(model_name)
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Get hidden size from config
        config = AutoConfig.from_pretrained(model_name)
        hidden_size = config.hidden_size
        
        # Prediction head
        self.dropout = nn.Dropout(dropout)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_properties)
        )
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Tokenized SMILES strings [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Property predictions [batch_size, num_properties]
        """
        # Get embeddings from backbone
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        # Use [CLS] token or mean pooling
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            # Mean pooling over sequence length
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                sum_embeddings = torch.sum(outputs.last_hidden_state * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                pooled = sum_embeddings / sum_mask
            else:
                pooled = outputs.last_hidden_state.mean(dim=1)
        
        # Apply dropout and predict
        pooled = self.dropout(pooled)
        predictions = self.predictor(pooled)
        
        return predictions
    
    def encode_smiles(self, smiles: str) -> torch.Tensor:
        """
        Encode a SMILES string into a vector representation.
        
        Args:
            smiles: SMILES string
            
        Returns:
            Encoded representation [hidden_size]
        """
        self.eval()
        with torch.no_grad():
            encoded = self.tokenizer(
                smiles,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            
            outputs = self.backbone(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            )
            
            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                return outputs.pooler_output.squeeze(0)
            else:
                # Mean pooling
                return outputs.last_hidden_state.mean(dim=1).squeeze(0)

