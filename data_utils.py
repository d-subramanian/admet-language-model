"""
Utility functions for loading and preprocessing SMILES data.
"""

from typing import List, Tuple, Optional, Dict, Any
from datasets import load_dataset, Dataset
import pandas as pd
import numpy as np


def load_huggingface_dataset(
    dataset_name: str,
    smiles_column: str = "SMILES",
    property_column: str = "property",
    split: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[List[str], List[float]]:
    """
    Load a dataset from HuggingFace and extract SMILES and properties.
    
    Args:
        dataset_name: Name of the HuggingFace dataset
        smiles_column: Name of the column containing SMILES strings
        property_column: Name of the column containing property values
        split: Dataset split to load (if None, returns all splits)
        cache_dir: Directory to cache the dataset
        
    Returns:
        Tuple of (smiles_list, properties_list)
    """
    print(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    
    if split is None:
        # Use the first available split
        split = list(dataset.keys())[0]
        print(f"No split specified, using: {split}")
    
    if split in dataset:
        data = dataset[split]
    else:
        raise ValueError(f"Split '{split}' not found in dataset. Available splits: {list(dataset.keys())}")
    
    smiles = data[smiles_column]
    properties = data[property_column]
    
    # Filter out None values and invalid entries
    valid_indices = []
    for i, (s, p) in enumerate(zip(smiles, properties)):
        if s is not None and p is not None:
            try:
                float(p)  # Check if property can be converted to float
                if isinstance(s, str) and len(s) > 0:
                    valid_indices.append(i)
            except (ValueError, TypeError):
                continue
    
    smiles = [smiles[i] for i in valid_indices]
    properties = [float(properties[i]) for i in valid_indices]
    
    print(f"Loaded {len(smiles)} valid samples from split '{split}'")
    return smiles, properties


def load_from_csv(
    file_path: str,
    smiles_column: str = "SMILES",
    property_column: str = "property",
) -> Tuple[List[str], List[float]]:
    """
    Load SMILES and properties from a CSV file.
    
    Args:
        file_path: Path to CSV file
        smiles_column: Name of SMILES column
        property_column: Name of property column
        
    Returns:
        Tuple of (smiles_list, properties_list)
    """
    df = pd.read_csv(file_path)
    
    if smiles_column not in df.columns:
        raise ValueError(f"Column '{smiles_column}' not found in CSV. Available columns: {list(df.columns)}")
    if property_column not in df.columns:
        raise ValueError(f"Column '{property_column}' not found in CSV. Available columns: {list(df.columns)}")
    
    # Filter out invalid entries
    df = df.dropna(subset=[smiles_column, property_column])
    df = df[df[smiles_column].astype(str).str.len() > 0]
    
    smiles = df[smiles_column].tolist()
    properties = df[property_column].astype(float).tolist()
    
    print(f"Loaded {len(smiles)} samples from {file_path}")
    return smiles, properties


def validate_smiles(smiles: str) -> bool:
    """
    Basic validation of SMILES string.
    
    Args:
        smiles: SMILES string to validate
        
    Returns:
        True if SMILES appears valid, False otherwise
    """
    if not isinstance(smiles, str) or len(smiles) == 0:
        return False
    
    # Basic checks: should contain alphanumeric characters and common SMILES symbols
    valid_chars = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789()[]=#+-.@/\\")
    if not all(c in valid_chars or c.isspace() for c in smiles):
        return False
    
    # Should have at least one letter (atom)
    if not any(c.isalpha() for c in smiles):
        return False
    
    return True


def filter_valid_smiles(smiles_list: List[str], properties_list: List[float]) -> Tuple[List[str], List[float]]:
    """
    Filter out invalid SMILES strings and their corresponding properties.
    
    Args:
        smiles_list: List of SMILES strings
        properties_list: List of property values
        
    Returns:
        Filtered tuple of (smiles_list, properties_list)
    """
    valid_indices = [
        i for i, smiles in enumerate(smiles_list)
        if validate_smiles(smiles)
    ]
    
    filtered_smiles = [smiles_list[i] for i in valid_indices]
    filtered_properties = [properties_list[i] for i in valid_indices]
    
    print(f"Filtered {len(smiles_list)} -> {len(filtered_smiles)} valid SMILES")
    return filtered_smiles, filtered_properties


def get_dataset_info(dataset_name: str, cache_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Get information about a HuggingFace dataset.
    
    Args:
        dataset_name: Name of the HuggingFace dataset
        cache_dir: Directory to cache the dataset
        
    Returns:
        Dictionary with dataset information
    """
    dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    
    info = {
        "name": dataset_name,
        "splits": list(dataset.keys()),
        "features": {},
    }
    
    # Get features from first split
    if len(dataset) > 0:
        first_split = list(dataset.keys())[0]
        info["features"] = dataset[first_split].features
        info["num_examples"] = {split: len(dataset[split]) for split in dataset.keys()}
    
    return info

