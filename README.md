# SMILES Property Prediction with Language Models

A PyTorch-based framework for training language models on SMILES strings to predict molecular properties. This project uses transformer-based language models (e.g., BERT) as backbones to encode SMILES strings and predict molecular properties.

## Features

- **LLM-based Architecture**: Uses pre-trained language models (BERT, SciBERT, etc.) as backbones
- **HuggingFace Integration**: Easy loading of molecular property datasets from HuggingFace
- **Flexible Training**: Configurable training with support for multiple properties
- **Inference Script**: Easy-to-use inference for single or batch predictions
- **Data Validation**: Built-in SMILES validation and filtering

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd admet-language-model
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Training a Model

Train a model on a HuggingFace dataset:

```bash
python train.py \
    --dataset_name "your-dataset-name" \
    --smiles_column "SMILES" \
    --property_column "property" \
    --model_name "bert-base-uncased" \
    --batch_size 32 \
    --num_epochs 10 \
    --learning_rate 2e-5 \
    --output_dir "./checkpoints"
```

### Example with a Real Dataset

For example, to train on a molecular property dataset:

```bash
python train.py \
    --dataset_name "chembl/chembl_29" \
    --smiles_column "canonical_smiles" \
    --property_column "molecular_weight" \
    --train_split "train" \
    --val_split "validation" \
    --model_name "scibert-scivocab-uncased" \
    --batch_size 16 \
    --num_epochs 20 \
    --learning_rate 2e-5 \
    --output_dir "./checkpoints/chembl_mw"
```

### Running Inference

Predict properties for a single SMILES string:

```bash
python inference.py \
    --checkpoint "./checkpoints/best_model.pt" \
    --smiles "CCO"
```

Predict properties for a batch of SMILES strings from a file:

```bash
python inference.py \
    --checkpoint "./checkpoints/best_model.pt" \
    --input_file "smiles.txt" \
    --output_file "predictions.csv" \
    --batch_size 32
```

## Project Structure

```
admet-language-model/
├── model.py              # Model architecture (SMILESPropertyPredictor)
├── train.py              # Training script
├── inference.py          # Inference script
├── data_utils.py         # Data loading and preprocessing utilities
├── config.json           # Example configuration file
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Model Architecture

The `SMILESPropertyPredictor` model consists of:

1. **Language Model Backbone**: A pre-trained transformer (BERT, SciBERT, etc.) that encodes SMILES strings
2. **Pooling Layer**: Extracts a fixed-size representation (using [CLS] token or mean pooling)
3. **Prediction Head**: A multi-layer perceptron that maps the representation to property values

### Key Features:

- Supports any HuggingFace transformer model
- Configurable number of output properties
- Optional freezing of the backbone for fine-tuning
- Dropout regularization

## Training Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--dataset_name` | HuggingFace dataset name | Required |
| `--smiles_column` | Column name for SMILES strings | "SMILES" |
| `--property_column` | Column name for property values | "property" |
| `--model_name` | HuggingFace model name | "bert-base-uncased" |
| `--batch_size` | Training batch size | 32 |
| `--num_epochs` | Number of training epochs | 10 |
| `--learning_rate` | Learning rate | 2e-5 |
| `--max_length` | Maximum sequence length | 512 |
| `--freeze_backbone` | Freeze the language model backbone | False |
| `--use_wandb` | Use Weights & Biases logging | False |

## Data Format

The training script expects datasets with:
- A column containing SMILES strings
- A column containing numerical property values

### HuggingFace Datasets

The script automatically loads datasets from HuggingFace. Make sure your dataset has the specified column names.

### CSV Files

You can also use CSV files by modifying the data loading code in `train.py` to use `load_from_csv` from `data_utils.py`.

## Model Checkpoints

Checkpoints are saved in the output directory with:
- `best_model.pt`: Best model based on validation loss
- `checkpoint_epoch_N.pt`: Periodic checkpoints every 5 epochs
- `config.json`: Training configuration

## Evaluation Metrics

The model reports:
- **MSE Loss**: Mean squared error
- **MAE**: Mean absolute error
- **RMSE**: Root mean squared error
- **R²**: Coefficient of determination

## Tips for Better Performance

1. **Model Selection**: Use domain-specific models like `scibert-scivocab-uncased` for better performance on scientific text
2. **Freeze Backbone**: Start with `--freeze_backbone` for faster training, then unfreeze for fine-tuning
3. **Learning Rate**: Use lower learning rates (1e-5 to 5e-5) for fine-tuning pre-trained models
4. **Batch Size**: Adjust based on GPU memory; larger batches often help with stability
5. **Data Quality**: Ensure SMILES strings are valid and property values are normalized if needed

## Example Use Cases

- **ADMET Properties**: Predict absorption, distribution, metabolism, excretion, toxicity
- **Molecular Weight**: Predict molecular weight from SMILES
- **LogP**: Predict lipophilicity
- **Solubility**: Predict aqueous solubility
- **Bioactivity**: Predict binding affinity or IC50 values

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- Datasets 2.14+
- CUDA (optional, for GPU acceleration)

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{admet_language_model,
  title = {SMILES Property Prediction with Language Models},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/yourusername/admet-language-model}
}
```

