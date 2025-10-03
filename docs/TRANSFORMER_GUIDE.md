# Transformer Fine-tuning Guide

## Overview

`src/train_transformer.py` fine-tunes pre-trained transformer models for stance classification using HuggingFace Transformers. This provides a more powerful alternative to the TF-IDF + Logistic Regression baseline.

## Quick Start

### Basic Usage (DistilRoBERTa)
```bash
python src/train_transformer.py \
  --labeled_csv data/labels/labels_labeled.csv \
  --model_name distilroberta-base \
  --output_dir models/transformer \
  --epochs 4 \
  --batch_size 16
```

### Advanced Usage (DeBERTa-v3)
```bash
python src/train_transformer.py \
  --labeled_csv data/labels/labels_labeled.csv \
  --model_name microsoft/deberta-v3-base \
  --output_dir models/deberta \
  --max_length 256 \
  --batch_size 8 \
  --lr 2e-5 \
  --epochs 5 \
  --patience 3 \
  --class_weight balanced
```

## Model Recommendations

### DistilRoBERTa-base (Recommended for Quick Training)
- **Size**: 82M parameters
- **Speed**: Fast training & inference
- **Performance**: Good balance of speed and accuracy
- **Use case**: Quick experiments, limited compute
- **Batch size**: 16-32
- **Memory**: ~6GB GPU

### DeBERTa-v3-base (Recommended for Best Performance)
- **Size**: 184M parameters
- **Speed**: Slower but more accurate
- **Performance**: State-of-the-art on many NLP tasks
- **Use case**: Production models, best F1 scores
- **Batch size**: 8-16
- **Memory**: ~10GB GPU

### RoBERTa-base (Alternative)
- **Size**: 125M parameters
- **Speed**: Medium
- **Performance**: Excellent general-purpose model
- **Use case**: Robust baseline

## Command Line Arguments

### Required
- `--labeled_csv`: Path to labeled CSV (comment_id, body_clean, label)

### Model Configuration
- `--model_name`: HuggingFace model identifier (default: `distilroberta-base`)
- `--output_dir`: Directory for checkpoints (default: `models/transformer`)
- `--max_length`: Max sequence length (default: 196)

### Training Parameters
- `--batch_size`: Training batch size (default: 16)
- `--lr`: Learning rate (default: 3e-5)
- `--epochs`: Number of training epochs (default: 4)
- `--weight_decay`: L2 regularization (default: 0.01)
- `--patience`: Early stopping patience (default: 2)

### Data Splitting
- `--val_ratio`: Validation set ratio (default: 0.15)
- `--test_ratio`: Test set ratio (default: 0.15)

### Class Balancing
- `--class_weight`: Class weighting (`balanced` or `none`, default: `balanced`)
  - `balanced`: Computes inverse frequency weights for minority classes
  - `none`: No weighting (standard cross-entropy loss)

### Output Paths
- `--report_out`: JSON metrics file (default: `data/metrics/transformer_report.json`)
- `--cm_out`: Confusion matrix PNG (default: `data/metrics/transformer_confusion.png`)

## Expected Performance

### With Balanced Data (600+ samples, 200 per class)

| Model | Macro F1 | Accuracy | Training Time (GPU) |
|-------|----------|----------|---------------------|
| TF-IDF + LogReg | 0.65-0.70 | 0.68-0.72 | 1-2 min |
| DistilRoBERTa | 0.72-0.78 | 0.75-0.80 | 10-15 min |
| DeBERTa-v3 | 0.75-0.82 | 0.78-0.84 | 20-30 min |

*Training times estimated for NVIDIA RTX 3060 or similar*

## Features

### Automatic Features
- ✅ Stratified train/val/test splits (deterministic seeding)
- ✅ Early stopping on validation macro F1
- ✅ Best checkpoint selection and saving
- ✅ Mixed precision training (FP16) on GPU
- ✅ Automatic device placement (GPU/CPU)
- ✅ Class weighting for imbalanced data
- ✅ Per-class and macro metrics

### Outputs
1. **Best Model** (`models/transformer/best/`)
   - `pytorch_model.bin`: Fine-tuned weights
   - `config.json`: Model configuration
   - `tokenizer files`: For inference

2. **Metrics Report** (`data/metrics/transformer_report.json`)
   - Model parameters
   - Data split details
   - Validation & test metrics
   - Per-class precision/recall/F1

3. **Confusion Matrix** (`data/metrics/transformer_confusion.png`)
   - Visual performance analysis
   - Test set predictions

## Hardware Requirements

### Minimum (CPU Only)
- **RAM**: 8GB
- **Storage**: 2GB
- **Training time**: 2-4 hours (4 epochs)

### Recommended (GPU)
- **GPU**: NVIDIA GTX 1660 or better (6GB+ VRAM)
- **RAM**: 16GB
- **Storage**: 5GB
- **Training time**: 10-30 minutes (4 epochs)

### Cloud Options
- **Google Colab**: Free T4 GPU (15GB VRAM)
- **Kaggle Notebooks**: Free P100 GPU (16GB VRAM)
- **AWS SageMaker**: ml.g4dn.xlarge (16GB VRAM)

## Tips for Best Results

### 1. Data Quality
- Ensure at least 600 labeled samples (200 per class)
- Check label balance in training set
- Remove noisy/ambiguous labels

### 2. Hyperparameter Tuning
- Start with default parameters
- If overfitting (val F1 < train F1):
  - Increase weight_decay (0.01 → 0.05)
  - Decrease lr (3e-5 → 2e-5)
  - Add more data
- If underfitting (low train F1):
  - Increase lr (3e-5 → 5e-5)
  - Train more epochs
  - Use larger model (DeBERTa)

### 3. Class Imbalance
- Always use `--class_weight balanced` if classes are imbalanced
- Check confusion matrix to identify problem classes
- Consider oversampling minority classes in data preparation

### 4. Sequence Length
- Default 196 works well for Reddit comments
- If comments are longer, increase to 256 or 384
- Longer sequences = more memory + slower training

### 5. Batch Size
- Use largest batch size that fits in memory
- GPU memory issues? Reduce batch size: 16 → 8 → 4
- Smaller batches = slower training but same final performance

## Troubleshooting

### Out of Memory (OOM) Error
```bash
# Reduce batch size
--batch_size 8

# Reduce sequence length
--max_length 128

# Use smaller model
--model_name distilroberta-base
```

### Training Too Slow
```bash
# Use smaller model
--model_name distilroberta-base

# Reduce max_length
--max_length 128

# Enable GPU (auto-detected)
```

### Poor Performance
1. Check data quality: `data/labels/labels_labeled.csv`
2. Verify label distribution is balanced
3. Try different models: DeBERTa > RoBERTa > DistilRoBERTa
4. Tune learning rate: 2e-5, 3e-5, 5e-5
5. Train longer: increase epochs and patience

### CUDA Not Available
- Script automatically falls back to CPU
- Training will be slower but works
- Consider using Google Colab for free GPU

## Integration with Pipeline

### Step 1: Prepare Balanced Data
```bash
# Create balanced sample (if not done)
python src/balance_classes.py \
  --comments data/processed/comments.parquet \
  --out data/labels/labels_to_annotate_balanced.csv \
  --n_per_class 200
```

### Step 2: Manual Labeling
Edit `labels_to_annotate_balanced.csv` and save as `labels_labeled.csv`

### Step 3: Train Transformer
```bash
python src/train_transformer.py \
  --labeled_csv data/labels/labels_labeled.csv \
  --model_name distilroberta-base \
  --output_dir models/transformer
```

### Step 4: Compare with Baseline
```bash
# View baseline metrics
cat data/metrics/baseline_report.json

# View transformer metrics
cat data/metrics/transformer_report.json

# Compare confusion matrices
# baseline: data/metrics/baseline_confusion.png
# transformer: data/metrics/transformer_confusion.png
```

### Step 5: Use Best Model for Inference
See `INFERENCE_GUIDE.md` for using the trained transformer in production.

## Example Output

```
📂 Loading labeled data from data/labels/labels_labeled.csv...
   Loaded 600 comments with valid labels

📊 Label distribution:
   - neutral: 200 (33.3%)
   - oppose: 200 (33.3%)
   - support: 200 (33.3%)

📊 Splitting data (val=0.15, test=0.15)...
   Train: 420 (70.0%)
   Val:   90 (15.0%)
   Test:  90 (15.0%)

🔧 Loading model: distilroberta-base...
✅ Model loaded successfully

📦 Creating datasets...
✅ Datasets created

⚖️  Computed class weights:
   - neutral: 1.0000
   - oppose: 1.0000
   - support: 1.0000

🚀 Starting training...
   Model: distilroberta-base
   Epochs: 4
   Batch size: 16
   Learning rate: 3e-05
   Max length: 196
   Class weights: balanced
   Early stopping patience: 2

Epoch 1/4: [████████████████████] 100% 
  - loss: 0.8234
  - val_f1_macro: 0.6523

Epoch 2/4: [████████████████████] 100%
  - loss: 0.4567
  - val_f1_macro: 0.7401

Epoch 3/4: [████████████████████] 100%
  - loss: 0.3012
  - val_f1_macro: 0.7689

Epoch 4/4: [████████████████████] 100%
  - loss: 0.2145
  - val_f1_macro: 0.7623

✅ Training complete!
✅ Best model saved to models/transformer/best

📈 Evaluating on test set...
   Accuracy:    0.7889
   Precision:   0.7845
   Recall:      0.7821
   Macro F1:    0.7823

   Per-class metrics:
   - neutral:
      Precision: 0.8000
      Recall:    0.8000
      F1:        0.8000
      Support:   30
   - oppose:
      Precision: 0.7500
      Recall:    0.7500
      F1:        0.7500
      Support:   30
   - support:
      Precision: 0.8036
      Recall:    0.7964
      F1:        0.8000
      Support:   30

📊 Generating confusion matrix...
✅ Saved confusion matrix to data/metrics/transformer_confusion.png

💾 Saving metrics report...
✅ Saved metrics report

🎉 Fine-tuning complete!

📊 Final Test Set Performance:
   Accuracy:  0.7889
   Macro F1:  0.7823

📁 Artifacts saved:
   - Best model: models/transformer/best
   - Report:     data/metrics/transformer_report.json
   - Confusion:  data/metrics/transformer_confusion.png
```

## Next Steps

1. **Compare Performance**: Check if transformer beats baseline (expected +8-12% F1)
2. **Build Inference Script**: Create `src/infer_transformer.py` for production use
3. **Update Dashboard**: Integrate transformer predictions into Streamlit app
4. **Experiment**: Try different models (DeBERTa, RoBERTa) for best results
5. **Production**: Deploy best model for real-time classification
