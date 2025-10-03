# Transformer Inference Guide

## Overview

`src/infer_transformer.py` performs bulk predictions on Reddit comments using a fine-tuned transformer model. It's optimized for efficient batched inference with GPU/CPU support.

## Quick Start

### Basic Usage

```bash
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/processed/comments.parquet \
  --out_parquet data/labels/preds_transformer.parquet
```

### With Custom Settings

```bash
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/processed/comments.parquet \
  --out_parquet data/labels/preds_transformer.parquet \
  --max_length 196 \
  --batch_size 64
```

## Command Line Arguments

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--model_dir` | ✅ Yes | - | Path to fine-tuned model (e.g., `models/transformer_distilroberta/best`) |
| `--in_parquet` | ✅ Yes | - | Input parquet file with comments to classify |
| `--out_parquet` | ✅ Yes | - | Output parquet file for predictions |
| `--max_length` | No | 196 | Maximum sequence length (must match training) |
| `--batch_size` | No | 64 | Batch size for inference (larger = faster but more memory) |

## Input Requirements

### Required Columns
- `comment_id`: Unique identifier for each comment
- `body_clean`: Cleaned comment text

### Optional Columns (Preserved in Output)
- `post_id`: Parent post identifier
- `created_utc`: Timestamp
- `score`: Comment score

## Output Format

The output parquet file contains:

| Column | Type | Description |
|--------|------|-------------|
| `comment_id` | str | Comment identifier |
| `post_id` | str | Post identifier (if available) |
| `body_clean` | str | Comment text (if available) |
| `created_utc` | int | Timestamp (if available) |
| `score` | int | Comment score (if available) |
| `pred_label` | str | Predicted stance (support/oppose/neutral) |
| `pred_proba` | float | Confidence score (0.0-1.0) |

## Performance Optimization

### Batch Size Guidelines

| Hardware | Recommended Batch Size | Comments/Second |
|----------|------------------------|-----------------|
| CPU only | 16-32 | 10-50 |
| GPU 6GB | 64-128 | 200-500 |
| GPU 12GB+ | 128-256 | 500-1000+ |

### Speed vs Memory Trade-offs

**Larger batch sizes:**
- ✅ Faster inference
- ✅ Better GPU utilization
- ❌ More memory required

**Smaller batch sizes:**
- ✅ Lower memory usage
- ✅ Works on limited hardware
- ❌ Slower inference

### Example Performance (10,000 comments)

| Setup | Batch Size | Time |
|-------|------------|------|
| CPU (8 cores) | 32 | 5-8 min |
| GPU (RTX 3060) | 64 | 45-60 sec |
| GPU (RTX 3090) | 128 | 20-30 sec |

## Example Workflow

### 1. Train a Transformer Model

```bash
python src/train_transformer.py \
  --labeled_csv data/labels/labels_labeled.csv \
  --model_name distilroberta-base \
  --output_dir models/transformer_distilroberta
```

### 2. Run Bulk Inference

```bash
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/processed/comments.parquet \
  --out_parquet data/labels/preds_transformer.parquet
```

### 3. Compare with Baseline

```bash
# View baseline predictions
head -20 data/labels/preds.parquet

# View transformer predictions
head -20 data/labels/preds_transformer.parquet

# Load both in Python for comparison
python -c "
import pandas as pd
baseline = pd.read_parquet('data/labels/preds.parquet')
transformer = pd.read_parquet('data/labels/preds_transformer.parquet')

# Merge on comment_id
merged = baseline.merge(transformer, on='comment_id', suffixes=('_baseline', '_transformer'))

# Check agreement
agreement = (merged['pred_label_baseline'] == merged['pred_label_transformer']).mean()
print(f'Agreement: {agreement:.2%}')

# Show disagreements
disagreements = merged[merged['pred_label_baseline'] != merged['pred_label_transformer']]
print(f'Disagreements: {len(disagreements)}')
print(disagreements[['body_clean_baseline', 'pred_label_baseline', 'pred_label_transformer']].head(10))
"
```

## Output Statistics

The script automatically prints:

### 1. Label Distribution
```
📊 Prediction Statistics:

   Label Distribution:
   - neutral: 5234 (52.3%)
   - oppose: 2891 (28.9%)
   - support: 1875 (18.8%)
```

### 2. Confidence Statistics
```
   Confidence Statistics:
   - Mean:   0.8234
   - Median: 0.8567
   - Min:    0.3421
   - Max:    0.9987
   - Std:    0.1234
```

### 3. Confidence Distribution
```
   Confidence Distribution:
   - [0.00, 0.50): 234 (2.3%)    # Low confidence
   - [0.50, 0.70): 891 (8.9%)    # Medium-low
   - [0.70, 0.85): 3456 (34.6%)  # Medium-high
   - [0.85, 1.00): 5419 (54.2%)  # High confidence
```

### 4. Per-Class Confidence
```
   Average Confidence by Label:
   - neutral: 0.8567
   - oppose: 0.7891
   - support: 0.8123
```

## Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/processed/comments.parquet \
  --out_parquet data/labels/preds_transformer.parquet \
  --batch_size 16
```

### Model Not Found

```bash
# Check if model directory exists
ls -la models/transformer_distilroberta/best

# Make sure you've trained a model first
python src/train_transformer.py --labeled_csv data/labels/labels_labeled.csv
```

### Empty Predictions

- Check input file has `body_clean` column
- Verify comments are not all empty/NaN
- Check model directory contains all required files

### Slow Performance

1. **Use GPU**: Check `torch.cuda.is_available()`
2. **Increase batch size**: Try 64, 128, or 256
3. **Reduce max_length**: Try 128 instead of 196 if comments are short

## Integration with Dashboard

To use transformer predictions in the Streamlit dashboard:

### Option 1: Update app.py to load transformer predictions

```python
# In app.py, add option to load transformer predictions
pred_source = st.sidebar.selectbox(
    "Prediction Source",
    ["Baseline (TF-IDF)", "Transformer"]
)

if pred_source == "Baseline (TF-IDF)":
    preds_file = "data/labels/preds.parquet"
else:
    preds_file = "data/labels/preds_transformer.parquet"

df_preds = pd.read_parquet(preds_file)
```

### Option 2: Merge both predictions for comparison

```python
# Load both prediction sets
baseline = pd.read_parquet("data/labels/preds.parquet")
transformer = pd.read_parquet("data/labels/preds_transformer.parquet")

# Merge
df_merged = baseline.merge(
    transformer,
    on='comment_id',
    suffixes=('_baseline', '_transformer')
)

# Show comparison
st.write("Agreement:", (df_merged['pred_label_baseline'] == df_merged['pred_label_transformer']).mean())
```

## Advanced Usage

### Filter by Confidence Threshold

```python
import pandas as pd

# Load predictions
df = pd.read_parquet("data/labels/preds_transformer.parquet")

# Keep only high-confidence predictions
high_conf = df[df['pred_proba'] >= 0.85]
print(f"High confidence predictions: {len(high_conf)} ({len(high_conf)/len(df)*100:.1f}%)")

# Save filtered predictions
high_conf.to_parquet("data/labels/preds_transformer_high_conf.parquet")
```

### Ensemble with Baseline

```python
import pandas as pd

# Load both predictions
baseline = pd.read_parquet("data/labels/preds.parquet")
transformer = pd.read_parquet("data/labels/preds_transformer.parquet")

# Merge
merged = baseline.merge(transformer, on='comment_id', suffixes=('_bl', '_tr'))

# Simple voting ensemble
def ensemble_vote(row):
    if row['pred_label_bl'] == row['pred_label_tr']:
        return row['pred_label_bl'], max(row['pred_proba_bl'], row['pred_proba_tr'])
    else:
        # Take prediction with higher confidence
        if row['pred_proba_bl'] > row['pred_proba_tr']:
            return row['pred_label_bl'], row['pred_proba_bl']
        else:
            return row['pred_label_tr'], row['pred_proba_tr']

merged[['pred_label_ensemble', 'pred_proba_ensemble']] = merged.apply(
    ensemble_vote, axis=1, result_type='expand'
)

# Save ensemble predictions
merged.to_parquet("data/labels/preds_ensemble.parquet")
```

## Next Steps

1. ✅ **Run inference** on all cleaned comments
2. 📊 **Analyze results** - compare with baseline
3. 🎯 **Update dashboard** - show transformer predictions
4. 🔄 **Ensemble** - combine baseline + transformer for best results
5. 🚀 **Production** - deploy best model for real-time classification

## Help

```bash
python src/infer_transformer.py --help
```
