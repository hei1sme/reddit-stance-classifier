# Transformer Training Implementation Summary

## 🎯 What Was Implemented

### Core Script: `src/train_transformer.py`

A complete fine-tuning pipeline for transformer models (DistilRoBERTa, DeBERTa, RoBERTa) on Reddit stance classification.

**Key Features:**
- ✅ HuggingFace Transformers integration
- ✅ Stratified train/val/test splits (deterministic)
- ✅ Weighted cross-entropy loss for class imbalance
- ✅ Early stopping on validation macro-F1
- ✅ Automatic GPU/CPU device placement
- ✅ Mixed precision (FP16) training
- ✅ Best checkpoint selection
- ✅ Comprehensive metrics (per-class + macro)
- ✅ Confusion matrix generation
- ✅ JSON report export

### Technical Implementation

#### 1. Data Loading & Preprocessing
```python
def load_and_prepare_data():
    - Reads labeled CSV (comment_id, body_clean, label)
    - Maps labels: neutral→0, oppose→1, support→2
    - Stratified split by label distribution
    - Handles fallback to label_suggested
    - Prints label distribution for each split
```

#### 2. Tokenization & Dataset Creation
```python
def create_dataset():
    - HuggingFace tokenizer integration
    - Truncation to max_length (default: 196)
    - Padding to max_length for efficiency
    - Converts to HuggingFace Dataset format
```

#### 3. Weighted Loss for Class Imbalance
```python
class WeightedTrainer(Trainer):
    - Custom Trainer subclass
    - Computes balanced class weights
    - Overrides compute_loss() with weighted CE
    - Automatically moves weights to correct device
```

#### 4. Metrics Computation
```python
def compute_metrics():
    - Accuracy
    - Macro precision/recall/F1
    - Per-class precision/recall/F1/support
    - Used during training for validation
```

#### 5. Training Loop
```python
# Using HuggingFace Trainer API:
- TrainingArguments with optimal hyperparameters
- EarlyStoppingCallback on val macro-F1
- Saves best model based on validation performance
- Mixed precision (FP16) if GPU available
- Logging to TensorBoard-compatible format
```

#### 6. Evaluation & Reporting
```python
def evaluate_and_report():
    - Runs inference on val/test sets
    - Computes full metrics
    - Generates confusion matrix
    - Exports JSON report with:
      * Model config
      * Data splits
      * Label distributions
      * Validation metrics
      * Test metrics (per-class + macro)
```

## 📝 Command Line Interface

### Full CLI Arguments

```bash
python src/train_transformer.py \
  # Data
  --labeled_csv data/labels/labels_labeled.csv \
  
  # Model
  --model_name distilroberta-base \
  --output_dir models/transformer \
  --max_length 196 \
  
  # Training
  --batch_size 16 \
  --lr 3e-5 \
  --epochs 4 \
  --weight_decay 0.01 \
  --patience 2 \
  
  # Data splitting
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  
  # Class balancing
  --class_weight balanced \
  
  # Outputs
  --report_out data/metrics/transformer_report.json \
  --cm_out data/metrics/transformer_confusion.png
```

### Supported Models

1. **distilroberta-base** (Recommended)
   - 82M parameters
   - Fast training (~10 min on GPU)
   - Good balance of speed/accuracy

2. **microsoft/deberta-v3-base** (Best Performance)
   - 184M parameters
   - Slower training (~25 min on GPU)
   - State-of-the-art accuracy

3. **roberta-base** (Alternative)
   - 125M parameters
   - Medium speed (~15 min on GPU)
   - Excellent general-purpose model

## 📊 Expected Performance

### With 600 Balanced Samples (200 per class)

| Model | Macro F1 | Accuracy | GPU Time | CPU Time |
|-------|----------|----------|----------|----------|
| TF-IDF + LogReg | 0.65-0.70 | 0.68-0.72 | N/A | 1-2 min |
| DistilRoBERTa | 0.72-0.78 | 0.75-0.80 | 10-15 min | 2-3 hrs |
| DeBERTa-v3 | 0.75-0.82 | 0.78-0.84 | 20-30 min | 4-6 hrs |

**Expected Improvement:** +8-12% Macro F1 over baseline

## 📁 Output Files

### 1. Best Model Checkpoint
**Location:** `models/transformer/best/`

Files:
- `pytorch_model.bin` - Fine-tuned weights
- `config.json` - Model configuration
- `tokenizer_config.json` - Tokenizer settings
- `vocab.json` - Vocabulary
- `merges.txt` - BPE merges
- `special_tokens_map.json` - Special tokens

Usage:
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained('models/transformer/best')
model = AutoModelForSequenceClassification.from_pretrained('models/transformer/best')
```

### 2. Metrics Report
**Location:** `data/metrics/transformer_report.json`

Structure:
```json
{
  "model_name": "distilroberta-base",
  "model_type": "Transformer (Fine-tuned)",
  "parameters": {
    "max_length": 196,
    "batch_size": 16,
    "learning_rate": 3e-5,
    "epochs": 4,
    "weight_decay": 0.01,
    "early_stopping_patience": 2,
    "class_weight": "balanced"
  },
  "data_split": {
    "train_size": 420,
    "val_size": 90,
    "test_size": 90
  },
  "metrics": {
    "validation": {
      "accuracy": 0.7889,
      "f1_macro": 0.7823,
      "per_class": { ... }
    },
    "test": {
      "accuracy": 0.7889,
      "f1_macro": 0.7823,
      "per_class": {
        "neutral": {"precision": 0.80, "recall": 0.80, "f1": 0.80},
        "oppose": {"precision": 0.75, "recall": 0.75, "f1": 0.75},
        "support": {"precision": 0.80, "recall": 0.80, "f1": 0.80}
      }
    }
  }
}
```

### 3. Confusion Matrix
**Location:** `data/metrics/transformer_confusion.png`

Visual representation showing:
- True vs predicted labels
- Model strengths/weaknesses per class
- Test set performance

## 🔧 Implementation Details

### Class Weight Computation
```python
from sklearn.utils.class_weight import compute_class_weight

# Automatically computed from training data
weights = compute_class_weight(
    'balanced',
    classes=[0, 1, 2],  # neutral, oppose, support
    y=train_labels
)

# Example output (if imbalanced):
# neutral: 0.857  (slightly more samples)
# oppose:  1.200  (fewer samples, higher weight)
# support: 0.923
```

### Early Stopping Logic
```python
# Monitors validation macro-F1
# Patience = 2 epochs
# If no improvement for 2 epochs → stops training
# Loads best checkpoint before evaluation

Example:
  Epoch 1: val_f1=0.65 ✅ (new best)
  Epoch 2: val_f1=0.72 ✅ (new best)
  Epoch 3: val_f1=0.71 ⚠️ (patience 1/2)
  Epoch 4: val_f1=0.70 ⚠️ (patience 2/2)
  → Stops training, loads Epoch 2 checkpoint
```

### Device Management
```python
# Automatic device placement
if torch.cuda.is_available():
    device = "cuda"  # Use GPU
    fp16 = True      # Enable mixed precision
else:
    device = "cpu"
    fp16 = False

# Handled by Trainer automatically
```

## 📚 Documentation Created

1. **TRANSFORMER_GUIDE.md**
   - Complete usage guide
   - Model recommendations
   - Hyperparameter tuning tips
   - Troubleshooting
   - Integration with pipeline

2. **INSTALL_TRANSFORMERS.md**
   - Platform-specific installation
   - CUDA vs CPU setup
   - Verification steps
   - Troubleshooting

3. **TASKS.md** (Updated)
   - Added transformer training task
   - Added inference script task
   - Added dashboard update task

## 🚀 Next Steps

### Immediate (To Use the Script)
1. **Install Dependencies**
   ```bash
   pip install torch transformers datasets accelerate evaluate
   ```

2. **Prepare Data**
   ```bash
   # Create balanced sample (if not done)
   python src/balance_classes.py
   
   # Manually label 600 comments
   # Edit labels_to_annotate_balanced.csv → labels_labeled.csv
   ```

3. **Train Model**
   ```bash
   python src/train_transformer.py \
     --labeled_csv data/labels/labels_labeled.csv \
     --model_name distilroberta-base
   ```

### Future Enhancements
1. **Inference Script** (`src/infer_transformer.py`)
   - Bulk prediction using fine-tuned model
   - Compare with baseline predictions
   - Export to preds_transformer.parquet

2. **Dashboard Integration**
   - Model selector (baseline vs transformer)
   - Side-by-side comparison
   - Confidence visualization for both models

3. **Model Comparison Report**
   - Automated comparison script
   - Baseline vs transformer metrics
   - Recommendations based on performance

## 💡 Key Design Decisions

1. **Why HuggingFace Trainer?**
   - Industry-standard API
   - Built-in distributed training
   - Easy checkpoint management
   - Automatic mixed precision
   - TensorBoard integration

2. **Why Weighted Loss?**
   - Handles class imbalance at loss level
   - More effective than oversampling
   - Prevents model from ignoring minority classes

3. **Why Early Stopping?**
   - Prevents overfitting
   - Saves training time
   - Automatic best checkpoint selection

4. **Why DistilRoBERTa Default?**
   - 60% smaller than RoBERTa-base
   - 95% of RoBERTa performance
   - 2x faster training
   - Good for experiments/iteration

## 🎓 What You Learned

This implementation demonstrates:
- ✅ Fine-tuning pre-trained transformers
- ✅ HuggingFace Transformers ecosystem
- ✅ Custom loss functions (weighted CE)
- ✅ Early stopping strategies
- ✅ Stratified data splitting
- ✅ Evaluation metrics for classification
- ✅ Model checkpointing
- ✅ Mixed precision training
- ✅ Device management (GPU/CPU)

## 📖 References

- HuggingFace Transformers: https://huggingface.co/docs/transformers
- DistilRoBERTa: https://huggingface.co/distilroberta-base
- DeBERTa-v3: https://huggingface.co/microsoft/deberta-v3-base
- PyTorch: https://pytorch.org/docs/stable/index.html
