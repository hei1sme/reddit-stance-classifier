# 🚀 Reddit Stance Classifier - Run Workflow

## 📋 Complete Setup and Run Guide

This guide walks you through running the entire Reddit stance classification pipeline from scratch.

---

## ⚙️ Prerequisites

### 1. Python Environment
```bash
# Check Python version (3.10+ required)
python --version

# Or
python3 --version
```

### 2. Install Dependencies
```bash
# Install all required packages
pip install -r requirements.txt
```

**Key packages installed:**
- `streamlit` - Dashboard framework
- `pandas` - Data manipulation
- `scikit-learn` - ML models
- `torch` - PyTorch for transformers
- `transformers` - Hugging Face transformers
- `praw` - Reddit API
- `plotly` - Interactive charts

### 3. Reddit API Setup (Optional - for crawling)

If you want to crawl new Reddit data:

1. Go to https://www.reddit.com/prefs/apps
2. Click "Create App" or "Create Another App"
3. Fill in:
   - Name: "My Stance Classifier"
   - Type: Script
   - Redirect URI: http://localhost:8080
4. Copy `client_id` and `client_secret`

5. Create `.env` file:
```bash
REDDIT_CLIENT_ID=your_client_id_here
REDDIT_CLIENT_SECRET=your_client_secret_here
REDDIT_USER_AGENT=stance_classifier/1.0
```

---

## 🎯 Quick Start (Use Pre-trained Models)

**If you just want to see the dashboard with existing predictions:**

```bash
# Start the dashboard
streamlit run app.py
```

Then in browser:
1. Select model: "Baseline", "Transformer", or "Compare Both"
2. Click "📦 Use Sample Data"
3. Explore predictions!

**That's it!** 🎉

---

## 📊 Full Pipeline Workflow

### Step 1: Data Preparation

#### Option A: Use Existing Data
```bash
# Data already exists in:
# - data/labels/labels.parquet (88 labeled samples)
# - data/labels/preds.parquet (baseline predictions)
# - data/labels/preds_transformer.parquet (transformer predictions)

# Skip to Step 2!
```

#### Option B: Crawl New Data
```bash
# Crawl a single Reddit post
python src/crawl_reddit.py --url "https://reddit.com/r/politics/comments/..." --output data/raw/my_post.parquet

# Or crawl multiple posts from config
python src/crawl_reddit.py --mode full

# Label the data manually (creates labels.parquet)
python src/label_data.py
```

---

### Step 2: Train Baseline Model

```bash
# Train TF-IDF + Logistic Regression
python src/train_baseline.py

# Expected output:
# - models/baseline_tfidf_lr.pkl (trained model)
# - baseline_report.json (metrics)
# - baseline_confusion.png (confusion matrix)
```

**Training time:** ~5 seconds on 88 samples

**Expected metrics:**
- Accuracy: ~65-70%
- F1-Score: ~0.60-0.65

---

### Step 3: Run Baseline Predictions

```bash
# Generate predictions on labeled data
python src/infer_baseline.py

# Expected output:
# - data/labels/preds.parquet (predictions with confidence scores)
```

**Inference time:** <1 second

---

### Step 4: Train Transformer Model

```bash
# Train DistilRoBERTa (fine-tuning)
python src/train_transformer.py

# Expected output:
# - models/transformer_distilroberta/best/ (model checkpoint)
# - transformer_report.json (metrics)
# - transformer_confusion.png (confusion matrix)
```

**Training time:** 
- CPU: ~5-10 minutes
- GPU (RTX 3050): ~1-2 minutes

**Expected metrics:**
- Accuracy: ~70-75%
- F1-Score: ~0.65-0.70

**Note:** Transformer should perform better than baseline!

---

### Step 5: Run Transformer Predictions

```bash
# Generate transformer predictions
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/labels/labels.parquet \
  --out_parquet data/labels/preds_transformer.parquet

# Expected output:
# - data/labels/preds_transformer.parquet (transformer predictions)
```

**Inference time:**
- CPU: ~10-20 seconds for 88 samples
- GPU: ~2-3 seconds

---

### Step 6: Launch Dashboard

```bash
# Start interactive dashboard
streamlit run app.py
```

**Dashboard opens at:** http://localhost:8501

---

## 🎨 Dashboard Usage

### Single Model View

**1. Select Baseline Model:**
```
Dropdown: "Baseline (TF-IDF + LogReg)"
Click: "📦 Use Sample Data"
```

**Features:**
- View 88 predictions with confidence scores
- Pie chart of stance distribution
- Filter by stance, confidence, score
- Download results as CSV

**2. Select Transformer Model:**
```
Dropdown: "Transformer (DistilRoBERTa)"
Click: "🔄 Reload with Selected Model"
```

**Features:**
- Same as baseline but with transformer predictions
- Typically higher confidence scores
- Better at detecting subtle stances

---

### Comparison Mode

**Compare Both Models:**
```
Dropdown: "Compare Both"
Click: "🔄 Reload with Selected Model"
```

**Features:**
- Side-by-side predictions
- Agreement metrics (85%+ expected)
- Confidence comparison
- Interactive pie charts and bar charts
- Filter by agreement/disagreement

**What to look for:**
- **High agreement (✅)**: Models are consistent
- **Disagreements (❌)**: Usually baseline=neutral, transformer=support/oppose
- **Confidence gap**: Transformer typically 10-15% more confident

---

## 🔄 Model Switching Workflow

**Seamless model switching without re-crawling:**

```
1. Load data with any model
   ↓
2. Change model in dropdown
   ↓
3. Click "🔄 Reload with Selected Model"
   ↓
4. Data reloads with new model
   ↓
5. Repeat as needed!
```

**Example sequence:**
```bash
Baseline → Load → View
   ↓
Transformer → Reload → Compare
   ↓
Compare Both → Reload → See agreement
   ↓
Baseline → Reload → Back to baseline
```

---

## 🧪 Testing Workflow

### Test 1: Verify Models Exist

```bash
# Check if models are trained
ls models/baseline_tfidf_lr.pkl
ls models/transformer_distilroberta/best/

# If missing, train them:
python src/train_baseline.py
python src/train_transformer.py
```

### Test 2: Verify Predictions Exist

```bash
# Check if prediction files exist
ls data/labels/preds.parquet
ls data/labels/preds_transformer.parquet

# If missing, run inference:
python src/infer_baseline.py
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/labels/labels.parquet \
  --out_parquet data/labels/preds_transformer.parquet
```

### Test 3: Run Dashboard

```bash
streamlit run app.py
```

**Checklist:**
- [ ] Dashboard loads without errors
- [ ] Three model options in dropdown
- [ ] "Use Sample Data" loads 88 comments
- [ ] Baseline shows predictions
- [ ] Transformer shows predictions
- [ ] "Compare Both" shows side-by-side
- [ ] Reload button works
- [ ] Filtering works
- [ ] Download CSV works

---

## 📁 Expected File Structure

After running the full pipeline:

```
reddit-stance-classifier/
├── data/
│   ├── labels/
│   │   ├── labels.parquet              ← 88 labeled samples
│   │   ├── preds.parquet               ← Baseline predictions
│   │   └── preds_transformer.parquet   ← Transformer predictions
│   └── raw/                            ← Crawled data (if you crawled)
├── models/
│   ├── baseline_tfidf_lr.pkl           ← Trained baseline
│   └── transformer_distilroberta/
│       └── best/                       ← Trained transformer
│           ├── config.json
│           ├── model.safetensors
│           └── ...
├── src/
│   ├── train_baseline.py
│   ├── train_transformer.py
│   ├── infer_baseline.py
│   ├── infer_transformer.py
│   └── ...
├── app.py                              ← Dashboard
├── requirements.txt
└── config.yaml
```

---

## 🚨 Troubleshooting

### Issue: "No module named 'streamlit'"
```bash
# Solution: Install dependencies
pip install -r requirements.txt
```

### Issue: "FileNotFoundError: labels.parquet"
```bash
# Solution: Data files missing, use sample or crawl new data
# Option 1: Copy from backup (if available)
# Option 2: Run crawl and label workflow
python src/crawl_reddit.py --url "YOUR_URL"
python src/label_data.py
```

### Issue: "Model not found"
```bash
# Solution: Train the models
python src/train_baseline.py
python src/train_transformer.py
```

### Issue: "CUDA out of memory" (transformer training)
```bash
# Solution 1: Reduce batch size in train_transformer.py
# Line: per_device_train_batch_size=8  → Change to 4

# Solution 2: Train on CPU (slower but works)
# Transformer will auto-detect and use CPU
```

### Issue: Dashboard shows "Get started" after reload
```bash
# Solution: This is now fixed! Make sure you have latest app.py
# If still happening, check that both prediction files exist:
ls data/labels/preds.parquet
ls data/labels/preds_transformer.parquet
```

---

## 🎓 For Course Presentation

### Quick Demo Workflow (5 minutes)

```bash
# 1. Start dashboard
streamlit run app.py
```

**In browser:**

**Part 1: Show Baseline (30 seconds)**
1. Select "Baseline"
2. Load sample data
3. Show pie chart and metrics
4. Show 2-3 comment predictions

**Part 2: Show Transformer (30 seconds)**
5. Select "Transformer"
6. Click "Reload"
7. Point out higher confidence
8. Show 1-2 predictions

**Part 3: Compare Models (2 minutes)**
9. Select "Compare Both"
10. Click "Reload"
11. Point to agreement: "85% agreement"
12. Show side-by-side pie charts
13. Show card with agreement (✅)
14. Show card with disagreement (❌)
15. Explain: "Transformer better at subtle stances"

**Part 4: Advanced Features (1 minute)**
16. Open filters
17. Show stance filtering modes
18. Demo: Filter to "Transformer Only" + "oppose"
19. Show results update

**Part 5: Technical (1 minute)**
20. Show footer (model info)
21. Mention: "88 samples, can scale to thousands"
22. Mention: "Deployable to production"

**Total: ~5 minutes for impressive demo!**

---

## 📊 Performance Benchmarks

### Training Time (88 samples)
- **Baseline**: ~5 seconds (CPU)
- **Transformer**: ~1-2 minutes (GPU), ~5-10 minutes (CPU)

### Inference Time (88 samples)
- **Baseline**: <1 second
- **Transformer**: ~2-3 seconds (GPU), ~10-20 seconds (CPU)

### Expected Metrics
- **Baseline F1**: ~0.60-0.65
- **Transformer F1**: ~0.65-0.70 (better!)
- **Agreement**: ~85% (high consistency)

### Scalability
- **Current**: 88 samples
- **Target**: 600+ samples (after more labeling)
- **Production**: Can handle thousands of comments

---

## 🎉 You're Ready!

**To run everything:**
```bash
# 1. Install
pip install -r requirements.txt

# 2. Train models (if needed)
python src/train_baseline.py
python src/train_transformer.py

# 3. Generate predictions (if needed)
python src/infer_baseline.py
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/labels/labels.parquet \
  --out_parquet data/labels/preds_transformer.parquet

# 4. Launch dashboard
streamlit run app.py
```

**Or just the dashboard (if models exist):**
```bash
streamlit run app.py
```

**Enjoy your stance classification dashboard!** 🚀

---

## 📚 Additional Documentation

- **DASHBOARD_USAGE_GUIDE.md**: Complete dashboard features
- **COMPARISON_QUICK_REF.md**: Quick comparison mode reference
- **FIXES_APPLIED.md**: Recent bug fixes
- **TRANSFORMER_GUIDE.md**: Transformer training details
- **TRANSFORMER_INFERENCE_GUIDE.md**: Inference usage
- **TASKS.md**: Project task list and progress
- **README.md**: Project overview

---

## 🆘 Need Help?

1. Check troubleshooting section above
2. Review error messages carefully
3. Verify all files exist in expected locations
4. Make sure dependencies are installed
5. Check Python version (3.10+ required)

**Common fixes:**
- Missing files → Train/infer to generate them
- Import errors → `pip install -r requirements.txt`
- CUDA errors → Reduce batch size or use CPU
- Dashboard issues → Clear cache and restart

**Happy classifying!** 🎯
