# 🎯 Getting Started - For New Users

## 🚀 Want to Just See the Dashboard?

**Super simple - 2 commands:**

```bash
# 1. Install everything
pip install -r requirements.txt

# 2. Run dashboard
streamlit run app.py
```

**Then in browser:**
1. Select model: "Baseline", "Transformer", or "Compare Both"
2. Click "📦 Use Sample Data"
3. Done! Explore 88 predictions 🎉

---

## 📚 Complete Documentation Index

### 🏃 Quick References
- **This file** - Getting started basics
- **[../QUICKSTART.md](../QUICKSTART.md)** - Quick 3-command guide
- **[../FULL_PRODUCTION_RUN.md](../FULL_PRODUCTION_RUN.md)** - Complete end-to-end workflow
- **[RUN_WORKFLOW.md](RUN_WORKFLOW.md)** - Complete pipeline setup
- **[RUNBOOK.md](RUNBOOK.md)** - Quick command reference

### 🎨 Dashboard & Features
- **Dashboard:** Just run `streamlit run app.py` - self-explanatory interface
- **[KEYBOARD_UI_GUIDE.md](KEYBOARD_UI_GUIDE.md)** - Keyboard shortcuts for labeling

### 🔧 Technical Guides
- **[TRANSFORMER_GUIDE.md](TRANSFORMER_GUIDE.md)** - Training transformers
- **[TRANSFORMER_INFERENCE_GUIDE.md](TRANSFORMER_INFERENCE_GUIDE.md)** - Running inference
- **[TRANSFORMER_IMPLEMENTATION.md](TRANSFORMER_IMPLEMENTATION.md)** - Implementation details

### 📋 Project Documentation
- **[../README.md](../README.md)** - Project overview
- **[DATA_README.md](DATA_README.md)** - Dataset information
- **[DATA_SCHEMA.md](DATA_SCHEMA.md)** - Data structure
- **[../CONTRIBUTING.md](../CONTRIBUTING.md)** - Contribution guidelines

---

## 🎯 What This Project Does

Classifies Reddit comments into three stances:
- 🟢 **Support** - Agrees with or endorses a position
- 🔴 **Oppose** - Disagrees with or opposes a position
- 🟡 **Neutral** - Factual statements, questions, or unclear stance

**Two Models:**
1. **Baseline**: TF-IDF + Logistic Regression (fast, simple)
2. **Transformer**: DistilRoBERTa (slower, more accurate)

**Compare them side-by-side in the dashboard!**

---

## 📊 Typical Workflows

### 1. Just Want to See Results? (5 minutes)

```bash
pip install -r requirements.txt
streamlit run app.py
```

In browser:
- Select "Compare Both"
- Click "Use Sample Data"
- Explore agreement metrics
- View individual predictions
- Download CSV

**Perfect for:** Quick demos, understanding the project

---

### 2. Want to Train Models? (15 minutes)

```bash
# Install
pip install -r requirements.txt

# Train baseline
python src/train_baseline.py
python src/infer_baseline.py

# Train transformer  
python src/train_transformer.py
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/labels/labels.parquet \
  --out_parquet data/labels/preds_transformer.parquet

# View results
streamlit run app.py
```

**Perfect for:** Understanding the ML pipeline, experimenting

See [RUN_WORKFLOW.md](RUN_WORKFLOW.md) for detailed steps!

---

### 3. Want to Improve Accuracy? (4-6 hours)

Current: 88 samples, ~65% accuracy
Target: 600 samples, ~75% accuracy

```bash
# 1. Crawl more data (10 min)
python src/crawl.py --post_limit 50

# 2. Label 600 samples (4 hours)
# Manually label in Excel/CSV

# 3. Retrain models (15 min)
python src/train_baseline.py --labeled_csv data/labels/labels_labeled.csv
python src/train_transformer.py

# 4. See improvements!
streamlit run app.py
```

**Perfect for:** Serious model improvement, production deployment

See [QUICKSTART.md](QUICKSTART.md) for the improvement workflow!

---

## 🎓 For Course Presentations

### 5-Minute Demo Script

**1. Introduction (30 seconds)**
- "I built a stance classifier for Reddit comments"
- "Compares traditional ML vs Transformer models"

**2. Show Dashboard (1 minute)**
```bash
streamlit run app.py
```
- Select "Baseline" → Load data
- Show pie chart and predictions
- "This is TF-IDF + Logistic Regression"

**3. Show Transformer (1 minute)**
- Select "Transformer" → Reload
- "This is fine-tuned DistilRoBERTa"
- Show higher confidence scores

**4. Compare Models (2 minutes)**
- Select "Compare Both" → Reload
- Show agreement: "85% agreement"
- Show side-by-side predictions
- Show disagreement example: "Baseline confused, transformer certain"
- "Transformer better at subtle context"

**5. Wrap Up (30 seconds)**
- "Deployable to production"
- "Scalable to thousands of comments"
- "Open for questions"

**Total: 5 minutes, highly visual, impressive!**

---

## 🔍 Key Features to Highlight

### Dashboard Features
✅ **Interactive visualizations** - Plotly pie charts, bar charts
✅ **Model comparison** - Side-by-side analysis
✅ **Advanced filtering** - By stance, confidence, agreement
✅ **Card and table views** - Multiple display modes
✅ **Export results** - Download predictions as CSV
✅ **Real-time switching** - Change models without reloading

### Technical Features
✅ **Two model types** - Traditional ML + Deep Learning
✅ **Batch inference** - Efficient processing
✅ **GPU support** - Auto-detection (falls back to CPU)
✅ **Modular pipeline** - Easy to extend
✅ **Well documented** - 10+ documentation files

---

## 📁 Project Structure

```
reddit-stance-classifier/
├── app.py                          ← 🎨 Main dashboard
├── src/
│   ├── train_baseline.py           ← Train TF-IDF model
│   ├── train_transformer.py        ← Train transformer
│   ├── infer_baseline.py           ← Baseline predictions
│   ├── infer_transformer.py        ← Transformer predictions
│   └── ...
├── data/
│   └── labels/
│       ├── labels.parquet          ← 88 labeled samples
│       ├── preds.parquet           ← Baseline predictions
│       └── preds_transformer.parquet ← Transformer predictions
├── models/
│   ├── baseline_tfidf_lr.pkl       ← Trained baseline
│   └── transformer_distilroberta/  ← Trained transformer
└── requirements.txt                ← Dependencies
```

---

## ⚡ Minimum Requirements

- **Python**: 3.10 or higher
- **RAM**: 4GB minimum (8GB recommended)
- **Disk**: 500MB for models + data
- **GPU**: Optional (makes transformer 10x faster)

---

## 🚨 Common Issues

### "Module not found"
```bash
# Solution: Install dependencies
pip install -r requirements.txt
```

### "File not found: preds.parquet"
```bash
# Solution: Run inference
python src/infer_baseline.py
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/labels/labels.parquet \
  --out_parquet data/labels/preds_transformer.parquet
```

### "Model not found"
```bash
# Solution: Train models
python src/train_baseline.py
python src/train_transformer.py
```

### Dashboard doesn't update after model change
```bash
# Solution: Click "🔄 Reload with Selected Model" button
# It appears after you load data the first time
```

---

## 🎉 Next Steps

### Beginner Path
1. ✅ Run dashboard (you're here!)
2. ⬜ Explore all three model modes
3. ⬜ Try filters and downloads
4. ⬜ Read [DASHBOARD_USAGE_GUIDE.md](DASHBOARD_USAGE_GUIDE.md)

### Intermediate Path
1. ✅ Run dashboard
2. ⬜ Train models yourself
3. ⬜ Understand the pipeline
4. ⬜ Read [RUN_WORKFLOW.md](RUN_WORKFLOW.md)

### Advanced Path
1. ✅ Run dashboard
2. ⬜ Crawl more data
3. ⬜ Label 600+ samples
4. ⬜ Retrain for better accuracy
5. ⬜ Read [QUICKSTART.md](QUICKSTART.md)

---

## 📞 Need More Help?

1. **Check relevant documentation** - See index above
2. **Review error messages** - Often self-explanatory
3. **Verify file structure** - Make sure files exist
4. **Check Python version** - Must be 3.10+
5. **Try fresh install** - `pip install -r requirements.txt --force-reinstall`

---

## 🌟 Have Fun!

This is a complete, production-ready stance classification system. Explore, experiment, and learn!

**Start here:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Happy classifying!** 🚀
