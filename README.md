# 🎯 Reddit Stance Classifier

> AI-powered stance detection for Reddit comments using transformers and active learning

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Automatically classify political discussion comments into **support**, **oppose**, or **neutral** stances with machine learning. Features an interactive dashboard, AI-assisted labeling with Google Gemini, and both baseline and transformer models.

---

## ✨ Features

- 🤖 **AI-Assisted Labeling** - Use Google Gemini API for semi-automated data labeling
- ⌨️ **Keyboard-First UI** - Fast label review with keyboard shortcuts (j/k/l)
- 📊 **Interactive Dashboard** - Real-time visualization with Streamlit
- 🔄 **Model Comparison** - Compare baseline (TF-IDF) vs transformer (DistilRoBERTa) predictions
- 🎯 **Balanced Sampling** - Intelligent sampling strategies for class balance
- 🚀 **Production Ready** - Complete pipeline from data collection to deployment

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/reddit-stance-classifier.git
cd reddit-stance-classifier

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment (optional - only for crawling new data)
cp .env.example .env
# Add your Reddit API credentials to .env
```

### Run the Dashboard

```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501` and explore the demo with sample data!

---

## 📖 Documentation

| Document | Description |
|----------|-------------|
| **[QUICKSTART.md](QUICKSTART.md)** | Quick 3-command guide to improve model performance |
| **[FULL_PRODUCTION_RUN.md](FULL_PRODUCTION_RUN.md)** | Complete end-to-end workflow (data → labeling → training → deployment) |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | Contribution guidelines and development setup |
| **[docs/](docs/)** | Detailed technical documentation and guides |

---

## 🏗️ Architecture

### Pipeline Overview

```
Data Collection → Cleaning → Sampling → Labeling → Training → Inference → Dashboard
     ↓              ↓          ↓          ↓          ↓          ↓          ↓
  crawl.py      clean.py   balance_   label_with  train_    infer_     app.py
                           classes.py  gemini.py   *.py      *.py
```

### Models

1. **Baseline**: TF-IDF + Logistic Regression
   - Fast training and inference
   - Interpretable features
   - Good baseline performance (~0.65 F1)

2. **Transformer**: DistilRoBERTa
   - State-of-the-art accuracy (~0.75+ F1)
   - Contextual understanding
   - GPU-accelerated

---

## 📁 Repository Structure

```
reddit-stance-classifier/
│
├── app.py                      # Streamlit dashboard
├── config.yaml                 # Project configuration
├── requirements.txt            # Python dependencies
│
├── src/                        # Source code
│   ├── crawl.py               # Reddit data collection
│   ├── clean.py               # Data preprocessing
│   ├── balance_classes.py     # Balanced sampling
│   ├── label_with_gemini.py   # AI-assisted labeling
│   ├── review_labels_interactive.py  # Keyboard UI for review
│   ├── train_baseline.py      # Train TF-IDF model
│   ├── train_transformer.py   # Train transformer model
│   ├── infer_baseline.py      # Baseline predictions
│   └── infer_transformer.py   # Transformer predictions
│
├── data/                       # Data directory (excluded from git)
│   ├── sample/                # Sample data for demo
│   ├── raw/                   # Raw crawled data
│   ├── processed/             # Cleaned data
│   └── labels/                # Labeled datasets
│
├── models/                     # Trained models (excluded from git)
│   ├── baseline_tfidf_lr.pkl
│   └── transformer_distilroberta/
│
└── docs/                       # Detailed documentation
    ├── GETTING_STARTED.md
    ├── RUN_WORKFLOW.md
    ├── KEYBOARD_UI_GUIDE.md
    └── ...
```

---

## 🔄 Workflow

### 1. Data Collection
```bash
python src/crawl.py --subreddit politics --post_limit 50 --max_comments_per_post 2000
```

### 2. Data Cleaning
```bash
python src/clean.py --in_parquet data/processed/comments_raw.parquet --out_parquet data/processed/comments.parquet
```

### 3. AI-Assisted Labeling (Optional but Recommended!)
```bash
# Get balanced sample
python src/balance_classes.py --in_parquet data/processed/comments.parquet --out_csv data/labels/labels_to_annotate.csv --n_per_class 200

# AI pre-labeling with Gemini
python src/label_with_gemini.py --in_csv data/labels/labels_to_annotate.csv --out_csv data/labels/labels_suggested.csv --api_key YOUR_GEMINI_API_KEY

# Quick keyboard review (1-2 hours instead of 4-5!)
python src/review_labels_interactive.py --in_csv data/labels/labels_suggested.csv --out_csv data/labels/labels_labeled.csv
```

**Keyboard shortcuts:**
- `Enter` - Accept AI label (1 second!)
- `j` - Support
- `k` - Oppose  
- `l` - Neutral
- `b` - Undo

### 4. Training
```bash
# Train baseline
python src/train_baseline.py --labeled_csv data/labels/labels_labeled.csv --model_out models/baseline_tfidf_lr.pkl

# Train transformer (GPU recommended)
python src/train_transformer.py --labeled_csv data/labels/labels_labeled.csv --output_dir models/transformer_distilroberta
```

### 5. Inference
```bash
# Generate predictions
python src/infer_baseline.py --model models/baseline_tfidf_lr.pkl --in_parquet data/processed/comments.parquet --out_parquet data/labels/preds.parquet
```

### 6. Dashboard
```bash
streamlit run app.py
```

---

## 🎯 Performance

| Model | Macro F1 | Training Time | Inference Speed |
|-------|----------|---------------|-----------------|
| **Baseline (TF-IDF)** | ~0.65 | 30 seconds | <1 sec/1000 comments |
| **Transformer (DistilRoBERTa)** | ~0.75 | 10-15 minutes (GPU) | ~30 sec/1000 comments (GPU) |

*Based on 600 labeled samples and tested on Reddit r/politics comments*

---

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for:
- Code style guidelines
- Development setup
- Pull request process
- Issue reporting

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Datasets**: Reddit public data via PRAW
- **Models**: Hugging Face Transformers (DistilRoBERTa)
- **AI Labeling**: Google Gemini API
- **Dashboard**: Streamlit

---

## 📧 Contact

Questions or feedback? Open an issue or reach out!

---

## ⚖️ Ethics & Compliance

- ✅ **Privacy**: All user identifiers are anonymized (`author_hash`)
- ✅ **Data**: Only public Reddit data is used
- ✅ **Terms**: Compliant with Reddit Terms of Service
- ✅ **Transparency**: Known limitations documented (sarcasm detection, domain drift)

---

**Built with ❤️ for understanding public opinion through AI**