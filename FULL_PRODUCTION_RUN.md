# 🚀 FULL PRODUCTION RUN - End-to-End Workflow

**Goal:** Run complete pipeline from data collection to deployment with real dataset (600+ labeled samples)

**Estimated Time:** 5-6 hours (4 hours manual labeling, 1-2 hours automated)

---

## 📋 Pre-Flight Checklist

### Verify Environment
```bash
# Check Python version (should be 3.10+)
python --version

# Check GPU (should show RTX 3050)
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU only\"}')"

# Verify all packages installed
pip install -r requirements.txt
```

**✅ Ready when:**
- Python 3.10+
- GPU detected (or CPU is fine, just slower)
- All packages installed

---

## PHASE 1: Data Collection (10-15 minutes)

### Step 1.1: Crawl Reddit Data (FULL SCALE)

**Collect ~3,000-5,000 comments from 50+ posts:**

```bash
python src/crawl.py \
  --subreddit politics \
  --post_limit 50 \
  --max_comments_per_post 2000 \
  --mode hot \
  --out_dir data/raw \
  --posts_csv data/processed/posts.csv \
  --comments_out data/processed/comments_raw.parquet
```

**Expected output:**
- `data/raw/*.json` - Multiple JSON files
- `data/processed/comments_raw.parquet` - 3,000-5,000 comments

**✅ Success criteria:**
```bash
# Check number of comments collected
python -c "import pandas as pd; df = pd.read_parquet('data/processed/comments_raw.parquet'); print(f'✅ Collected {len(df)} comments')"
```

Should show: **3,000-5,000+ comments**

---

### Step 1.2: Clean Data

```bash
python src/clean.py \
  --in_parquet data/processed/comments_raw.parquet \
  --out_parquet data/processed/comments.parquet \
  --drop_deleted true \
  --drop_links true \
  --strip_quotes true
```

**Expected output:**
- `data/processed/comments.parquet` - Cleaned comments with `body_clean` column

**✅ Success criteria:**
```bash
# Check cleaned data
python -c "import pandas as pd; df = pd.read_parquet('data/processed/comments.parquet'); print(f'✅ Cleaned: {len(df)} comments'); print(f'Has body_clean: {\"body_clean\" in df.columns}')"
```

---

## PHASE 2: Sampling & Labeling (4-5 hours)

### Step 2.1: Create Balanced Sample for Labeling

**Goal: Get 200 samples per class = 600 total**

```bash
python src/balance_classes.py \
  --in_parquet data/processed/comments.parquet \
  --out_csv data/labels/labels_to_annotate_balanced.csv \
  --n_per_class 200
```

**Expected output:**
- `data/labels/labels_to_annotate_balanced.csv` - 600 comments ready for labeling

**✅ Success criteria:**
```bash
# Check sample
python -c "import pandas as pd; df = pd.read_csv('data/labels/labels_to_annotate_balanced.csv'); print(f'✅ Sample size: {len(df)} comments')"
```

Should show: **600 comments**

---

### Step 2.2: Pre-label with AI (RECOMMENDED!) 🤖

**Use Google Gemini to auto-label - saves 3-4 hours!**

#### Get API Key (FREE):
1. Go to: https://aistudio.google.com/app/apikey
2. Click "Create API Key"
3. Copy your key

#### Install Gemini SDK:
```bash
pip install google-generativeai
```

#### Run AI Labeling:
```bash
python src/label_with_gemini.py \
  --in_csv data/labels/labels_to_annotate_balanced.csv \
  --out_csv data/labels/labels_gemini_suggested.csv \
  --api_key YOUR_API_KEY_HERE \
  --batch_size 10
```

**Expected time:** 10-15 minutes (600 comments)  
**Cost:** ~$0.02 (basically free!)

**Expected output:**
- `data/labels/labels_gemini_suggested.csv` - With `label_ai` column

**✅ Success criteria:**
```bash
# Check AI labels
python -c "import pandas as pd; df = pd.read_csv('data/labels/labels_gemini_suggested.csv'); print('AI Distribution:'); print(df['label_ai'].value_counts())"
```

#### Alternative: Rule-Based Pre-labeling (if no API key)
```bash
python src/label_rules.py \
  --in_csv data/labels/labels_to_annotate_balanced.csv \
  --out_csv data/labels/labels_suggested.csv
```

---

### Step 2.3: 🖊️ HUMAN REVIEW - Interactive Keyboard UI! ⚡

**NEW! Use keyboard shortcuts instead of clicking in Excel!**

#### Launch Interactive Review Tool:
```bash
python src/review_labels_interactive.py \
  --in_csv data/labels/labels_gemini_suggested.csv \
  --out_csv data/labels/labels_labeled.csv \
  --autosave_every 10
```

**You'll see:**
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Comment 1/600 (0.2% complete)
Progress: [█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]
Reviewed: 0 | Changed: 0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Comment:
  This policy is absolutely necessary for our
  country's future. I fully support it.

🤖 AI Suggestion: 🟢 SUPPORT (Confidence: 92.5%)
Current Label: 🟢 SUPPORT

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Controls:
  [j] Support  [k] Oppose  [l] Neutral  [Enter] Keep AI
  [b] Back  [s] Save  [q] Quit & Save
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Your choice: _
```

**Keyboard Shortcuts:**
- **`Enter`** → AI is correct, keep label (1 second!)
- **`j`** → Change to SUPPORT
- **`k`** → Change to OPPOSE
- **`l`** → Change to NEUTRAL
- **`b`** → Go back to previous comment (undo)
- **`s`** → Save progress manually
- **`q`** → Quit and save

**Why this is MUCH faster:**
- ✅ Keyboard only (no mouse clicking!)
- ✅ One comment at a time (focused)
- ✅ Auto-saves every 10 comments
- ✅ Can resume anytime
- ✅ Progress bar shows completion
- ✅ Color-coded labels (easy to scan)

**Expected time:** 1-2 hours for 600 comments (vs 4 hours manual!)

---

#### Alternative: Manual CSV Review (if keyboard tool doesn't work):
```bash
# Windows
start data/labels/labels_gemini_suggested.csv

# Or use VSCode
code data/labels/labels_gemini_suggested.csv
```

#### Review Strategy (Smart Sampling):

**DON'T review all 600 - use this approach:**

1. **Quality Check (50 samples):**
   - Randomly pick 50 comments
   - Compare `label_ai` with your judgment
   - Calculate agreement rate

2. **If Agreement ≥ 85%:**
   - ✅ AI is reliable!
   - Only review **UNCERTAIN** cases (low confidence)
   - Check for consistent errors (e.g., sarcasm detection)
   - Review ~100-150 samples total (~1 hour)

3. **If Agreement < 70%:**
   - ⚠️ AI is struggling
   - Review ALL 600 manually (~3 hours)
   - Or retrain with different prompt

**What to look for in review:**
- `support` - Agrees with or endorses a position/policy
- `oppose` - Disagrees with or opposes a position/policy
- `neutral` - Factual statements, questions, unclear stance

**Common AI errors to fix:**
1. Sarcasm misclassified as literal support
2. Rhetorical questions marked as neutral (should be oppose/support)
3. Nuanced criticism labeled as neutral
4. Facts with opinion words marked as support/oppose

**Target distribution (balanced):**
- Support: ~200
- Oppose: ~200
- Neutral: ~200

#### Save as:
```bash
# Save your labeled file as:
data/labels/labels_labeled.csv
```

**✅ Success criteria:**
```bash
# Check labeled data
python -c "import pandas as pd; df = pd.read_csv('data/labels/labels_labeled.csv'); df['label'] = df['label'].str.lower().str.strip(); valid = df[df['label'].isin(['support', 'oppose', 'neutral'])]; print(f'✅ Total labeled: {len(valid)}'); print('Distribution:'); print(valid['label'].value_counts())"
```

Should show:
- **Total: 600+**
- **Each class: 150-250 (relatively balanced)**

---

## PHASE 3: Model Training (15-30 minutes)

### Step 3.1: Train Baseline Model

```bash
python src/train_baseline.py \
  --labeled_csv data/labels/labels_labeled.csv \
  --full_parquet data/processed/comments.parquet \
  --model_out models/baseline_tfidf_lr.pkl \
  --report_out data/metrics/baseline_report.json \
  --cm_out data/metrics/baseline_confusion.png \
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  --class_weight balanced \
  --min_df 2 \
  --ngram_low 1 \
  --ngram_high 2
```

**Expected time:** ~30 seconds

**Expected output:**
- `models/baseline_tfidf_lr.pkl` - Trained model
- `data/metrics/baseline_report.json` - Metrics
- `data/metrics/baseline_confusion.png` - Confusion matrix

**✅ Success criteria:**
- Test Macro F1-Score: **≥ 0.65** (good for 600 samples)
- All three classes have F1 > 0.50

**View results:**
```bash
python -c "import json; r = json.load(open('data/metrics/baseline_report.json')); print('Baseline Results:'); print(f\"Accuracy: {r['metrics']['test']['accuracy']:.4f}\"); print(f\"Macro F1: {r['metrics']['test']['f1_macro']:.4f}\")"
```

---

### Step 3.2: Train Transformer Model (Advanced)

**⚠️ Only if you have time (takes 10-20 minutes)**

```bash
python src/train_transformer.py \
  --labeled_csv data/labels/labels_labeled.csv \
  --model_name distilroberta-base \
  --output_dir models/transformer_distilroberta \
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  --max_length 196 \
  --batch_size 8 \
  --lr 3e-5 \
  --epochs 4 \
  --weight_decay 0.01 \
  --patience 2 \
  --class_weight balanced \
  --report_out data/metrics/transformer_report.json \
  --cm_out data/metrics/transformer_confusion.png
```

**Expected time:** 
- GPU (RTX 3050): ~5-10 minutes
- CPU: ~30-40 minutes

**Tips for RTX 3050 (4GB VRAM):**
- Keep `batch_size=8` (don't increase!)
- `max_length=196` is optimal
- Training uses fp16 automatically

**Expected output:**
- `models/transformer_distilroberta/best/` - Trained model checkpoint
- `data/metrics/transformer_report.json` - Metrics
- `data/metrics/transformer_confusion.png` - Confusion matrix

**✅ Success criteria:**
- Test Macro F1-Score: **≥ 0.70** (better than baseline!)
- Should improve by ~5-10% over baseline

**View results:**
```bash
python -c "import json; r = json.load(open('data/metrics/transformer_report.json')); print('Transformer Results:'); print(f\"Accuracy: {r['metrics']['test']['accuracy']:.4f}\"); print(f\"Macro F1: {r['metrics']['test']['f1_macro']:.4f}\")"
```

---

## PHASE 4: Bulk Inference (2-5 minutes)

### Step 4.1: Generate Baseline Predictions

```bash
python src/infer_baseline.py \
  --model models/baseline_tfidf_lr.pkl \
  --in_parquet data/processed/comments.parquet \
  --out_parquet data/labels/preds.parquet
```

**Expected time:** <10 seconds

**Expected output:**
- `data/labels/preds.parquet` - All comments with predictions

**✅ Success criteria:**
```bash
python -c "import pandas as pd; df = pd.read_parquet('data/labels/preds.parquet'); print(f'✅ Predictions: {len(df)} comments'); print('Distribution:'); print(df['pred_label'].value_counts())"
```

---

### Step 4.2: Generate Transformer Predictions (if trained)

```bash
python src/infer_transformer.py \
  --model_dir models/transformer_distilroberta/best \
  --in_parquet data/processed/comments.parquet \
  --out_parquet data/labels/preds_transformer.parquet \
  --max_length 196 \
  --batch_size 64
```

**Expected time:**
- GPU: ~30 seconds for 3,000 comments
- CPU: ~2-3 minutes

**Expected output:**
- `data/labels/preds_transformer.parquet` - All comments with transformer predictions

**✅ Success criteria:**
```bash
python -c "import pandas as pd; df = pd.read_parquet('data/labels/preds_transformer.parquet'); print(f'✅ Predictions: {len(df)} comments'); print('Distribution:'); print(df['pred_label'].value_counts())"
```

---

## PHASE 5: Dashboard Launch 🚀

```bash
streamlit run app.py
```

**Opens at:** http://localhost:8501

### Dashboard Testing Checklist:

**Basic Features:**
- [ ] Dashboard loads without errors
- [ ] "Use Sample Data" loads predictions
- [ ] Pie charts display correctly
- [ ] Distribution shows realistic numbers (not 76% neutral)

**Model Comparison:**
- [ ] Select "Baseline" → Shows predictions
- [ ] Select "Transformer" → Click "Reload" → Shows different predictions
- [ ] Select "Compare Both" → Shows side-by-side comparison
- [ ] Agreement metrics display (~80-90% expected)

**Advanced Features:**
- [ ] Stance filtering works (support/oppose/neutral)
- [ ] Confidence slider filters correctly
- [ ] Card view displays nicely
- [ ] Table view shows all columns
- [ ] Export CSV works

**Live Crawling (Optional):**
- [ ] Paste real Reddit URL → Click "Crawl" → Shows predictions
- [ ] Predictions make sense for the content

---

## 📊 FINAL VERIFICATION

### Complete Go/No-Go Checklist:

```bash
# Run all checks at once
python << 'EOF'
import pandas as pd
import json
from pathlib import Path

print("="*60)
print("FINAL VERIFICATION CHECKLIST")
print("="*60)

# Check 1: Comments collected
try:
    df_comments = pd.read_parquet('data/processed/comments.parquet')
    print(f"✅ Collected comments: {len(df_comments)}")
    assert len(df_comments) >= 3000, "Need 3000+ comments"
except Exception as e:
    print(f"❌ Comments: {e}")

# Check 2: Labels
try:
    df_labels = pd.read_csv('data/labels/labels_labeled.csv')
    df_labels['label'] = df_labels['label'].str.lower().str.strip()
    valid_labels = df_labels[df_labels['label'].isin(['support', 'oppose', 'neutral'])]
    print(f"✅ Labeled samples: {len(valid_labels)}")
    print(f"   Distribution: {dict(valid_labels['label'].value_counts())}")
    assert len(valid_labels) >= 600, "Need 600+ labels"
except Exception as e:
    print(f"❌ Labels: {e}")

# Check 3: Baseline model
try:
    report = json.load(open('data/metrics/baseline_report.json'))
    f1 = report['metrics']['test']['f1_macro']
    print(f"✅ Baseline Macro F1: {f1:.4f}")
    assert f1 >= 0.60, f"F1 too low: {f1:.4f} (need ≥0.60)"
    assert Path('models/baseline_tfidf_lr.pkl').exists()
    assert Path('data/metrics/baseline_confusion.png').exists()
except Exception as e:
    print(f"❌ Baseline: {e}")

# Check 4: Transformer model (optional)
try:
    report = json.load(open('data/metrics/transformer_report.json'))
    f1 = report['metrics']['test']['f1_macro']
    print(f"✅ Transformer Macro F1: {f1:.4f}")
    assert f1 >= 0.65, f"F1 too low: {f1:.4f} (need ≥0.65)"
    assert Path('models/transformer_distilroberta/best/config.json').exists()
    assert Path('data/metrics/transformer_confusion.png').exists()
except Exception as e:
    print(f"⚠️  Transformer: {e} (optional)")

# Check 5: Predictions
try:
    df_preds = pd.read_parquet('data/labels/preds.parquet')
    print(f"✅ Baseline predictions: {len(df_preds)}")
    assert 'pred_label' in df_preds.columns
    assert 'pred_proba' in df_preds.columns
except Exception as e:
    print(f"❌ Baseline predictions: {e}")

try:
    df_preds_t = pd.read_parquet('data/labels/preds_transformer.parquet')
    print(f"✅ Transformer predictions: {len(df_preds_t)}")
except Exception as e:
    print(f"⚠️  Transformer predictions: {e} (optional)")

print("="*60)
print("VERIFICATION COMPLETE!")
print("="*60)
EOF
```

**All checks should show ✅ (except transformer if skipped)**

---

## 🎓 For Presentation/Submission

### Key Artifacts to Show:

1. **Data Collection:**
   - "Collected 3,000+ real Reddit comments from r/politics"
   - Show `data/processed/comments.parquet` file size

2. **Manual Labeling:**
   - "Manually labeled 600 samples with balanced classes"
   - Show distribution chart from `labels_labeled.csv`

3. **Model Performance:**
   - **Baseline:** Macro F1 = X.XX (show `baseline_report.json`)
   - **Transformer:** Macro F1 = X.XX (show `transformer_report.json`)
   - Show both confusion matrices

4. **Dashboard:**
   - Live demo with "Compare Both" mode
   - Show agreement metrics
   - Export sample predictions

5. **Scalability:**
   - "Trained on 600 samples, can predict on 3,000+"
   - "GPU-accelerated for production use"
   - "Modular pipeline, easy to extend"

---

## 🔥 Quick Commands Summary

**For someone who wants to run everything:**

```bash
# Phase 1: Collect (15 min)
python src/crawl.py --subreddit politics --post_limit 50 --max_comments_per_post 2000 --mode hot --out_dir data/raw --posts_csv data/processed/posts.csv --comments_out data/processed/comments_raw.parquet
python src/clean.py --in_parquet data/processed/comments_raw.parquet --out_parquet data/processed/comments.parquet --drop_deleted true --drop_links true --strip_quotes true

# Phase 2: Sample + AI Labeling (15 min)
python src/balance_classes.py --in_parquet data/processed/comments.parquet --out_csv data/labels/labels_to_annotate_balanced.csv --n_per_class 200
pip install google-generativeai
python src/label_with_gemini.py --in_csv data/labels/labels_to_annotate_balanced.csv --out_csv data/labels/labels_gemini_suggested.csv --api_key YOUR_API_KEY --batch_size 10

# Phase 2.5: KEYBOARD REVIEW (1-2 hours instead of 4!)
python src/review_labels_interactive.py --in_csv data/labels/labels_gemini_suggested.csv --out_csv data/labels/labels_labeled.csv --autosave_every 10
# Press Enter to keep AI labels, or j/k/l to change. Auto-saves every 10 comments!

# Phase 3: Train (20 min)
python src/train_baseline.py --labeled_csv data/labels/labels_labeled.csv --full_parquet data/processed/comments.parquet --model_out models/baseline_tfidf_lr.pkl --report_out data/metrics/baseline_report.json --cm_out data/metrics/baseline_confusion.png --val_ratio 0.15 --test_ratio 0.15 --class_weight balanced --min_df 2 --ngram_low 1 --ngram_high 2
python src/train_transformer.py --labeled_csv data/labels/labels_labeled.csv --model_name distilroberta-base --output_dir models/transformer_distilroberta --val_ratio 0.15 --test_ratio 0.15 --max_length 196 --batch_size 8 --lr 3e-5 --epochs 4 --weight_decay 0.01 --patience 2 --class_weight balanced --report_out data/metrics/transformer_report.json --cm_out data/metrics/transformer_confusion.png

# Phase 4: Predict (3 min)
python src/infer_baseline.py --model models/baseline_tfidf_lr.pkl --in_parquet data/processed/comments.parquet --out_parquet data/labels/preds.parquet
python src/infer_transformer.py --model_dir models/transformer_distilroberta/best --in_parquet data/processed/comments.parquet --out_parquet data/labels/preds_transformer.parquet --max_length 196 --batch_size 64

# Phase 5: Launch
streamlit run app.py
```

---

## ⚠️ Common Issues & Solutions

### Issue: "Reddit API rate limit"
```bash
# Wait 60 seconds between large crawls
# Or reduce post_limit to 30-40
```

### Issue: "CUDA out of memory" (transformer training)
```bash
# Reduce batch size
python src/train_transformer.py ... --batch_size 4 --max_length 128
```

### Issue: "Not enough labeled data"
```bash
# You MUST manually label ≥600 samples
# This cannot be automated - it's the core work!
```

### Issue: "Low F1 scores"
```bash
# Check class balance in labels_labeled.csv
# Make sure each class has ≥150 samples
# Review labeling quality - consistency is key!
```

---

## 🎉 YOU'RE READY!

This is the **REAL PRODUCTION WORKFLOW** - not a test run!

**Total time: 5-6 hours** (mostly labeling)
**Result: Production-ready stance classifier with 600+ labeled samples**

**GO FOR IT!** 🚀
