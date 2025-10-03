# 🚀 QUICK START - Get Better Results NOW

## Current Status ❌
- 88 comments (too few!)
- Macro F1: 0.49 (poor)
- Imbalanced classes (70% neutral)

## Goal ✅
- 3,000+ comments
- Macro F1: 0.65-0.70 (good)
- Balanced classes (33% each)

## 3 Commands to Fix Everything

### 1️⃣ Get MORE data (5-10 min)
```bash
python src/crawl.py --subreddit politics --post_limit 50 --max_comments_per_post 2000 --mode hot
```

### 2️⃣ Clean data (30 sec)
```bash
python src/clean.py --in_parquet data/processed/comments_raw.parquet --out_parquet data/processed/comments.parquet --drop_deleted true --drop_links true --strip_quotes true
```

### 3️⃣ Create balanced sample for labeling (30 sec)
```bash
python src/balance_classes.py --in_parquet data/processed/comments.parquet --out_csv data/labels/labels_to_annotate_balanced.csv --n_per_class 200
```

## ⏰ Then: Manual Work (2-4 hours)

Open `data/labels/labels_to_annotate_balanced.csv` and fill the `label` column:
- `support` - Agrees with something
- `oppose` - Disagrees with something  
- `neutral` - Neutral/unclear

Save as `data/labels/labels_labeled.csv`

## 🎯 Finally: Retrain & See Results

```bash
# Train with balanced data
python src/train_baseline.py --labeled_csv data/labels/labels_labeled.csv --full_parquet data/processed/comments.parquet --model_out models/baseline_tfidf_lr.pkl --report_out data/metrics/baseline_report.json --cm_out data/metrics/baseline_confusion.png

# Predict on all
python src/infer_baseline.py --model models/baseline_tfidf_lr.pkl --in_parquet data/processed/comments.parquet --out_parquet data/labels/preds.parquet

# View dashboard
streamlit run app.py
```

## 📊 Expected Results

**Before:** Macro F1 = 0.49  
**After:** Macro F1 = 0.65-0.70

That's **38% improvement**! 🎉

---

## 📚 Next Steps

- See [`FULL_PRODUCTION_RUN.md`](FULL_PRODUCTION_RUN.md) for complete workflow with AI labeling
- See [`docs/`](docs/) for detailed technical documentation
