# RUNBOOK – Phase-by-Phase Commands

## 0) Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # fill Reddit credentials
```

## 1) Crawl

```bash
python src/crawl.py \
  --subreddit politics \
  --post_limit 200 \
  --max_comments_per_post 1000 \
  --out_dir data/raw \
  --posts_csv data/processed/posts.csv \
  --comments_out data/processed/comments_raw.parquet
```

## 2) Clean

```bash
python src/clean.py \
  --in_parquet data/processed/comments_raw.parquet \
  --out_parquet data/processed/comments.parquet \
  --drop_deleted true --drop_links true --strip_quotes true
```

## 3) Sample for Labeling (≈2.5k)

```bash
python src/sample_strategy.py \
  --in_parquet data/processed/comments.parquet \
  --n_samples 2500 \
  --strategy stratified_score_time_post \
  --out_csv data/labels/labels_to_annotate.csv
```

## 4) (Optional) Heuristic Pre-label

```bash
python src/label_rules.py \
  --in_csv data/labels/labels_to_annotate.csv \
  --out_csv data/labels/labels_suggested.csv
```

→ Manually correct to `data/labels/labels_labeled.csv`

## 5) Train Baseline

```bash
python src/train_baseline.py \
  --labeled_csv data/labels/labels_labeled.csv \
  --full_parquet data/processed/comments.parquet \
  --model_out models/baseline_tfidf_lr.pkl \
  --report_out data/metrics/baseline_report.json \
  --cm_out data/metrics/baseline_confusion.png \
  --val_ratio 0.15 --test_ratio 0.15 \
  --class_weight balanced \
  --min_df 2 --ngram_low 1 --ngram_high 2
```

## 6) Inference (Bulk)

```bash
python src/infer_baseline.py \
  --model models/baseline_tfidf_lr.pkl \
  --in_parquet data/processed/comments.parquet \
  --out_parquet data/labels/preds.parquet
```

## 7) Dashboard

```bash
streamlit run app.py
```

* Features: URL input, “Use sample data”, pie/bar stance, table with filters, export CSV.