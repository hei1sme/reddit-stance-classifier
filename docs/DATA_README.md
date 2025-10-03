# Data Notes

- **Anonymization**: replace author with `author_hash` (sha256(author)).
- **ToS**: use only public data; do not redistribute full raw dumps if not necessary.
- **Backups**: keep `data/raw/*.json` for reproducibility; training uses `processed/comments.parquet`.
- **Labeling**: store manual labels in `labels_labeled.csv` (3 classes).
- **Large-scale prediction**: `preds.parquet` holds model predictions & probabilities.
