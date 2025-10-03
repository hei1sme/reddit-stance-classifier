# Contributing Guidelines

**Language**: Python 3.10+  
**Style**: PEP8; use type hints; Google-style docstrings.

**General**
- Each script should expose a CLI via `argparse`.
- Keep I/O paths configurable via `CONFIG.yaml` and CLI overrides.
- Persist intermediate artifacts in `data/` (do not print-only).
- Use `pandas` for tabular data; `scikit-learn` for baseline ML.
- Save models with `joblib` under `models/`.

**Logging & Reproducibility**
- Print concise logs to stdout (phase, counts, paths).
- Seed randomness where applicable.
- Do not hardcode secrets; read from `.env` or config.

**File Naming**
- `lowercase_with_underscores.py` for scripts.
- Keep functions small and testable.