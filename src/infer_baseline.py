"""
Bulk Inference Module

Applies trained model to predict stance labels on all cleaned comments.
Saves predictions with confidence scores.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm


def load_model(model_path: str):
    """
    Load trained model from joblib file.
    
    Args:
        model_path: Path to saved model
    
    Returns:
        Loaded sklearn pipeline
    """
    print(f"🔧 Loading model from {model_path}...")
    model = joblib.load(model_path)
    print(f"✅ Model loaded successfully")
    
    # Show model info
    if hasattr(model, 'classes_'):
        print(f"   Classes: {list(model.classes_)}")
    
    return model


def predict_bulk(
    model,
    texts: pd.Series
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predict labels and probabilities for all texts.
    
    Args:
        model: Trained sklearn pipeline
        texts: Series of text to predict
    
    Returns:
        Tuple of (predicted_labels, max_probabilities, all_probabilities)
    """
    print(f"\n🔮 Predicting on {len(texts)} comments...")
    
    # Predict probabilities
    probabilities = model.predict_proba(texts)
    
    # Get predicted class (argmax)
    pred_indices = np.argmax(probabilities, axis=1)
    pred_labels = model.classes_[pred_indices]
    
    # Get max probability for each prediction
    pred_proba = np.max(probabilities, axis=1)
    
    print(f"✅ Predictions complete")
    
    return pred_labels, pred_proba, probabilities


def analyze_predictions(
    pred_labels: np.ndarray,
    pred_proba: np.ndarray,
    classes: np.ndarray
) -> None:
    """
    Print statistics about predictions.
    
    Args:
        pred_labels: Predicted labels
        pred_proba: Prediction probabilities
        classes: Class names
    """
    print(f"\n📊 Prediction Statistics:")
    
    # Class distribution
    unique, counts = np.unique(pred_labels, return_counts=True)
    total = len(pred_labels)
    
    print(f"\n   Label distribution:")
    for label, count in zip(unique, counts):
        percentage = (count / total) * 100
        print(f"   - {label}: {count} ({percentage:.1f}%)")
    
    # Confidence statistics
    print(f"\n   Confidence statistics:")
    print(f"   - Mean:   {pred_proba.mean():.4f}")
    print(f"   - Median: {np.median(pred_proba):.4f}")
    print(f"   - Min:    {pred_proba.min():.4f}")
    print(f"   - Max:    {pred_proba.max():.4f}")
    
    # Confidence histogram buckets
    print(f"\n   Confidence distribution (buckets):")
    buckets = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    for i in range(len(buckets) - 1):
        low, high = buckets[i], buckets[i + 1]
        count = np.sum((pred_proba >= low) & (pred_proba < high))
        if i == len(buckets) - 2:  # Last bucket includes upper bound
            count = np.sum((pred_proba >= low) & (pred_proba <= high))
        percentage = (count / total) * 100
        print(f"   - [{low:.1f}, {high:.1f}]: {count} ({percentage:.1f}%)")
    
    # Low confidence predictions
    low_confidence_threshold = 0.5
    low_conf_count = np.sum(pred_proba < low_confidence_threshold)
    if low_conf_count > 0:
        percentage = (low_conf_count / total) * 100
        print(f"\n   ⚠️  Low confidence predictions (<{low_confidence_threshold}): {low_conf_count} ({percentage:.1f}%)")


def main() -> None:
    """Main entry point for bulk inference script."""
    parser = argparse.ArgumentParser(
        description="Apply trained model to predict on all comments"
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model (joblib file)'
    )
    parser.add_argument(
        '--in_parquet',
        type=str,
        required=True,
        help='Input Parquet file with cleaned comments'
    )
    parser.add_argument(
        '--out_parquet',
        type=str,
        required=True,
        help='Output Parquet file for predictions'
    )
    
    args = parser.parse_args()
    
    # Validate input files
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Error: Model file not found: {model_path}")
        return
    
    in_path = Path(args.in_parquet)
    if not in_path.exists():
        print(f"❌ Error: Input file not found: {in_path}")
        return
    
    # Load model
    model = load_model(args.model)
    
    # Load comments
    print(f"\n📂 Loading comments from {in_path}...")
    df = pd.read_parquet(in_path)
    print(f"   Loaded {len(df)} comments")
    print(f"   Columns: {list(df.columns)}")
    
    # Verify body_clean column exists
    if 'body_clean' not in df.columns:
        print("❌ Error: 'body_clean' column not found in input file")
        return
    
    # Remove any rows with missing text
    initial_count = len(df)
    df = df[df['body_clean'].notna() & (df['body_clean'].str.strip() != '')].copy()
    if len(df) < initial_count:
        print(f"   ⚠️  Dropped {initial_count - len(df)} rows with missing text")
    
    # Predict
    pred_labels, pred_proba, _ = predict_bulk(model, df['body_clean'])
    
    # Add predictions to dataframe
    df['pred_label'] = pred_labels
    df['pred_proba'] = pred_proba
    
    # Analyze predictions
    analyze_predictions(pred_labels, pred_proba, model.classes_)
    
    # Select output columns
    output_columns = [
        'comment_id',
        'post_id',
        'body_clean',
        'created_utc',
        'score',
        'pred_label',
        'pred_proba'
    ]
    
    # Verify all columns exist
    missing_cols = [col for col in output_columns if col not in df.columns]
    if missing_cols:
        print(f"\n⚠️  Warning: Missing columns: {missing_cols}")
        output_columns = [col for col in output_columns if col in df.columns]
    
    df_output = df[output_columns].copy()
    
    # Save predictions
    out_path = Path(args.out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving predictions to {out_path}...")
    df_output.to_parquet(out_path, index=False, engine='pyarrow')
    
    file_size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"✅ Successfully saved {len(df_output)} predictions ({file_size_mb:.2f} MB)")
    
    # Show sample predictions
    print(f"\n📄 Sample predictions (first 5):")
    for idx in range(min(5, len(df_output))):
        row = df_output.iloc[idx]
        text_preview = row['body_clean'][:60] + "..." if len(row['body_clean']) > 60 else row['body_clean']
        print(f"\n   [{idx+1}] {text_preview}")
        print(f"       Predicted: {row['pred_label']} (confidence: {row['pred_proba']:.4f})")
        print(f"       Score: {row['score']}")
    
    print(f"\n🎉 Bulk inference complete!")
    print(f"   Output: {out_path}")


if __name__ == "__main__":
    main()
