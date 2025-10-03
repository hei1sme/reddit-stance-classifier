"""
Baseline Model Training Module

Trains a TF-IDF + Logistic Regression classifier for stance classification.
Evaluates performance and saves model artifacts.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_and_merge_data(
    labeled_csv_path: str,
    full_parquet_path: str
) -> pd.DataFrame:
    """
    Load labeled data and merge with full comments to get body_clean.
    
    Args:
        labeled_csv_path: Path to CSV with labels
        full_parquet_path: Path to Parquet with all comments
    
    Returns:
        Merged DataFrame with body_clean and label columns
    """
    print(f"📂 Loading labeled data from {labeled_csv_path}...")
    labeled_df = pd.read_csv(labeled_csv_path)
    print(f"   Loaded {len(labeled_df)} labeled comments")
    
    print(f"📂 Loading full comments from {full_parquet_path}...")
    comments_df = pd.read_parquet(full_parquet_path)
    print(f"   Loaded {len(comments_df)} total comments")
    
    # Merge on comment_id
    print("\n🔗 Merging datasets...")
    merged_df = labeled_df.merge(
        comments_df[['comment_id', 'body_clean']],
        on='comment_id',
        how='left',
        suffixes=('_labeled', '_full')
    )
    
    # Use body_clean from full comments if available, otherwise from labeled
    if 'body_clean_full' in merged_df.columns:
        merged_df['body_clean'] = merged_df['body_clean_full'].fillna(
            merged_df.get('body_clean_labeled', '')
        )
        merged_df = merged_df.drop(columns=['body_clean_full', 'body_clean_labeled'], errors='ignore')
    
    print(f"✅ Merged {len(merged_df)} comments")
    
    return merged_df


def filter_valid_labels(
    df: pd.DataFrame,
    valid_labels: list = ['support', 'oppose', 'neutral']
) -> pd.DataFrame:
    """
    Filter DataFrame to only include valid labels.
    
    Args:
        df: Input DataFrame with label column
        valid_labels: List of valid label values
    
    Returns:
        Filtered DataFrame
    """
    print(f"\n🔍 Filtering for valid labels: {valid_labels}")
    
    # Convert to string and lowercase
    df['label'] = df['label'].astype(str).str.lower().str.strip()
    
    # Check for label_suggested column and use it if label is empty
    if 'label_suggested' in df.columns:
        mask_empty = (df['label'] == '') | (df['label'] == 'nan')
        df.loc[mask_empty, 'label'] = df.loc[mask_empty, 'label_suggested']
    
    initial_count = len(df)
    df = df[df['label'].isin(valid_labels)].copy()
    filtered_count = len(df)
    
    print(f"   Kept {filtered_count}/{initial_count} comments with valid labels")
    
    # Show label distribution
    label_counts = df['label'].value_counts()
    print(f"\n📊 Label distribution:")
    for label, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   - {label}: {count} ({percentage:.1f}%)")
    
    return df


def split_data(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and test sets.
    
    Args:
        df: Input DataFrame
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    print(f"\n📊 Splitting data (val={val_ratio}, test={test_ratio})...")
    
    # First split: separate test set
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_state,
        stratify=df['label']
    )
    
    # Second split: separate validation from training
    val_ratio_adjusted = val_ratio / (1 - test_ratio)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio_adjusted,
        random_state=random_state,
        stratify=train_val_df['label']
    )
    
    print(f"   Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"   Val:   {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"   Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, val_df, test_df


def build_pipeline(
    ngram_low: int = 1,
    ngram_high: int = 2,
    min_df: int = 2,
    class_weight: str = 'balanced',
    max_iter: int = 2000
) -> Pipeline:
    """
    Build TF-IDF + Logistic Regression pipeline.
    
    Args:
        ngram_low: Minimum n-gram size
        ngram_high: Maximum n-gram size
        min_df: Minimum document frequency
        class_weight: Class weight strategy
        max_iter: Maximum iterations for LR
    
    Returns:
        Scikit-learn Pipeline
    """
    print(f"\n🔧 Building pipeline...")
    print(f"   TF-IDF: ngram_range=({ngram_low}, {ngram_high}), min_df={min_df}")
    print(f"   LogReg: class_weight={class_weight}, max_iter={max_iter}")
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(ngram_low, ngram_high),
            min_df=min_df,
            max_features=10000,
            strip_accents='unicode',
            lowercase=True
        )),
        ('classifier', LogisticRegression(
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=42,
            solver='lbfgs'
        ))
    ])
    
    return pipeline


def evaluate_model(
    pipeline: Pipeline,
    X: pd.Series,
    y: pd.Series,
    split_name: str
) -> Dict[str, Any]:
    """
    Evaluate model on a dataset split.
    
    Args:
        pipeline: Trained pipeline
        X: Features (text)
        y: True labels
        split_name: Name of the split (train/val/test)
    
    Returns:
        Dictionary with metrics
    """
    print(f"\n📈 Evaluating on {split_name} set...")
    
    # Predict
    y_pred = pipeline.predict(X)
    
    # Calculate metrics
    accuracy = accuracy_score(y, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, y_pred, average='macro', zero_division=0
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = \
        precision_recall_fscore_support(y, y_pred, average=None, zero_division=0)
    
    # Get class names
    classes = pipeline.classes_
    
    print(f"   Accuracy:    {accuracy:.4f}")
    print(f"   Precision:   {precision:.4f}")
    print(f"   Recall:      {recall:.4f}")
    print(f"   Macro F1:    {f1:.4f}")
    
    print(f"\n   Per-class metrics:")
    for i, label in enumerate(classes):
        print(f"   - {label}:")
        print(f"      Precision: {precision_per_class[i]:.4f}")
        print(f"      Recall:    {recall_per_class[i]:.4f}")
        print(f"      F1:        {f1_per_class[i]:.4f}")
        print(f"      Support:   {support_per_class[i]}")
    
    # Build metrics dictionary
    metrics = {
        'accuracy': float(accuracy),
        'precision_macro': float(precision),
        'recall_macro': float(recall),
        'f1_macro': float(f1),
        'per_class': {}
    }
    
    for i, label in enumerate(classes):
        metrics['per_class'][label] = {
            'precision': float(precision_per_class[i]),
            'recall': float(recall_per_class[i]),
            'f1': float(f1_per_class[i]),
            'support': int(support_per_class[i])
        }
    
    return metrics, y_pred


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
    output_path: str
) -> None:
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        classes: Class names
        output_path: Path to save plot
    """
    print(f"\n📊 Generating confusion matrix...")
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Plot heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=classes,
        yticklabels=classes,
        cbar_kws={'label': 'Count'}
    )
    
    plt.title('Confusion Matrix (Test Set)', fontsize=16, pad=20)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved confusion matrix to {output_path}")


def main() -> None:
    """Main entry point for the training script."""
    parser = argparse.ArgumentParser(
        description="Train baseline TF-IDF + Logistic Regression model"
    )
    parser.add_argument(
        '--labeled_csv',
        type=str,
        required=True,
        help='Input CSV with labeled comments'
    )
    parser.add_argument(
        '--full_parquet',
        type=str,
        required=True,
        help='Input Parquet with all cleaned comments'
    )
    parser.add_argument(
        '--model_out',
        type=str,
        required=True,
        help='Output path for trained model (joblib)'
    )
    parser.add_argument(
        '--report_out',
        type=str,
        required=True,
        help='Output path for metrics report (JSON)'
    )
    parser.add_argument(
        '--cm_out',
        type=str,
        required=True,
        help='Output path for confusion matrix (PNG)'
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.15,
        help='Validation set ratio (default: 0.15)'
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.15,
        help='Test set ratio (default: 0.15)'
    )
    parser.add_argument(
        '--class_weight',
        type=str,
        default='balanced',
        help='Class weight strategy (default: balanced)'
    )
    parser.add_argument(
        '--min_df',
        type=int,
        default=2,
        help='Minimum document frequency for TF-IDF (default: 2)'
    )
    parser.add_argument(
        '--ngram_low',
        type=int,
        default=1,
        help='Minimum n-gram size (default: 1)'
    )
    parser.add_argument(
        '--ngram_high',
        type=int,
        default=2,
        help='Maximum n-gram size (default: 2)'
    )
    
    args = parser.parse_args()
    
    # Load and merge data
    df = load_and_merge_data(args.labeled_csv, args.full_parquet)
    
    # Filter for valid labels
    df = filter_valid_labels(df)
    
    if len(df) == 0:
        print("❌ Error: No valid labeled data found")
        return
    
    # Split data
    train_df, val_df, test_df = split_data(
        df,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )
    
    # Prepare features and labels
    X_train, y_train = train_df['body_clean'], train_df['label']
    X_val, y_val = val_df['body_clean'], val_df['label']
    X_test, y_test = test_df['body_clean'], test_df['label']
    
    # Build pipeline
    pipeline = build_pipeline(
        ngram_low=args.ngram_low,
        ngram_high=args.ngram_high,
        min_df=args.min_df,
        class_weight=args.class_weight
    )
    
    # Train model
    print(f"\n🚀 Training model...")
    pipeline.fit(X_train, y_train)
    print(f"✅ Training complete")
    
    # Get vocabulary size
    vocab_size = len(pipeline.named_steps['tfidf'].vocabulary_)
    print(f"   Vocabulary size: {vocab_size} features")
    
    # Evaluate on all splits
    train_metrics, _ = evaluate_model(pipeline, X_train, y_train, "train")
    val_metrics, _ = evaluate_model(pipeline, X_val, y_val, "validation")
    test_metrics, y_test_pred = evaluate_model(pipeline, X_test, y_test, "test")
    
    # Plot confusion matrix
    plot_confusion_matrix(
        y_test.values,
        y_test_pred,
        pipeline.classes_,
        args.cm_out
    )
    
    # Build comprehensive report
    report = {
        'model_type': 'TF-IDF + Logistic Regression',
        'parameters': {
            'ngram_range': [args.ngram_low, args.ngram_high],
            'min_df': args.min_df,
            'class_weight': args.class_weight,
            'vocabulary_size': vocab_size
        },
        'data_split': {
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
            'val_ratio': args.val_ratio,
            'test_ratio': args.test_ratio
        },
        'label_distribution': {
            'train': train_df['label'].value_counts().to_dict(),
            'val': val_df['label'].value_counts().to_dict(),
            'test': test_df['label'].value_counts().to_dict()
        },
        'metrics': {
            'train': train_metrics,
            'validation': val_metrics,
            'test': test_metrics
        }
    }
    
    # Save report
    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving metrics report to {report_path}...")
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Saved metrics report")
    
    # Save model
    model_path = Path(args.model_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving model to {model_path}...")
    joblib.dump(pipeline, model_path)
    print(f"✅ Saved model ({model_path.stat().st_size / 1024:.1f} KB)")
    
    print(f"\n🎉 Training complete!")
    print(f"\n📊 Final Test Set Performance:")
    print(f"   Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"   Macro F1:  {test_metrics['f1_macro']:.4f}")
    print(f"\n📁 Artifacts saved:")
    print(f"   - Model:      {model_path}")
    print(f"   - Report:     {report_path}")
    print(f"   - Confusion:  {args.cm_out}")


if __name__ == "__main__":
    main()
