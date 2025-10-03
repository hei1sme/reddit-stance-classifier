"""
Transformer Fine-tuning Module for Stance Classification

Fine-tunes pre-trained transformer models (DistilRoBERTa, DeBERTa, etc.)
for 3-class stance classification using HuggingFace Transformers.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from datasets import Dataset


# Label mapping
LABEL_MAP = {
    'neutral': 0,
    'oppose': 1,
    'support': 2
}

LABEL_NAMES = ['neutral', 'oppose', 'support']


def load_and_prepare_data(
    labeled_csv: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load and split labeled data.
    
    Args:
        labeled_csv: Path to labeled CSV
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        random_state: Random seed
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    print(f"📂 Loading labeled data from {labeled_csv}...")
    df = pd.read_csv(labeled_csv)
    
    # Filter for valid labels and convert to lowercase
    df['label'] = df['label'].astype(str).str.lower().str.strip()
    
    # Handle label_suggested fallback
    if 'label_suggested' in df.columns:
        mask_empty = (df['label'] == '') | (df['label'] == 'nan')
        df.loc[mask_empty, 'label'] = df.loc[mask_empty, 'label_suggested']
    
    # Filter valid labels
    valid_labels = list(LABEL_MAP.keys())
    df = df[df['label'].isin(valid_labels)].copy()
    
    print(f"   Loaded {len(df)} comments with valid labels")
    
    # Map labels to integers
    df['label_id'] = df['label'].map(LABEL_MAP)
    
    # Show label distribution
    print(f"\n📊 Label distribution:")
    label_counts = df['label'].value_counts()
    for label, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   - {label}: {count} ({percentage:.1f}%)")
    
    # Split data
    print(f"\n📊 Splitting data (val={val_ratio}, test={test_ratio})...")
    
    # First split: separate test set
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_state,
        stratify=df['label_id']
    )
    
    # Second split: separate validation from training
    val_ratio_adjusted = val_ratio / (1 - test_ratio)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio_adjusted,
        random_state=random_state,
        stratify=train_val_df['label_id']
    )
    
    print(f"   Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"   Val:   {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"   Test:  {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, val_df, test_df


def compute_balanced_class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """
    Compute balanced class weights from training data.
    
    Args:
        train_df: Training DataFrame with label_id column
    
    Returns:
        Tensor of class weights
    """
    labels = train_df['label_id'].values
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(labels),
        y=labels
    )
    
    print(f"\n⚖️  Computed class weights:")
    for i, weight in enumerate(class_weights):
        print(f"   - {LABEL_NAMES[i]}: {weight:.4f}")
    
    return torch.tensor(class_weights, dtype=torch.float32)


def create_dataset(df: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    """
    Create HuggingFace Dataset from DataFrame.
    
    Args:
        df: DataFrame with body_clean and label_id columns
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
    
    Returns:
        HuggingFace Dataset
    """
    # Prepare data
    texts = df['body_clean'].tolist()
    labels = df['label_id'].tolist()
    
    # Tokenize
    encodings = tokenizer(
        texts,
        truncation=True,
        padding='max_length',
        max_length=max_length,
        return_tensors=None
    )
    
    # Create dataset
    dataset_dict = {
        'input_ids': encodings['input_ids'],
        'attention_mask': encodings['attention_mask'],
        'labels': labels
    }
    
    return Dataset.from_dict(dataset_dict)


class WeightedTrainer(Trainer):
    """Custom Trainer with weighted loss for class imbalance."""
    
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute weighted cross-entropy loss.
        
        Args:
            model: The model being trained
            inputs: Dictionary of inputs including labels
            return_outputs: Whether to return model outputs along with loss
            num_items_in_batch: Number of items in batch (new in Transformers 4.x)
        
        Returns:
            Loss tensor, or tuple of (loss, outputs) if return_outputs=True
        """
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        if self.class_weights is not None:
            # Move weights to same device as logits
            weights = self.class_weights.to(logits.device)
            loss_fct = torch.nn.CrossEntropyLoss(weight=weights)
        else:
            loss_fct = torch.nn.CrossEntropyLoss()
        
        loss = loss_fct(logits, labels)
        
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred) -> Dict[str, float]:
    """
    Compute evaluation metrics.
    
    Args:
        eval_pred: Tuple of (predictions, labels)
    
    Returns:
        Dictionary of metrics
    """
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    
    # Compute metrics
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, average='macro', zero_division=0
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, _ = \
        precision_recall_fscore_support(labels, preds, average=None, zero_division=0)
    
    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision,
        'recall_macro': recall,
        'f1_macro': f1,
    }
    
    # Add per-class metrics
    for i, label_name in enumerate(LABEL_NAMES):
        if i < len(precision_per_class):
            metrics[f'{label_name}_precision'] = precision_per_class[i]
            metrics[f'{label_name}_recall'] = recall_per_class[i]
            metrics[f'{label_name}_f1'] = f1_per_class[i]
    
    return metrics


def evaluate_and_report(
    trainer: Trainer,
    test_dataset: Dataset,
    split_name: str
) -> Dict[str, Any]:
    """
    Evaluate model on a dataset split.
    
    Args:
        trainer: Trained Trainer
        test_dataset: Dataset to evaluate
        split_name: Name of the split (val/test)
    
    Returns:
        Dictionary with metrics
    """
    print(f"\n📈 Evaluating on {split_name} set...")
    
    # Get predictions
    predictions = trainer.predict(test_dataset)
    
    # Extract metrics
    metrics = predictions.metrics
    
    # Get predicted labels
    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids
    
    # Compute per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = \
        precision_recall_fscore_support(labels, preds, average=None, zero_division=0)
    
    # Build detailed metrics
    detailed_metrics = {
        'accuracy': float(metrics.get('test_accuracy', 0)),
        'precision_macro': float(metrics.get('test_precision_macro', 0)),
        'recall_macro': float(metrics.get('test_recall_macro', 0)),
        'f1_macro': float(metrics.get('test_f1_macro', 0)),
        'per_class': {}
    }
    
    print(f"   Accuracy:    {detailed_metrics['accuracy']:.4f}")
    print(f"   Precision:   {detailed_metrics['precision_macro']:.4f}")
    print(f"   Recall:      {detailed_metrics['recall_macro']:.4f}")
    print(f"   Macro F1:    {detailed_metrics['f1_macro']:.4f}")
    
    print(f"\n   Per-class metrics:")
    for i, label_name in enumerate(LABEL_NAMES):
        if i < len(precision_per_class):
            detailed_metrics['per_class'][label_name] = {
                'precision': float(precision_per_class[i]),
                'recall': float(recall_per_class[i]),
                'f1': float(f1_per_class[i]),
                'support': int(support_per_class[i])
            }
            print(f"   - {label_name}:")
            print(f"      Precision: {precision_per_class[i]:.4f}")
            print(f"      Recall:    {recall_per_class[i]:.4f}")
            print(f"      F1:        {f1_per_class[i]:.4f}")
            print(f"      Support:   {support_per_class[i]}")
    
    return detailed_metrics, preds, labels


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str
) -> None:
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        output_path: Path to save plot
    """
    print(f"\n📊 Generating confusion matrix...")
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Plot heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        cbar_kws={'label': 'Count'}
    )
    
    plt.title('Confusion Matrix (Test Set) - Transformer', fontsize=16, pad=20)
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
    """Main entry point for transformer training script."""
    parser = argparse.ArgumentParser(
        description="Fine-tune transformer for stance classification"
    )
    parser.add_argument(
        '--labeled_csv',
        type=str,
        required=True,
        help='Input CSV with labeled comments'
    )
    parser.add_argument(
        '--model_name',
        type=str,
        default='distilroberta-base',
        help='HuggingFace model name (default: distilroberta-base)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='models/transformer',
        help='Output directory for model checkpoints'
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
        '--max_length',
        type=int,
        default=196,
        help='Maximum sequence length (default: 196)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        help='Training batch size (default: 16)'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=3e-5,
        help='Learning rate (default: 3e-5)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=4,
        help='Number of training epochs (default: 4)'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=0.01,
        help='Weight decay (default: 0.01)'
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=2,
        help='Early stopping patience (default: 2)'
    )
    parser.add_argument(
        '--class_weight',
        type=str,
        default='balanced',
        choices=['balanced', 'none'],
        help='Class weighting strategy (default: balanced)'
    )
    parser.add_argument(
        '--report_out',
        type=str,
        default='data/metrics/transformer_report.json',
        help='Output path for metrics report (JSON)'
    )
    parser.add_argument(
        '--cm_out',
        type=str,
        default='data/metrics/transformer_confusion.png',
        help='Output path for confusion matrix (PNG)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not Path(args.labeled_csv).exists():
        print(f"❌ Error: Input file not found: {args.labeled_csv}")
        return
    
    # Load and split data
    train_df, val_df, test_df = load_and_prepare_data(
        args.labeled_csv,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )
    
    if len(train_df) == 0:
        print("❌ Error: No training data available")
        return
    
    # Load tokenizer and model
    print(f"\n🔧 Loading model: {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Create label mappings
    label2id = {label: i for i, label in enumerate(LABEL_NAMES)}
    id2label = {i: label for i, label in enumerate(LABEL_NAMES)}
    
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
        id2label=id2label,
        label2id=label2id
    )
    print(f"✅ Model loaded successfully with label mapping: {id2label}")
    
    # Create datasets
    print(f"\n📦 Creating datasets...")
    train_dataset = create_dataset(train_df, tokenizer, args.max_length)
    val_dataset = create_dataset(val_df, tokenizer, args.max_length)
    test_dataset = create_dataset(test_df, tokenizer, args.max_length)
    print(f"✅ Datasets created")
    
    # Compute class weights if needed
    class_weights = None
    if args.class_weight == 'balanced':
        class_weights = compute_balanced_class_weights(train_df)
    
    # Training arguments
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",  # Changed from evaluation_strategy
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_dir=str(output_dir / 'logs'),
        logging_steps=10,
        save_total_limit=2,
        seed=42,
        fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
    )
    
    # Create trainer
    trainer_class = WeightedTrainer if class_weights is not None else Trainer
    trainer_kwargs = {
        'model': model,
        'args': training_args,
        'train_dataset': train_dataset,
        'eval_dataset': val_dataset,
        'tokenizer': tokenizer,
        'compute_metrics': compute_metrics,
        'callbacks': [EarlyStoppingCallback(early_stopping_patience=args.patience)]
    }
    
    if class_weights is not None:
        trainer_kwargs['class_weights'] = class_weights
    
    trainer = trainer_class(**trainer_kwargs)
    
    # Train
    print(f"\n🚀 Starting training...")
    print(f"   Model: {args.model_name}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Learning rate: {args.lr}")
    print(f"   Max length: {args.max_length}")
    print(f"   Class weights: {args.class_weight}")
    print(f"   Early stopping patience: {args.patience}")
    
    trainer.train()
    
    print(f"\n✅ Training complete!")
    
    # Save best model
    best_model_dir = output_dir / 'best'
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    print(f"✅ Best model saved to {best_model_dir}")
    
    # Evaluate on validation and test sets
    val_metrics, _, _ = evaluate_and_report(trainer, val_dataset, "validation")
    test_metrics, test_preds, test_labels = evaluate_and_report(trainer, test_dataset, "test")
    
    # Plot confusion matrix
    plot_confusion_matrix(test_labels, test_preds, args.cm_out)
    
    # Build comprehensive report
    report = {
        'model_name': args.model_name,
        'model_type': 'Transformer (Fine-tuned)',
        'parameters': {
            'max_length': args.max_length,
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'epochs': args.epochs,
            'weight_decay': args.weight_decay,
            'early_stopping_patience': args.patience,
            'class_weight': args.class_weight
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
    
    print(f"\n🎉 Fine-tuning complete!")
    print(f"\n📊 Final Test Set Performance:")
    print(f"   Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"   Macro F1:  {test_metrics['f1_macro']:.4f}")
    print(f"\n📁 Artifacts saved:")
    print(f"   - Best model: {best_model_dir}")
    print(f"   - Report:     {report_path}")
    print(f"   - Confusion:  {args.cm_out}")


if __name__ == "__main__":
    main()
