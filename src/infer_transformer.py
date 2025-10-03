"""
Transformer Inference Module for Bulk Stance Classification

Loads a fine-tuned transformer model and performs bulk predictions
on Reddit comments using batched inference for efficiency.
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Label mapping (must match training)
LABEL_MAP = {
    0: 'neutral',
    1: 'oppose',
    2: 'support'
}


class CommentDataset(Dataset):
    """Dataset for tokenized comments."""
    
    def __init__(self, texts: List[str], tokenizer, max_length: int):
        """
        Initialize dataset.
        
        Args:
            texts: List of comment texts
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> dict:
        """Get tokenized item."""
        text = self.texts[idx]
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Remove batch dimension added by return_tensors='pt'
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }


def load_model_and_tokenizer(model_dir: str) -> Tuple:
    """
    Load fine-tuned model and tokenizer.
    
    Args:
        model_dir: Path to model directory
    
    Returns:
        Tuple of (model, tokenizer, device)
    """
    print(f"🔧 Loading model from {model_dir}...")
    
    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Device: {device}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    
    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()  # Set to evaluation mode
    
    print(f"✅ Model loaded successfully")
    print(f"   Model type: {model.config.model_type}")
    print(f"   Num labels: {model.config.num_labels}")
    
    return model, tokenizer, device


def predict_batch(
    model,
    dataloader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run batched prediction.
    
    Args:
        model: Fine-tuned model
        dataloader: DataLoader with tokenized comments
        device: Device to run on
    
    Returns:
        Tuple of (predicted_labels, predicted_probas)
    """
    all_preds = []
    all_probs = []
    
    print(f"\n🔮 Running predictions...")
    
    with torch.no_grad():  # Disable gradient computation
        for batch in tqdm(dataloader, desc="Processing batches"):
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            # Get logits and apply softmax
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            
            # Get predicted class and max probability
            max_probs, preds = torch.max(probs, dim=-1)
            
            # Move to CPU and convert to numpy
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(max_probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_probs)


def analyze_predictions(
    pred_labels: np.ndarray,
    pred_probs: np.ndarray
) -> None:
    """
    Print prediction statistics.
    
    Args:
        pred_labels: Array of predicted label indices
        pred_probs: Array of prediction probabilities
    """
    print(f"\n📊 Prediction Statistics:")
    
    # Label distribution
    print(f"\n   Label Distribution:")
    unique, counts = np.unique(pred_labels, return_counts=True)
    total = len(pred_labels)
    
    for label_id, count in zip(unique, counts):
        label_name = LABEL_MAP[label_id]
        percentage = (count / total) * 100
        print(f"   - {label_name}: {count} ({percentage:.1f}%)")
    
    # Confidence statistics
    print(f"\n   Confidence Statistics:")
    print(f"   - Mean:   {pred_probs.mean():.4f}")
    print(f"   - Median: {np.median(pred_probs):.4f}")
    print(f"   - Min:    {pred_probs.min():.4f}")
    print(f"   - Max:    {pred_probs.max():.4f}")
    print(f"   - Std:    {pred_probs.std():.4f}")
    
    # Confidence distribution
    print(f"\n   Confidence Distribution:")
    bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.0)]
    for low, high in bins:
        count = np.sum((pred_probs >= low) & (pred_probs < high))
        percentage = (count / total) * 100
        print(f"   - [{low:.2f}, {high:.2f}): {count} ({percentage:.1f}%)")
    
    # Per-class confidence
    print(f"\n   Average Confidence by Label:")
    for label_id in sorted(LABEL_MAP.keys()):
        label_name = LABEL_MAP[label_id]
        mask = pred_labels == label_id
        if mask.sum() > 0:
            avg_conf = pred_probs[mask].mean()
            print(f"   - {label_name}: {avg_conf:.4f}")


def main() -> None:
    """Main entry point for transformer inference script."""
    parser = argparse.ArgumentParser(
        description="Bulk inference with fine-tuned transformer"
    )
    parser.add_argument(
        '--model_dir',
        type=str,
        required=True,
        help='Path to fine-tuned model directory'
    )
    parser.add_argument(
        '--in_parquet',
        type=str,
        required=True,
        help='Input parquet file with comments'
    )
    parser.add_argument(
        '--out_parquet',
        type=str,
        required=True,
        help='Output parquet file for predictions'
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
        default=64,
        help='Batch size for inference (default: 64)'
    )
    
    args = parser.parse_args()
    
    # Validate paths
    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        print(f"❌ Error: Model directory not found: {model_dir}")
        return
    
    in_path = Path(args.in_parquet)
    if not in_path.exists():
        print(f"❌ Error: Input file not found: {in_path}")
        return
    
    # Load data
    print(f"📂 Loading data from {in_path}...")
    df = pd.read_parquet(in_path)
    print(f"   Loaded {len(df)} comments")
    
    # Check required columns
    required_cols = ['comment_id', 'body_clean']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"❌ Error: Missing required columns: {missing_cols}")
        return
    
    # Filter out empty comments
    df = df[df['body_clean'].notna() & (df['body_clean'].str.strip() != '')].copy()
    print(f"   Filtered to {len(df)} non-empty comments")
    
    if len(df) == 0:
        print("❌ Error: No valid comments to process")
        return
    
    # Load model and tokenizer
    model, tokenizer, device = load_model_and_tokenizer(str(model_dir))
    
    # Create dataset and dataloader
    print(f"\n📦 Creating dataset...")
    texts = df['body_clean'].tolist()
    dataset = CommentDataset(texts, tokenizer, args.max_length)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0  # Set to 0 to avoid multiprocessing issues on Windows
    )
    
    print(f"   Dataset size: {len(dataset)}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Num batches: {len(dataloader)}")
    
    # Run predictions
    pred_labels, pred_probs = predict_batch(model, dataloader, device)
    
    print(f"✅ Predictions complete!")
    
    # Map label indices to names
    df['pred_label'] = [LABEL_MAP[label_id] for label_id in pred_labels]
    df['pred_proba'] = pred_probs
    
    # Analyze predictions
    analyze_predictions(pred_labels, pred_probs)
    
    # Select output columns
    output_cols = ['comment_id', 'pred_label', 'pred_proba']
    
    # Add optional columns if they exist
    optional_cols = ['post_id', 'body_clean', 'created_utc', 'score']
    for col in optional_cols:
        if col in df.columns:
            output_cols.insert(-2, col)  # Insert before pred_label
    
    df_out = df[output_cols].copy()
    
    # Save predictions
    out_path = Path(args.out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving predictions to {out_path}...")
    df_out.to_parquet(out_path, index=False, engine='pyarrow')
    
    print(f"✅ Saved {len(df_out)} predictions")
    
    # Print sample predictions
    print(f"\n📋 Sample Predictions:")
    print(df_out.head(10).to_string(max_colwidth=50))
    
    print(f"\n🎉 Inference complete!")
    print(f"\n📁 Output saved to: {out_path}")


if __name__ == "__main__":
    main()
