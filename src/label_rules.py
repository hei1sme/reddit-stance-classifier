"""
Rule-Based Label Suggestion Module

Provides heuristic label suggestions based on keyword lexicons and
simple negation detection to speed up manual annotation.
"""

import argparse
import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from tqdm import tqdm


# Lexicons for stance detection
SUPPORT_KEYWORDS = [
    "agree", "right", "support", "good point", "+1", "correct",
    "absolutely", "exactly", "true", "yes", "definitely",
    "approve", "endorse", "back", "favor", "like this",
    "well said", "spot on", "this is right", "i support",
    "makes sense", "valid", "reasonable", "fair point"
]

OPPOSE_KEYWORDS = [
    "disagree", "wrong", "oppose", "nonsense", "lie", "terrible",
    "no way", "false", "incorrect", "bullshit", "bs",
    "ridiculous", "absurd", "stupid", "idiotic", "crazy",
    "garbage", "trash", "awful", "horrible", "against",
    "reject", "condemn", "hate", "terrible idea",
    "makes no sense", "invalid", "unreasonable"
]

NEGATION_WORDS = [
    "not", "never", "no", "isn't", "aren't", "wasn't", "weren't",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "can't",
    "cannot", "couldn't", "shouldn't", "hasn't", "haven't", "hadn't"
]


def tokenize_simple(text: str) -> List[str]:
    """
    Simple tokenization by splitting on whitespace and punctuation.
    
    Args:
        text: Input text
    
    Returns:
        List of tokens (lowercase)
    """
    # Replace punctuation with spaces, then split
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    tokens = text.split()
    return tokens


def find_keyword_positions(
    tokens: List[str],
    keywords: List[str]
) -> List[Tuple[int, str]]:
    """
    Find positions of keywords in token list.
    
    Args:
        tokens: List of tokens
        keywords: List of keywords to search for
    
    Returns:
        List of (position, keyword) tuples
    """
    positions = []
    
    # Check both single tokens and multi-word phrases
    for keyword in keywords:
        keyword_tokens = keyword.split()
        
        if len(keyword_tokens) == 1:
            # Single word keyword
            for i, token in enumerate(tokens):
                if token == keyword_tokens[0]:
                    positions.append((i, keyword))
        else:
            # Multi-word phrase
            for i in range(len(tokens) - len(keyword_tokens) + 1):
                if tokens[i:i+len(keyword_tokens)] == keyword_tokens:
                    positions.append((i, keyword))
    
    return positions


def find_negations(tokens: List[str]) -> List[int]:
    """
    Find positions of negation words in token list.
    
    Args:
        tokens: List of tokens
    
    Returns:
        List of negation positions
    """
    positions = []
    for i, token in enumerate(tokens):
        if token in NEGATION_WORDS:
            positions.append(i)
    return positions


def is_negated(keyword_pos: int, negation_positions: List[int], window: int = 3) -> bool:
    """
    Check if a keyword is negated by a nearby negation word.
    
    Args:
        keyword_pos: Position of the keyword
        negation_positions: List of negation word positions
        window: Maximum distance to consider (in tokens)
    
    Returns:
        True if keyword is negated
    """
    for neg_pos in negation_positions:
        # Check if negation is within window before the keyword
        if 0 < (keyword_pos - neg_pos) <= window:
            return True
    return False


def suggest_label(text: str) -> str:
    """
    Suggest a stance label based on keyword matching and negation handling.
    
    Args:
        text: Comment text
    
    Returns:
        Suggested label: 'support', 'oppose', or 'neutral'
    """
    if not isinstance(text, str) or not text.strip():
        return "neutral"
    
    # Tokenize
    tokens = tokenize_simple(text)
    
    if not tokens:
        return "neutral"
    
    # Find keywords and negations
    support_matches = find_keyword_positions(tokens, SUPPORT_KEYWORDS)
    oppose_matches = find_keyword_positions(tokens, OPPOSE_KEYWORDS)
    negation_positions = find_negations(tokens)
    
    # Count matches with negation handling
    support_score = 0
    oppose_score = 0
    
    # Process support keywords
    for pos, keyword in support_matches:
        if is_negated(pos, negation_positions):
            # Negated support → oppose
            oppose_score += 1
        else:
            support_score += 1
    
    # Process oppose keywords
    for pos, keyword in oppose_matches:
        if is_negated(pos, negation_positions):
            # Negated opposition → support
            support_score += 1
        else:
            oppose_score += 1
    
    # Make decision based on scores
    if support_score > oppose_score:
        return "support"
    elif oppose_score > support_score:
        return "oppose"
    else:
        # Tie or no matches
        return "neutral"


def add_label_suggestions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add label_suggested column to DataFrame.
    
    Args:
        df: DataFrame with body_clean column
    
    Returns:
        DataFrame with label_suggested column added
    """
    print("🤖 Generating label suggestions...")
    
    # Apply suggestion function to each comment
    tqdm.pandas(desc="Processing comments")
    df['label_suggested'] = df['body_clean'].progress_apply(suggest_label)
    
    # Count suggestions
    suggestion_counts = df['label_suggested'].value_counts()
    
    print("\n📊 Suggestion distribution:")
    for label, count in suggestion_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   - {label}: {count} ({percentage:.1f}%)")
    
    return df


def main() -> None:
    """Main entry point for the label suggestion script."""
    parser = argparse.ArgumentParser(
        description="Add heuristic label suggestions to sampled comments"
    )
    parser.add_argument(
        '--in_csv',
        type=str,
        required=True,
        help='Input CSV file (labels_to_annotate.csv)'
    )
    parser.add_argument(
        '--out_csv',
        type=str,
        required=True,
        help='Output CSV file with suggestions (labels_suggested.csv)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    in_path = Path(args.in_csv)
    if not in_path.exists():
        print(f"❌ Error: Input file not found: {in_path}")
        return
    
    # Load CSV
    print(f"📂 Loading comments from {in_path}...")
    df = pd.read_csv(in_path)
    
    print(f"   Loaded {len(df)} comments")
    print(f"   Columns: {list(df.columns)}")
    
    # Verify required columns
    if 'body_clean' not in df.columns:
        print("❌ Error: 'body_clean' column not found in CSV")
        return
    
    # Check if label column exists
    has_existing_labels = 'label' in df.columns
    if has_existing_labels:
        # Convert label column to string and check for filled values
        df['label'] = df['label'].astype(str)
        filled_labels = (df['label'] != '') & (df['label'] != 'nan') & df['label'].notna()
        n_filled = filled_labels.sum()
        print(f"   Found {n_filled} existing labels (will not overwrite)")
    
    # Add suggestions
    df = add_label_suggestions(df)
    
    # Show some examples
    print("\n📄 Sample suggestions (first 5):")
    for idx in range(min(5, len(df))):
        row = df.iloc[idx]
        text_preview = row['body_clean'][:60] + "..." if len(row['body_clean']) > 60 else row['body_clean']
        print(f"\n   [{idx+1}] {text_preview}")
        print(f"       Suggested: {row['label_suggested']}")
        if has_existing_labels and row['label']:
            print(f"       Existing: {row['label']}")
    
    # Save output
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving suggestions to {out_path}...")
    df.to_csv(out_path, index=False, encoding='utf-8')
    
    print(f"✅ Successfully saved {len(df)} comments with suggestions")
    print(f"\n📋 Output columns: {list(df.columns)}")
    
    print("\n✨ Next steps:")
    print("   1. Review the 'label_suggested' column")
    print("   2. Manually correct any incorrect suggestions in the 'label' column")
    print("   3. Fill in 'label' for 'neutral' suggestions (these are uncertain)")
    print("   4. Save the corrected file as 'labels_labeled.csv'")


if __name__ == "__main__":
    main()
