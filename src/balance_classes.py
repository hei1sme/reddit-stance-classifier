"""
Class Balance Helper

Helps find more support/oppose comments from the full dataset
to create a balanced training set.
"""

import argparse
from pathlib import Path

import pandas as pd


def find_stance_comments(
    df: pd.DataFrame,
    target_label: str,
    keywords: list,
    n_samples: int = 200
) -> pd.DataFrame:
    """
    Find comments likely to have a specific stance based on keywords.
    
    Args:
        df: Input DataFrame with body_clean
        target_label: Target stance ('support' or 'oppose')
        keywords: List of keywords to search for
        n_samples: Number of samples to return
    
    Returns:
        DataFrame with comments likely matching the target stance
    """
    # Create keyword pattern
    pattern = '|'.join(keywords)
    
    # Find comments containing keywords
    mask = df['body_clean'].str.contains(pattern, case=False, na=False, regex=True)
    
    # Get matches
    matches = df[mask].copy()
    
    print(f"\n🔍 Found {len(matches)} comments with '{target_label}' keywords")
    
    # Sample if we have more than needed
    if len(matches) > n_samples:
        matches = matches.sample(n=n_samples, random_state=42)
        print(f"   Sampled {n_samples} for review")
    
    return matches


def create_balanced_sample(
    full_parquet: str,
    output_csv: str,
    n_per_class: int = 200
) -> None:
    """
    Create a balanced sample for manual labeling.
    
    Args:
        full_parquet: Path to full comments parquet
        output_csv: Output CSV path
        n_per_class: Target samples per class
    """
    print(f"📂 Loading comments from {full_parquet}...")
    df = pd.read_parquet(full_parquet)
    print(f"   Loaded {len(df)} comments")
    
    # Keywords for each stance
    support_keywords = [
        r'\bagree\b', r'\bsupport\b', r'\bright\b', r'\bcorrect\b',
        r'\bexactly\b', r'\babsolutely\b', r'\btrue\b', r'\bgood point\b',
        r'\bwell said\b', r'\bspot on\b', r'\bvalid\b', r'\breasonable\b',
        r'\bmakes sense\b', r'\bfavor\b', r'\bapprove\b', r'\bendorse\b'
    ]
    
    oppose_keywords = [
        r'\bdisagree\b', r'\bwrong\b', r'\boppose\b', r'\blie\b',
        r'\bfalse\b', r'\bincorrect\b', r'\bterrible\b', r'\bawful\b',
        r'\bridiculou\b', r'\babsurd\b', r'\bnonsense\b', r'\bbullshit\b',
        r'\bgarbage\b', r'\bagainst\b', r'\breject\b', r'\binvalid\b'
    ]
    
    # Find candidates for each class
    support_candidates = find_stance_comments(df, 'support', support_keywords, n_per_class)
    oppose_candidates = find_stance_comments(df, 'oppose', oppose_keywords, n_per_class)
    
    # Get neutral samples (random from remaining)
    used_ids = set(support_candidates['comment_id']).union(set(oppose_candidates['comment_id']))
    neutral_pool = df[~df['comment_id'].isin(used_ids)]
    
    print(f"\n🔍 Sampling {n_per_class} neutral comments from remaining pool...")
    if len(neutral_pool) >= n_per_class:
        neutral_candidates = neutral_pool.sample(n=n_per_class, random_state=42)
    else:
        neutral_candidates = neutral_pool
        print(f"   ⚠️  Only {len(neutral_candidates)} available")
    
    # Combine all
    balanced_df = pd.concat([
        support_candidates,
        oppose_candidates,
        neutral_candidates
    ], ignore_index=True)
    
    # Shuffle
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Add empty label column
    balanced_df['label'] = ''
    balanced_df['label_suggested'] = ''
    
    # Assign suggested labels based on which group they came from
    balanced_df.loc[balanced_df['comment_id'].isin(support_candidates['comment_id']), 'label_suggested'] = 'support'
    balanced_df.loc[balanced_df['comment_id'].isin(oppose_candidates['comment_id']), 'label_suggested'] = 'oppose'
    balanced_df.loc[balanced_df['comment_id'].isin(neutral_candidates['comment_id']), 'label_suggested'] = 'neutral'
    
    # Select columns for output
    output_columns = ['comment_id', 'post_id', 'body_clean', 'created_utc', 'score', 'label', 'label_suggested']
    output_columns = [col for col in output_columns if col in balanced_df.columns]
    
    df_output = balanced_df[output_columns].copy()
    
    # Save
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving balanced sample to {output_path}...")
    df_output.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"✅ Saved {len(df_output)} comments")
    print(f"\n📊 Suggested label distribution:")
    print(df_output['label_suggested'].value_counts())
    
    print(f"\n📝 Next steps:")
    print(f"   1. Open {output_path}")
    print(f"   2. Review the 'label_suggested' column")
    print(f"   3. Fill/correct the 'label' column manually")
    print(f"   4. Save as labels_labeled.csv when done")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Create balanced sample for manual labeling"
    )
    parser.add_argument(
        '--in_parquet',
        type=str,
        required=True,
        help='Input Parquet with all cleaned comments'
    )
    parser.add_argument(
        '--out_csv',
        type=str,
        required=True,
        help='Output CSV for balanced sample'
    )
    parser.add_argument(
        '--n_per_class',
        type=int,
        default=200,
        help='Target samples per class (default: 200)'
    )
    
    args = parser.parse_args()
    
    create_balanced_sample(
        full_parquet=args.in_parquet,
        output_csv=args.out_csv,
        n_per_class=args.n_per_class
    )


if __name__ == "__main__":
    main()
