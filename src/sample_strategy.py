"""
Sampling Strategy Module for Reddit Comments

Selects diverse comments for manual labeling using stratified sampling
across score, time, and post dimensions.
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


def create_score_bins(df: pd.DataFrame, n_bins: int = 5) -> pd.Series:
    """
    Create score bins using quantiles.
    
    Args:
        df: DataFrame with 'score' column
        n_bins: Number of bins to create
    
    Returns:
        Series with bin labels
    """
    # Use quantile-based binning
    df['score_bin'] = pd.qcut(
        df['score'],
        q=n_bins,
        labels=[f'score_q{i+1}' for i in range(n_bins)],
        duplicates='drop'
    )
    return df['score_bin']


def create_time_bins(df: pd.DataFrame, n_bins: int = 5) -> pd.Series:
    """
    Create time bins (e.g., by day/period).
    
    Args:
        df: DataFrame with 'created_utc' column
        n_bins: Number of time bins to create
    
    Returns:
        Series with bin labels
    """
    # Convert Unix timestamp to datetime
    df['created_datetime'] = pd.to_datetime(df['created_utc'], unit='s')
    
    # Use quantile-based binning for time
    df['time_bin'] = pd.qcut(
        df['created_utc'],
        q=n_bins,
        labels=[f'time_q{i+1}' for i in range(n_bins)],
        duplicates='drop'
    )
    return df['time_bin']


def stratified_sample_score_time_post(
    df: pd.DataFrame,
    n_samples: int,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Perform stratified sampling across score, time, and post dimensions.
    
    Strategy:
    - Create score bins (quantiles)
    - Create time bins (quantiles)
    - Ensure representation from multiple posts
    - Sample proportionally from each stratum
    
    Args:
        df: Input DataFrame with comments
        n_samples: Target number of samples
        random_state: Random seed for reproducibility
    
    Returns:
        Sampled DataFrame
    """
    print(f"📊 Input dataset: {len(df)} comments")
    print(f"🎯 Target samples: {n_samples}")
    
    # Create a copy to avoid modifying original
    df_copy = df.copy()
    
    # Create bins
    print("\n🔢 Creating stratification bins...")
    
    # Determine number of bins based on data size
    # Use fewer bins for small datasets
    n_bins = min(5, max(2, len(df) // 20))
    print(f"   Using {n_bins} bins (adaptive based on data size)")
    
    # Score bins (adaptive quantiles)
    try:
        df_copy['score_bin'] = pd.qcut(
            df_copy['score'],
            q=n_bins,
            labels=[f'score_q{i+1}' for i in range(n_bins)],
            duplicates='drop'
        )
    except ValueError:
        # If qcut fails, use simple binning or assign all to one bin
        print("   ⚠️  Using single score bin (too few unique values)")
        df_copy['score_bin'] = 'score_q1'
    
    # Time bins (adaptive quantiles)
    try:
        df_copy['time_bin'] = pd.qcut(
            df_copy['created_utc'],
            q=n_bins,
            labels=[f'time_q{i+1}' for i in range(n_bins)],
            duplicates='drop'
        )
    except ValueError:
        # If qcut fails, use simple binning or assign all to one bin
        print("   ⚠️  Using single time bin (too few unique values)")
        df_copy['time_bin'] = 'time_q1'
    
    # Create combined stratification key
    df_copy['stratum'] = (
        df_copy['score_bin'].astype(str) + '_' +
        df_copy['time_bin'].astype(str) + '_' +
        df_copy['post_id'].astype(str)
    )
    
    # Count unique posts
    n_unique_posts = df_copy['post_id'].nunique()
    print(f"   - Unique posts: {n_unique_posts}")
    print(f"   - Score bins: {df_copy['score_bin'].nunique()}")
    print(f"   - Time bins: {df_copy['time_bin'].nunique()}")
    print(f"   - Total strata: {df_copy['stratum'].nunique()}")
    
    # Calculate samples per stratum (proportional allocation)
    stratum_counts = df_copy['stratum'].value_counts()
    total_comments = len(df_copy)
    
    # Determine sample size per stratum
    samples_per_stratum = {}
    for stratum, count in stratum_counts.items():
        # Proportional allocation
        proportion = count / total_comments
        n_stratum_samples = max(1, int(proportion * n_samples))
        samples_per_stratum[stratum] = min(n_stratum_samples, count)
    
    # Adjust to hit target exactly (if needed)
    total_allocated = sum(samples_per_stratum.values())
    if total_allocated != n_samples:
        # Adjust by adding/removing from largest strata
        diff = n_samples - total_allocated
        sorted_strata = sorted(samples_per_stratum.items(), key=lambda x: x[1], reverse=True)
        
        for i in range(abs(diff)):
            stratum = sorted_strata[i % len(sorted_strata)][0]
            if diff > 0:
                # Add samples (if we have room)
                max_possible = stratum_counts[stratum]
                if samples_per_stratum[stratum] < max_possible:
                    samples_per_stratum[stratum] += 1
            else:
                # Remove samples (if we have any)
                if samples_per_stratum[stratum] > 1:
                    samples_per_stratum[stratum] -= 1
    
    # Perform stratified sampling
    print("\n🎲 Performing stratified sampling...")
    sampled_dfs = []
    
    for stratum, n_stratum_samples in samples_per_stratum.items():
        stratum_df = df_copy[df_copy['stratum'] == stratum]
        
        if len(stratum_df) > 0:
            sample = stratum_df.sample(
                n=min(n_stratum_samples, len(stratum_df)),
                random_state=random_state
            )
            sampled_dfs.append(sample)
    
    # Combine all samples
    sampled_df = pd.concat(sampled_dfs, ignore_index=True)
    
    # Drop temporary columns
    sampled_df = sampled_df.drop(columns=['score_bin', 'time_bin', 'stratum'], errors='ignore')
    if 'created_datetime' in sampled_df.columns:
        sampled_df = sampled_df.drop(columns=['created_datetime'])
    
    print(f"✅ Sampled {len(sampled_df)} comments")
    
    return sampled_df


def print_sample_statistics(df: pd.DataFrame) -> None:
    """
    Print statistics about the sampled data.
    
    Args:
        df: Sampled DataFrame
    """
    print("\n📈 Sample Statistics:")
    print(f"   - Total comments: {len(df)}")
    print(f"   - Unique posts: {df['post_id'].nunique()}")
    print(f"   - Score range: [{df['score'].min()}, {df['score'].max()}]")
    print(f"   - Score mean: {df['score'].mean():.2f}")
    
    # Time range
    min_time = pd.to_datetime(df['created_utc'].min(), unit='s')
    max_time = pd.to_datetime(df['created_utc'].max(), unit='s')
    print(f"   - Time range: {min_time.date()} to {max_time.date()}")
    
    # Comments per post
    print("\n📊 Top 10 posts by comment count:")
    post_counts = df['post_id'].value_counts().head(10)
    for post_id, count in post_counts.items():
        print(f"   - {post_id}: {count} comments")
    
    # Score distribution
    print("\n📊 Score distribution (quantiles):")
    quantiles = df['score'].quantile([0.0, 0.25, 0.5, 0.75, 1.0])
    for q, val in quantiles.items():
        print(f"   - {int(q*100)}%: {val}")


def main() -> None:
    """Main entry point for the sampling script."""
    parser = argparse.ArgumentParser(
        description="Sample diverse comments for manual labeling"
    )
    parser.add_argument(
        '--in_parquet',
        type=str,
        required=True,
        help='Input Parquet file (cleaned comments)'
    )
    parser.add_argument(
        '--n_samples',
        type=int,
        default=2500,
        help='Number of comments to sample (default: 2500)'
    )
    parser.add_argument(
        '--strategy',
        type=str,
        default='stratified_score_time_post',
        choices=['stratified_score_time_post'],
        help='Sampling strategy to use'
    )
    parser.add_argument(
        '--out_csv',
        type=str,
        required=True,
        help='Output CSV file for annotation'
    )
    parser.add_argument(
        '--random_state',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    in_path = Path(args.in_parquet)
    if not in_path.exists():
        print(f"❌ Error: Input file not found: {in_path}")
        return
    
    # Load cleaned comments
    print(f"📂 Loading comments from {in_path}...")
    df = pd.read_parquet(in_path)
    
    print(f"   Loaded {len(df)} comments from {df['post_id'].nunique()} posts")
    
    # Validate we have enough data
    if len(df) < args.n_samples:
        print(f"⚠️  Warning: Requested {args.n_samples} samples but only have {len(df)} comments")
        print(f"   Adjusting target to {len(df)}")
        args.n_samples = len(df)
    
    # Perform sampling based on strategy
    print(f"\n🎯 Sampling strategy: {args.strategy}")
    
    if args.strategy == 'stratified_score_time_post':
        sampled_df = stratified_sample_score_time_post(
            df=df,
            n_samples=args.n_samples,
            random_state=args.random_state
        )
    else:
        print(f"❌ Error: Unknown strategy '{args.strategy}'")
        return
    
    # Print statistics
    print_sample_statistics(sampled_df)
    
    # Select output columns for annotation
    output_columns = [
        'comment_id',
        'post_id',
        'body_clean',
        'created_utc',
        'score'
    ]
    
    # Add empty label column for manual annotation
    sampled_df['label'] = ''
    output_columns.append('label')
    
    # Verify columns exist
    missing_cols = [col for col in output_columns if col not in sampled_df.columns]
    if missing_cols:
        print(f"⚠️  Warning: Missing columns: {missing_cols}")
        output_columns = [col for col in output_columns if col in sampled_df.columns]
    
    df_output = sampled_df[output_columns].copy()
    
    # Save to CSV
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving sampled comments to {out_path}...")
    df_output.to_csv(out_path, index=False, encoding='utf-8')
    
    print(f"✅ Successfully saved {len(df_output)} comments for annotation")
    print(f"\n📋 Output columns: {list(df_output.columns)}")
    
    # Show sample
    if len(df_output) > 0:
        print(f"\n📄 Sample rows (first 3):")
        for idx in range(min(3, len(df_output))):
            row = df_output.iloc[idx]
            print(f"\n   [{idx+1}] ID: {row['comment_id']}")
            print(f"       Text: {row['body_clean'][:80]}...")
            print(f"       Score: {row['score']}")
    
    print(f"\n✨ Ready for manual annotation!")
    print(f"   Fill the 'label' column with: support, oppose, or neutral")


if __name__ == "__main__":
    main()
