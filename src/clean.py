"""
Text Cleaning Module for Reddit Comments

Normalizes and cleans comment text by removing URLs, emojis, quotes,
and filtering out deleted/removed content.
"""

import argparse
import re
from pathlib import Path
from typing import Optional

import emoji
import pandas as pd
from tqdm import tqdm


def remove_urls(text: str) -> str:
    """
    Remove URLs from text (http/https/www patterns).
    
    Args:
        text: Input text
    
    Returns:
        Text with URLs removed
    """
    # Remove http/https URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    # Remove www URLs
    text = re.sub(r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    return text


def remove_emojis(text: str) -> str:
    """
    Remove emojis from text.
    
    Args:
        text: Input text
    
    Returns:
        Text with emojis removed
    """
    return emoji.replace_emoji(text, replace='')


def strip_markdown_quotes(text: str) -> str:
    """
    Remove lines that start with '>' (Reddit quote syntax).
    
    Args:
        text: Input text with potential quote lines
    
    Returns:
        Text with quote lines removed
    """
    lines = text.split('\n')
    non_quote_lines = [line for line in lines if not line.strip().startswith('>')]
    return '\n'.join(non_quote_lines)


def normalize_whitespace(text: str) -> str:
    """
    Normalize excessive whitespace (multiple spaces, tabs, newlines).
    
    Args:
        text: Input text
    
    Returns:
        Text with normalized whitespace
    """
    # Replace multiple spaces with single space
    text = re.sub(r' +', ' ', text)
    # Replace multiple newlines with single newline
    text = re.sub(r'\n+', '\n', text)
    # Replace tabs with space
    text = text.replace('\t', ' ')
    return text.strip()


def clean_text(
    text: str,
    strip_quotes: bool = True,
    lowercase: bool = True
) -> str:
    """
    Apply full text cleaning pipeline.
    
    Args:
        text: Raw comment text
        strip_quotes: Whether to remove markdown quote lines
        lowercase: Whether to convert to lowercase
    
    Returns:
        Cleaned text
    """
    if not isinstance(text, str):
        return ""
    
    # Remove URLs
    text = remove_urls(text)
    
    # Remove emojis
    text = remove_emojis(text)
    
    # Strip markdown quotes if requested
    if strip_quotes:
        text = strip_markdown_quotes(text)
    
    # Normalize whitespace
    text = normalize_whitespace(text)
    
    # Convert to lowercase if requested
    if lowercase:
        text = text.lower()
    
    return text.strip()


def is_deleted_or_removed(text: str) -> bool:
    """
    Check if comment body is deleted or removed.
    
    Args:
        text: Comment body text
    
    Returns:
        True if text indicates deletion/removal
    """
    if not isinstance(text, str):
        return True
    
    text_lower = text.lower().strip()
    return text_lower in ['[deleted]', '[removed]', 'deleted', 'removed', '']


def is_only_link(text: str) -> bool:
    """
    Check if comment contains only URL-like content (minimal text).
    
    Args:
        text: Comment body text
    
    Returns:
        True if comment appears to be only a link
    """
    if not isinstance(text, str):
        return True
    
    # Remove common URL patterns
    text_no_urls = remove_urls(text)
    text_no_urls = text_no_urls.strip()
    
    # If nothing or very little remains after URL removal, it's likely only a link
    return len(text_no_urls) < 10


def is_bot_comment(text: str) -> bool:
    """
    Check if comment is from a bot (AutoModerator, etc.).
    
    Args:
        text: Comment body text
    
    Returns:
        True if comment appears to be from a bot
    """
    if not isinstance(text, str):
        return False
    
    text_lower = text.lower()
    
    # Common bot indicators
    bot_indicators = [
        'i am a bot',
        'this action was performed automatically',
        'contact the moderators',
        'as a reminder, this subreddit is for civil discussion',
        'automoderator',
        'beep boop'
    ]
    
    return any(indicator in text_lower for indicator in bot_indicators)


def clean_comments(
    df: pd.DataFrame,
    drop_deleted: bool = True,
    drop_links: bool = True,
    strip_quotes: bool = True
) -> pd.DataFrame:
    """
    Clean a DataFrame of Reddit comments.
    
    Args:
        df: Input DataFrame with 'body' column
        drop_deleted: Drop [deleted]/[removed] comments
        drop_links: Drop comments that are only links
        strip_quotes: Remove markdown quote lines
    
    Returns:
        Cleaned DataFrame
    """
    print(f"📊 Initial comment count: {len(df)}")
    
    # Create cleaned body column
    tqdm.pandas(desc="Cleaning text")
    df['body_clean'] = df['body'].progress_apply(
        lambda x: clean_text(x, strip_quotes=strip_quotes)
    )
    
    # Drop deleted/removed comments
    if drop_deleted:
        mask_deleted = df['body'].apply(is_deleted_or_removed)
        dropped_deleted = mask_deleted.sum()
        df = df[~mask_deleted].copy()
        print(f"🗑️  Dropped {dropped_deleted} deleted/removed comments")
    
    # Drop empty comments (after cleaning)
    mask_empty = df['body_clean'].str.strip() == ''
    dropped_empty = mask_empty.sum()
    df = df[~mask_empty].copy()
    if dropped_empty > 0:
        print(f"🗑️  Dropped {dropped_empty} empty comments (after cleaning)")
    
    # Drop link-only comments
    if drop_links:
        mask_links = df['body'].apply(is_only_link)
        dropped_links = mask_links.sum()
        df = df[~mask_links].copy()
        print(f"🗑️  Dropped {dropped_links} link-only comments")
    
    # Drop bot comments (AutoModerator, etc.)
    mask_bots = df['body'].apply(is_bot_comment)
    dropped_bots = mask_bots.sum()
    if dropped_bots > 0:
        df = df[~mask_bots].copy()
        print(f"🤖 Dropped {dropped_bots} bot comments")
    
    print(f"✅ Final comment count: {len(df)}")
    print(f"📉 Total removed: {len(df.index) - len(df)} comments")
    
    return df


def main() -> None:
    """Main entry point for the cleaning script."""
    parser = argparse.ArgumentParser(
        description="Clean and normalize Reddit comments"
    )
    parser.add_argument(
        '--in_parquet',
        type=str,
        required=True,
        help='Input Parquet file (comments_raw.parquet)'
    )
    parser.add_argument(
        '--out_parquet',
        type=str,
        required=True,
        help='Output Parquet file (comments.parquet)'
    )
    parser.add_argument(
        '--drop_deleted',
        type=lambda x: x.lower() == 'true',
        default=True,
        help='Drop [deleted]/[removed] comments (true/false)'
    )
    parser.add_argument(
        '--drop_links',
        type=lambda x: x.lower() == 'true',
        default=True,
        help='Drop link-only comments (true/false)'
    )
    parser.add_argument(
        '--strip_quotes',
        type=lambda x: x.lower() == 'true',
        default=True,
        help='Remove markdown quote lines (true/false)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    in_path = Path(args.in_parquet)
    if not in_path.exists():
        print(f"❌ Error: Input file not found: {in_path}")
        return
    
    # Load raw comments
    print(f"📂 Loading comments from {in_path}...")
    df = pd.read_parquet(in_path)
    
    print(f"\n📋 Input schema: {list(df.columns)}")
    
    # Clean comments
    print(f"\n🧹 Cleaning comments...")
    print(f"   - drop_deleted: {args.drop_deleted}")
    print(f"   - drop_links: {args.drop_links}")
    print(f"   - strip_quotes: {args.strip_quotes}\n")
    
    df_clean = clean_comments(
        df=df,
        drop_deleted=args.drop_deleted,
        drop_links=args.drop_links,
        strip_quotes=args.strip_quotes
    )
    
    # Select output columns
    output_columns = [
        'comment_id',
        'post_id',
        'parent_id',
        'body_clean',
        'created_utc',
        'score',
        'depth',
        'author_hash'
    ]
    
    # Verify all columns exist
    missing_cols = [col for col in output_columns if col not in df_clean.columns]
    if missing_cols:
        print(f"⚠️  Warning: Missing columns: {missing_cols}")
        output_columns = [col for col in output_columns if col in df_clean.columns]
    
    df_output = df_clean[output_columns].copy()
    
    # Save cleaned data
    out_path = Path(args.out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving cleaned comments to {out_path}...")
    df_output.to_parquet(out_path, index=False, engine='pyarrow')
    
    print(f"✅ Successfully saved {len(df_output)} cleaned comments")
    print(f"\n📋 Output schema: {list(df_output.columns)}")
    
    # Show sample
    if len(df_output) > 0:
        print(f"\n📄 Sample cleaned comment:")
        sample = df_output.iloc[0]
        print(f"   ID: {sample['comment_id']}")
        print(f"   Text: {sample['body_clean'][:100]}...")
        print(f"   Score: {sample['score']}")


if __name__ == "__main__":
    main()
