"""
Reddit Crawler for Stance Classification Project

Fetches posts and comments from a specified subreddit using PRAW.
Saves raw JSON backups per post and aggregates data to CSV/Parquet.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import praw
import yaml
from dotenv import load_dotenv
from tqdm import tqdm


def hash_author(author: str) -> str:
    """
    Hash author name with SHA-256 for anonymization.
    
    Args:
        author: Reddit username (or placeholder like '[deleted]')
    
    Returns:
        Hexadecimal hash string
    """
    return hashlib.sha256(author.encode('utf-8')).hexdigest()


def extract_post_metadata(post: praw.models.Submission) -> Dict[str, Any]:
    """
    Extract metadata from a Reddit post.
    
    Args:
        post: PRAW Submission object
    
    Returns:
        Dictionary with post metadata
    """
    author_name = str(post.author) if post.author else '[deleted]'
    
    return {
        'post_id': post.id,
        'subreddit': str(post.subreddit),
        'title': post.title,
        'selftext': post.selftext,
        'created_utc': int(post.created_utc),
        'num_comments': post.num_comments,
        'score': post.score,
        'upvote_ratio': post.upvote_ratio,
        'link_flair_text': post.link_flair_text,
        'is_self': post.is_self,
        'over_18': post.over_18,
        'stickied': post.stickied,
        'permalink': post.permalink,
        'url': post.url if hasattr(post, 'url') else None,
        'author_hash': hash_author(author_name)
    }


def flatten_comment_tree(
    comment: praw.models.Comment,
    post_id: str,
    depth: int = 0
) -> List[Dict[str, Any]]:
    """
    Recursively flatten a comment tree into a list of comment dictionaries.
    
    Args:
        comment: PRAW Comment object
        post_id: Parent post ID
        depth: Current depth in comment tree
    
    Returns:
        List of comment dictionaries
    """
    comments = []
    
    # Skip MoreComments objects
    if isinstance(comment, praw.models.MoreComments):
        return comments
    
    # Extract comment data
    author_name = str(comment.author) if comment.author else '[deleted]'
    
    comment_data = {
        'comment_id': comment.id,
        'post_id': post_id,
        'parent_id': comment.parent_id,
        'body': comment.body,
        'created_utc': int(comment.created_utc),
        'score': comment.score,
        'depth': depth,
        'is_submitter': comment.is_submitter,
        'controversiality': comment.controversiality,
        'edited': bool(comment.edited),
        'distinguished': comment.distinguished,
        'permalink': comment.permalink,
        'author_hash': hash_author(author_name)
    }
    
    comments.append(comment_data)
    
    # Recursively process replies
    if hasattr(comment, 'replies'):
        for reply in comment.replies:
            comments.extend(flatten_comment_tree(reply, post_id, depth + 1))
    
    return comments


def crawl_subreddit(
    reddit: praw.Reddit,
    subreddit_name: str,
    post_limit: int,
    max_comments_per_post: int,
    out_dir: Path,
    mode: str = 'hot',
    time_filter: str = 'day'
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Crawl a subreddit for posts and comments.
    
    Args:
        reddit: Authenticated PRAW Reddit instance
        subreddit_name: Name of subreddit to crawl
        post_limit: Maximum number of posts to fetch
        max_comments_per_post: Maximum comments per post
        out_dir: Directory to save raw JSON files
        mode: Post sorting mode ('hot', 'top', 'new')
        time_filter: Time filter for top posts
    
    Returns:
        Tuple of (posts_list, comments_list)
    """
    subreddit = reddit.subreddit(subreddit_name)
    posts_data = []
    all_comments = []
    
    print(f"\n🔍 Fetching {mode} {post_limit} posts from r/{subreddit_name}...")
    
    # Fetch posts based on mode
    if mode == 'hot':
        posts = list(subreddit.hot(limit=post_limit))
    elif mode == 'top':
        posts = list(subreddit.top(time_filter=time_filter, limit=post_limit))
    else:  # new
        posts = list(subreddit.new(limit=post_limit))
    
    print(f"✅ Retrieved {len(posts)} posts. Now fetching comments...\n")
    
    for post in tqdm(posts, desc="Processing posts", unit="post"):
        try:
            # Extract post metadata
            post_meta = extract_post_metadata(post)
            posts_data.append(post_meta)
            
            # Sort comments by top (most upvoted first)
            post.comment_sort = "top"
            
            # Fetch ALL comments (replace MoreComments completely)
            # limit=None means expand all "load more comments"
            print(f"\n   Expanding all comments for post {post.id}...")
            post.comments.replace_more(limit=None)
            
            # Flatten comment tree using the built-in list() method
            all_post_comments = post.comments.list()
            
            # Convert to our format
            post_comments = []
            for comment in all_post_comments[:max_comments_per_post]:
                # Skip MoreComments objects (shouldn't exist after replace_more)
                if isinstance(comment, praw.models.MoreComments):
                    continue
                
                author_name = str(comment.author) if comment.author else '[deleted]'
                
                # Calculate depth manually
                depth = 0
                parent = comment.parent()
                while hasattr(parent, 'parent') and parent.id != post.id:
                    depth += 1
                    parent = parent.parent()
                
                comment_data = {
                    'comment_id': comment.id,
                    'post_id': post.id,
                    'parent_id': comment.parent_id,
                    'body': comment.body,
                    'created_utc': int(comment.created_utc),
                    'score': comment.score,
                    'depth': depth,
                    'is_submitter': comment.is_submitter,
                    'controversiality': comment.controversiality,
                    'edited': bool(comment.edited),
                    'distinguished': comment.distinguished,
                    'permalink': comment.permalink,
                    'author_hash': hash_author(author_name)
                }
                post_comments.append(comment_data)
            
            all_comments.extend(post_comments)
            print(f"   ✓ Got {len(post_comments)} comments")
            
            # Save raw JSON backup
            raw_data = {
                'post': post_meta,
                'comments': post_comments,
                'fetch_timestamp': int(time.time())
            }
            
            json_path = out_dir / f"{post.id}.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(raw_data, f, indent=2, ensure_ascii=False)
            
            # Rate limiting: small delay between posts
            time.sleep(0.5)
            
        except Exception as e:
            print(f"\n⚠️  Error processing post {post.id}: {e}")
            continue
    
    return posts_data, all_comments


def save_data(
    posts_data: List[Dict[str, Any]],
    comments_data: List[Dict[str, Any]],
    posts_csv_path: Path,
    comments_parquet_path: Path
) -> None:
    """
    Save posts and comments to CSV and Parquet files.
    
    Args:
        posts_data: List of post dictionaries
        comments_data: List of comment dictionaries
        posts_csv_path: Output path for posts CSV
        comments_parquet_path: Output path for comments Parquet
    """
    print(f"\n💾 Saving data...")
    
    # Save posts to CSV
    if posts_data:
        posts_df = pd.DataFrame(posts_data)
        posts_df.to_csv(posts_csv_path, index=False, encoding='utf-8')
        print(f"✅ Saved {len(posts_data)} posts to {posts_csv_path}")
    else:
        print("⚠️  No posts to save")
    
    # Save comments to Parquet
    if comments_data:
        comments_df = pd.DataFrame(comments_data)
        comments_df.to_parquet(comments_parquet_path, index=False, engine='pyarrow')
        print(f"✅ Saved {len(comments_data)} comments to {comments_parquet_path}")
    else:
        print("⚠️  No comments to save")


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config.yaml
    
    Returns:
        Configuration dictionary
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"⚠️  Config file not found: {config_path}")
        return {}


def main() -> None:
    """Main entry point for the crawler."""
    # Load environment variables
    load_dotenv()
    
    # Load config
    config = load_config()
    reddit_config = config.get('reddit', {})
    paths_config = config.get('paths', {})
    
    # Parse CLI arguments
    parser = argparse.ArgumentParser(
        description="Crawl Reddit posts and comments for stance classification"
    )
    parser.add_argument(
        '--subreddit',
        type=str,
        default=reddit_config.get('subreddit', 'politics'),
        help='Subreddit name to crawl'
    )
    parser.add_argument(
        '--post_limit',
        type=int,
        default=reddit_config.get('post_limit', 200),
        help='Maximum number of posts to fetch'
    )
    parser.add_argument(
        '--max_comments_per_post',
        type=int,
        default=reddit_config.get('max_comments_per_post', 1000),
        help='Maximum comments per post'
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='hot',
        choices=['hot', 'top', 'new'],
        help='Post sorting mode: hot (trending), top (most upvoted), or new (newest)'
    )
    parser.add_argument(
        '--time_filter',
        type=str,
        default='day',
        choices=['hour', 'day', 'week', 'month', 'year', 'all'],
        help='Time filter for top posts (only used if mode=top)'
    )
    parser.add_argument(
        '--out_dir',
        type=str,
        default=paths_config.get('raw_dir', 'data/raw'),
        help='Directory for raw JSON backups'
    )
    parser.add_argument(
        '--posts_csv',
        type=str,
        default=paths_config.get('posts_csv', 'data/processed/posts.csv'),
        help='Output path for posts CSV'
    )
    parser.add_argument(
        '--comments_out',
        type=str,
        default=paths_config.get('comments_raw', 'data/processed/comments_raw.parquet'),
        help='Output path for comments Parquet'
    )
    
    args = parser.parse_args()
    
    # Validate environment variables
    client_id = os.getenv('REDDIT_CLIENT_ID')
    client_secret = os.getenv('REDDIT_CLIENT_SECRET')
    user_agent = os.getenv('REDDIT_USER_AGENT')
    
    if not all([client_id, client_secret, user_agent]):
        print("❌ Error: Missing Reddit API credentials in .env file")
        print("   Please set REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, and REDDIT_USER_AGENT")
        sys.exit(1)
    
    # Create output directories
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    posts_csv_path = Path(args.posts_csv)
    posts_csv_path.parent.mkdir(parents=True, exist_ok=True)
    
    comments_parquet_path = Path(args.comments_out)
    comments_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize Reddit client
    print("🔐 Authenticating with Reddit API...")
    try:
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent
        )
        # Test authentication
        reddit.user.me()
        print("✅ Authentication successful\n")
    except Exception as e:
        print(f"❌ Authentication failed: {e}")
        sys.exit(1)
    
    # Crawl subreddit
    posts_data, comments_data = crawl_subreddit(
        reddit=reddit,
        subreddit_name=args.subreddit,
        post_limit=args.post_limit,
        max_comments_per_post=args.max_comments_per_post,
        out_dir=out_dir,
        mode=args.mode,
        time_filter=args.time_filter
    )
    
    # Save aggregated data
    save_data(
        posts_data=posts_data,
        comments_data=comments_data,
        posts_csv_path=posts_csv_path,
        comments_parquet_path=comments_parquet_path
    )
    
    print("\n🎉 Crawling complete!")
    print(f"   Posts: {len(posts_data)}")
    print(f"   Comments: {len(comments_data)}")
    print(f"   Raw JSONs: {out_dir}")


if __name__ == "__main__":
    main()
