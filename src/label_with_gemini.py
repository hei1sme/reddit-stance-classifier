"""
AI-Assisted Labeling using Google Gemini API

Uses Gemini to pre-label comments for stance classification.
Human review still required for quality assurance.

Usage:
    python src/label_with_gemini.py \
        --in_csv data/labels/labels_to_annotate_balanced.csv \
        --out_csv data/labels/labels_gemini_suggested.csv \
        --api_key YOUR_API_KEY \
        --batch_size 10
"""

import argparse
import time
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from tqdm import tqdm

try:
    import google.generativeai as genai
except ImportError:
    print("❌ Error: google-generativeai not installed")
    print("Run: pip install google-generativeai")
    exit(1)


# Stance classification prompt
SYSTEM_PROMPT = """You are an expert at analyzing political stance in social media comments.

Your task: Classify the stance of Reddit comments about political topics.

Classes:
- support: The comment agrees with, endorses, or advocates for a political position, policy, or figure
- oppose: The comment disagrees with, criticizes, or argues against a political position, policy, or figure  
- neutral: The comment is factual, asks questions, provides information without clear opinion, or stance is unclear

Guidelines:
1. Focus on the MAIN stance of the comment
2. Look for opinion words, sentiment, agreement/disagreement indicators
3. Consider context: sarcasm, irony, rhetorical questions
4. When uncertain, prefer "neutral"
5. Ignore spam, off-topic, or incoherent text → label as "neutral"

Output format: Return ONLY ONE WORD (support/oppose/neutral) with no explanation.
"""


def setup_gemini(api_key: str, model_name: str = "gemini-2.5-flash-lite") -> Any:
    """
    Initialize Gemini API.
    
    Args:
        api_key: Google API key
        model_name: Model to use (default: gemini-2.5-flash-lite - cheapest and newest!)
    
    Returns:
        Gemini model instance
    """
    genai.configure(api_key=api_key)
    
    # Use Gemini 2.5 Flash-Lite - smallest, fastest, and most cost-effective
    # Cost: $0.10 per 1M input tokens, $0.40 per 1M output tokens
    # 600 comments ≈ 60K input tokens ≈ $0.006, output ≈ $0.002 = ~$0.008 total!
    model = genai.GenerativeModel(
        model_name=model_name,
        generation_config={
            "temperature": 0.1,  # Low temperature for consistent classification
            "top_p": 0.95,
            "top_k": 40,
            "max_output_tokens": 10,  # Only need 1 word!
        }
    )
    
    return model


def classify_batch(
    model: Any,
    comments: List[str],
    batch_idx: int
) -> List[str]:
    """
    Classify a batch of comments.
    
    Args:
        model: Gemini model instance
        comments: List of comment texts
        batch_idx: Batch index for progress tracking
    
    Returns:
        List of predicted labels
    """
    labels = []
    
    for i, comment in enumerate(comments):
        try:
            # Build prompt
            prompt = f"{SYSTEM_PROMPT}\n\nComment:\n{comment}\n\nStance:"
            
            # Call API
            response = model.generate_content(prompt)
            
            # Parse response
            label_text = response.text.strip().lower()
            
            # Validate label
            if label_text in ['support', 'oppose', 'neutral']:
                label = label_text
            elif 'support' in label_text:
                label = 'support'
            elif 'oppos' in label_text:  # oppose/opposed/opposing
                label = 'oppose'
            else:
                label = 'neutral'
            
            labels.append(label)
            
            # Rate limiting (15 requests per minute for free tier with gemini-2.5-flash-lite)
            time.sleep(4.5)  # ~13 requests/min to be safe (well under 15/min limit)
            
        except Exception as e:
            print(f"\n⚠️  Error on batch {batch_idx}, comment {i}: {e}")
            print(f"   Comment preview: {comment[:100]}...")
            labels.append('neutral')  # Default to neutral on error
            time.sleep(2)  # Wait longer on error
    
    return labels


def main() -> None:
    """Main entry point for AI-assisted labeling."""
    parser = argparse.ArgumentParser(
        description="AI-assisted labeling using Google Gemini"
    )
    parser.add_argument(
        '--in_csv',
        type=str,
        required=True,
        help='Input CSV with comments to label'
    )
    parser.add_argument(
        '--out_csv',
        type=str,
        required=True,
        help='Output CSV with AI-suggested labels'
    )
    parser.add_argument(
        '--api_key',
        type=str,
        required=True,
        help='Google Gemini API key (get from https://aistudio.google.com/app/apikey)'
    )
    parser.add_argument(
        '--model_name',
        type=str,
        default='gemini-2.5-flash-lite',
        help='Gemini model to use (default: gemini-2.5-flash-lite - cheapest!)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=10,
        help='Process in batches (for progress tracking, default: 10)'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of comments to label (for testing)'
    )
    
    args = parser.parse_args()
    
    # Validate input
    input_path = Path(args.in_csv)
    if not input_path.exists():
        print(f"❌ Error: Input file not found: {args.in_csv}")
        return
    
    # Load data
    print(f"📂 Loading comments from {args.in_csv}...")
    df = pd.read_csv(args.in_csv)
    
    if 'body_clean' not in df.columns:
        print("❌ Error: Input CSV must have 'body_clean' column")
        return
    
    # Apply limit if specified
    if args.limit:
        df = df.head(args.limit)
        print(f"   Limited to {len(df)} comments for testing")
    
    print(f"   Loaded {len(df)} comments")
    
    # Setup Gemini
    print(f"\n🤖 Initializing Gemini API ({args.model_name})...")
    try:
        model = setup_gemini(args.api_key, args.model_name)
        print("✅ Gemini API ready")
    except Exception as e:
        print(f"❌ Error initializing Gemini: {e}")
        print("\nMake sure you have a valid API key from:")
        print("https://aistudio.google.com/app/apikey")
        return
    
    # Estimate cost and time
    estimated_tokens = len(df) * 100  # ~100 tokens per comment
    estimated_cost = (estimated_tokens / 1_000_000) * 0.10  # $0.10 per 1M input tokens (gemini-2.5-flash-lite)
    estimated_time = (len(df) * 4.5) / 60  # ~4.5 sec per comment (rate limit: 15 req/min)
    
    print(f"\n📊 Estimation:")
    print(f"   Comments: {len(df)}")
    print(f"   Estimated cost: ${estimated_cost:.4f}")
    print(f"   Estimated time: {estimated_time:.1f} minutes")
    
    # Confirm
    response = input("\n⚠️  Proceed with AI labeling? (yes/no): ")
    if response.lower() not in ['yes', 'y']:
        print("❌ Cancelled by user")
        return
    
    # Process in batches
    print(f"\n🚀 Starting AI labeling...")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Progress will be saved incrementally")
    
    all_labels = []
    comments = df['body_clean'].tolist()
    
    # Split into batches
    num_batches = (len(comments) + args.batch_size - 1) // args.batch_size
    
    for batch_idx in tqdm(range(num_batches), desc="Processing batches"):
        start_idx = batch_idx * args.batch_size
        end_idx = min(start_idx + args.batch_size, len(comments))
        
        batch_comments = comments[start_idx:end_idx]
        batch_labels = classify_batch(model, batch_comments, batch_idx)
        
        all_labels.extend(batch_labels)
        
        # Save progress every batch
        if (batch_idx + 1) % 5 == 0 or batch_idx == num_batches - 1:
            temp_df = df.iloc[:len(all_labels)].copy()
            temp_df['label_ai'] = all_labels
            temp_path = Path(args.out_csv).parent / f"temp_{Path(args.out_csv).name}"
            temp_df.to_csv(temp_path, index=False)
    
    # Add labels to dataframe
    df['label_ai'] = all_labels
    
    # Show label distribution
    print(f"\n📊 AI Label Distribution:")
    label_counts = df['label_ai'].value_counts()
    for label, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   - {label}: {count} ({percentage:.1f}%)")
    
    # Save results
    output_path = Path(args.out_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\n💾 Saving results to {args.out_csv}...")
    df.to_csv(args.out_csv, index=False)
    
    # Clean up temp file
    temp_path = Path(args.out_csv).parent / f"temp_{Path(args.out_csv).name}"
    if temp_path.exists():
        temp_path.unlink()
    
    print(f"✅ AI labeling complete!")
    print(f"\n⚠️  IMPORTANT: Human review required!")
    print(f"   - Open {args.out_csv} in Excel/VSCode")
    print(f"   - Review and correct 'label_ai' column")
    print(f"   - Focus on borderline cases (check ~10-20% sample)")
    print(f"   - Create final 'label' column with verified labels")
    print(f"   - Save as data/labels/labels_labeled.csv")
    print(f"\n💡 Quality check:")
    print(f"   - Sample 50-100 random comments")
    print(f"   - Calculate agreement rate with your judgment")
    print(f"   - If >85% agreement → AI is reliable, review less")
    print(f"   - If <70% agreement → review all labels carefully")


if __name__ == "__main__":
    main()
