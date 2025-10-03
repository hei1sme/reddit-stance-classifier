"""
Interactive Keyboard-Driven Label Review Tool

Allows rapid review and correction of AI-generated labels using keyboard shortcuts.
Shows one comment at a time with AI suggestion and confidence.

Usage:
    python src/review_labels_interactive.py \
        --in_csv data/labels/labels_gemini_suggested.csv \
        --out_csv data/labels/labels_labeled.csv

Keyboard Shortcuts:
    j - Label as SUPPORT (green)
    k - Label as OPPOSE (red)
    l - Label as NEUTRAL (yellow)
    Enter - Accept AI suggestion (keep current label)
    b - Go back to previous comment
    s - Save progress
    q - Quit and save
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Dict, List

import pandas as pd


# ANSI color codes for terminal
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    
    # Background colors
    BG_GREEN = '\033[102m'
    BG_RED = '\033[101m'
    BG_YELLOW = '\033[103m'
    BG_BLUE = '\033[104m'
    
    # Dark text for readability on colored backgrounds
    BLACK = '\033[30m'


def clear_screen():
    """Clear terminal screen (cross-platform)."""
    import os
    os.system('cls' if os.name == 'nt' else 'clear')


def get_label_color(label: str) -> str:
    """Get color code for label."""
    label_lower = label.lower()
    if label_lower == 'support':
        return Colors.OKGREEN
    elif label_lower == 'oppose':
        return Colors.FAIL
    elif label_lower == 'neutral':
        return Colors.WARNING
    else:
        return Colors.ENDC


def get_label_emoji(label: str) -> str:
    """Get emoji for label."""
    label_lower = label.lower()
    if label_lower == 'support':
        return '🟢'
    elif label_lower == 'oppose':
        return '🔴'
    elif label_lower == 'neutral':
        return '🟡'
    else:
        return '⚪'


def format_confidence(confidence: Optional[float]) -> str:
    """Format confidence as percentage."""
    if confidence is None or pd.isna(confidence):
        return "N/A"
    try:
        return f"{float(confidence) * 100:.1f}%"
    except:
        return "N/A"


def display_comment(
    idx: int,
    total: int,
    comment: str,
    ai_label: str,
    current_label: str,
    confidence: Optional[float] = None,
    reviewed_count: int = 0,
    changed_count: int = 0
) -> None:
    """
    Display comment with AI suggestion and current label.
    
    Args:
        idx: Current comment index (0-based)
        total: Total number of comments
        comment: Comment text
        ai_label: AI's suggested label
        current_label: Current label (may be changed by user)
        confidence: AI confidence score (0-1)
        reviewed_count: Number of comments reviewed
        changed_count: Number of labels changed
    """
    clear_screen()
    
    # Calculate progress
    progress_pct = ((idx + 1) / total) * 100
    progress_bar_width = 50
    progress_filled = int(progress_bar_width * (idx + 1) / total)
    progress_bar = '█' * progress_filled + '░' * (progress_bar_width - progress_filled)
    
    # Header
    print(f"{Colors.BOLD}{Colors.OKCYAN}{'═' * 70}{Colors.ENDC}")
    print(f"{Colors.BOLD}Comment {idx + 1}/{total} ({progress_pct:.1f}% complete){Colors.ENDC}")
    print(f"Progress: [{progress_bar}]")
    print(f"Reviewed: {reviewed_count} | Changed: {changed_count}")
    print(f"{Colors.BOLD}{Colors.OKCYAN}{'═' * 70}{Colors.ENDC}\n")
    
    # Comment text (wrapped for readability)
    print(f"{Colors.BOLD}Comment:{Colors.ENDC}")
    
    # Word wrap comment text
    words = comment.split()
    line = ""
    for word in words:
        if len(line) + len(word) + 1 <= 68:  # 68 chars per line
            line += word + " "
        else:
            print(f"  {line.strip()}")
            line = word + " "
    if line:
        print(f"  {line.strip()}")
    
    print()
    
    # AI suggestion
    ai_color = get_label_color(ai_label)
    ai_emoji = get_label_emoji(ai_label)
    confidence_str = format_confidence(confidence)
    print(f"{Colors.BOLD}🤖 AI Suggestion:{Colors.ENDC} {ai_emoji} {ai_color}{ai_label.upper()}{Colors.ENDC} (Confidence: {confidence_str})")
    
    # Current label (highlight if different from AI)
    current_color = get_label_color(current_label)
    current_emoji = get_label_emoji(current_label)
    
    if current_label.lower() != ai_label.lower():
        # User changed it - highlight
        print(f"{Colors.BOLD}👤 Your Label:{Colors.ENDC} {current_emoji} {Colors.BOLD}{current_color}{current_label.upper()}{Colors.ENDC} {Colors.WARNING}(MODIFIED){Colors.ENDC}")
    else:
        print(f"{Colors.BOLD}Current Label:{Colors.ENDC} {current_emoji} {current_color}{current_label.upper()}{Colors.ENDC}")
    
    # Separator
    print(f"\n{Colors.BOLD}{Colors.OKCYAN}{'─' * 70}{Colors.ENDC}")
    
    # Controls
    print(f"{Colors.BOLD}Controls:{Colors.ENDC}")
    print(f"  {Colors.OKGREEN}[j]{Colors.ENDC} Support  {Colors.FAIL}[k]{Colors.ENDC} Oppose  {Colors.WARNING}[l]{Colors.ENDC} Neutral  {Colors.OKBLUE}[Enter]{Colors.ENDC} Keep AI")
    print(f"  {Colors.OKCYAN}[b]{Colors.ENDC} Back  {Colors.OKCYAN}[s]{Colors.ENDC} Save  {Colors.FAIL}[q]{Colors.ENDC} Quit & Save")
    
    print(f"{Colors.BOLD}{Colors.OKCYAN}{'═' * 70}{Colors.ENDC}")


def get_user_input() -> str:
    """Get single character input from user."""
    try:
        # For Windows
        if sys.platform == 'win32':
            import msvcrt
            print(f"\n{Colors.BOLD}Your choice:{Colors.ENDC} ", end='', flush=True)
            
            # Read single character
            char = msvcrt.getch()
            
            # Handle Enter key (returns b'\r')
            if char == b'\r' or char == b'\n':
                print()
                return 'enter'
            
            # Decode to string
            try:
                key = char.decode('utf-8').lower()
                print(key)  # Echo the key
                return key
            except:
                print()
                return ''
        else:
            # For Unix/Linux/Mac
            import termios
            import tty
            
            print(f"\n{Colors.BOLD}Your choice:{Colors.ENDC} ", end='', flush=True)
            
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                tty.setraw(sys.stdin.fileno())
                char = sys.stdin.read(1)
                
                # Handle Enter key
                if char == '\r' or char == '\n':
                    print()
                    return 'enter'
                
                print(char)  # Echo the key
                return char.lower()
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    except Exception as e:
        # Fallback to regular input
        return input(f"\n{Colors.BOLD}Your choice:{Colors.ENDC} ").strip().lower()


def save_progress(df: pd.DataFrame, output_path: Path) -> None:
    """Save progress to CSV."""
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"\n{Colors.OKGREEN}✅ Progress saved to {output_path}{Colors.ENDC}")
    except Exception as e:
        print(f"\n{Colors.FAIL}❌ Error saving: {e}{Colors.ENDC}")


def show_summary(
    df: pd.DataFrame,
    reviewed_count: int,
    changed_count: int,
    start_time: float
) -> None:
    """Show summary statistics at the end."""
    import time
    
    clear_screen()
    
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    
    # Calculate label distribution
    label_counts = df['label'].value_counts()
    
    print(f"{Colors.BOLD}{Colors.OKGREEN}{'═' * 70}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKGREEN}🎉 Review Complete!{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKGREEN}{'═' * 70}{Colors.ENDC}\n")
    
    print(f"{Colors.BOLD}Statistics:{Colors.ENDC}")
    print(f"  Total comments: {len(df)}")
    print(f"  Reviewed: {reviewed_count}")
    print(f"  Labels changed: {changed_count} ({changed_count/max(reviewed_count, 1)*100:.1f}%)")
    print(f"  Time spent: {minutes}m {seconds}s")
    if reviewed_count > 0:
        avg_time = elapsed_time / reviewed_count
        print(f"  Average time per comment: {avg_time:.1f}s")
    
    print(f"\n{Colors.BOLD}Label Distribution:{Colors.ENDC}")
    for label, count in label_counts.items():
        emoji = get_label_emoji(label)
        color = get_label_color(label)
        percentage = (count / len(df)) * 100
        print(f"  {emoji} {color}{label.capitalize()}{Colors.ENDC}: {count} ({percentage:.1f}%)")
    
    print(f"\n{Colors.BOLD}{Colors.OKGREEN}{'═' * 70}{Colors.ENDC}")


def main() -> None:
    """Main entry point for interactive review."""
    import time
    
    parser = argparse.ArgumentParser(
        description="Interactive keyboard-driven label review tool"
    )
    parser.add_argument(
        '--in_csv',
        type=str,
        required=True,
        help='Input CSV with AI-suggested labels (must have: body_clean, label_ai)'
    )
    parser.add_argument(
        '--out_csv',
        type=str,
        required=True,
        help='Output CSV with reviewed labels'
    )
    parser.add_argument(
        '--label_column',
        type=str,
        default='label_ai',
        help='Column name containing AI labels (default: label_ai)'
    )
    parser.add_argument(
        '--confidence_column',
        type=str,
        default='confidence',
        help='Column name containing confidence scores (optional)'
    )
    parser.add_argument(
        '--autosave_every',
        type=int,
        default=10,
        help='Auto-save progress every N comments (default: 10)'
    )
    
    args = parser.parse_args()
    
    # Validate input
    input_path = Path(args.in_csv)
    if not input_path.exists():
        print(f"{Colors.FAIL}❌ Error: Input file not found: {args.in_csv}{Colors.ENDC}")
        return
    
    # Load data
    print(f"{Colors.BOLD}📂 Loading data from {args.in_csv}...{Colors.ENDC}")
    df = pd.read_csv(args.in_csv)
    
    # Validate required columns
    if 'body_clean' not in df.columns:
        print(f"{Colors.FAIL}❌ Error: Input CSV must have 'body_clean' column{Colors.ENDC}")
        return
    
    if args.label_column not in df.columns:
        print(f"{Colors.FAIL}❌ Error: Input CSV must have '{args.label_column}' column{Colors.ENDC}")
        return
    
    # Create 'label' column if it doesn't exist (copy from AI labels)
    if 'label' not in df.columns:
        df['label'] = df[args.label_column]
    
    # Check for confidence column
    has_confidence = args.confidence_column in df.columns
    
    print(f"{Colors.OKGREEN}✅ Loaded {len(df)} comments{Colors.ENDC}")
    
    # Show initial instructions
    clear_screen()
    print(f"{Colors.BOLD}{Colors.OKBLUE}{'═' * 70}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKBLUE}🚀 Interactive Label Review Tool{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.OKBLUE}{'═' * 70}{Colors.ENDC}\n")
    
    print(f"{Colors.BOLD}Instructions:{Colors.ENDC}")
    print("  • Review AI-suggested labels one by one")
    print("  • Press Enter to accept AI suggestion (fastest!)")
    print("  • Press j/k/l to change the label")
    print(f"  • Progress auto-saves every {args.autosave_every} comments")
    print("  • Press 'b' to go back if you make a mistake")
    print("  • Press 'q' anytime to quit and save\n")
    
    print(f"{Colors.BOLD}Tips:{Colors.ENDC}")
    print("  • Focus on one comment at a time")
    print("  • If AI seems confident (>85%) and correct, press Enter")
    print("  • Take breaks every 100 comments to stay focused")
    print("  • Your judgment is final - trust your instinct\n")
    
    input(f"{Colors.BOLD}Press Enter to start...{Colors.ENDC}")
    
    # Start review
    start_time = time.time()
    current_idx = 0
    reviewed_count = 0
    changed_count = 0
    output_path = Path(args.out_csv)
    
    while current_idx < len(df):
        row = df.iloc[current_idx]
        
        # Get values
        comment = str(row['body_clean'])
        ai_label = str(row[args.label_column]).lower()
        current_label = str(row['label']).lower()
        confidence = row[args.confidence_column] if has_confidence else None
        
        # Display comment
        display_comment(
            current_idx,
            len(df),
            comment,
            ai_label,
            current_label,
            confidence,
            reviewed_count,
            changed_count
        )
        
        # Get user input
        choice = get_user_input()
        
        # Process choice
        if choice == 'j':
            # Support
            old_label = df.at[current_idx, 'label']
            df.at[current_idx, 'label'] = 'support'
            if old_label != 'support':
                changed_count += 1
            reviewed_count += 1
            current_idx += 1
            
        elif choice == 'k':
            # Oppose
            old_label = df.at[current_idx, 'label']
            df.at[current_idx, 'label'] = 'oppose'
            if old_label != 'oppose':
                changed_count += 1
            reviewed_count += 1
            current_idx += 1
            
        elif choice == 'l':
            # Neutral
            old_label = df.at[current_idx, 'label']
            df.at[current_idx, 'label'] = 'neutral'
            if old_label != 'neutral':
                changed_count += 1
            reviewed_count += 1
            current_idx += 1
            
        elif choice == 'enter' or choice == '':
            # Accept AI suggestion (keep current label)
            reviewed_count += 1
            current_idx += 1
            
        elif choice == 'b':
            # Go back
            if current_idx > 0:
                current_idx -= 1
                if reviewed_count > 0:
                    reviewed_count -= 1
            else:
                print(f"\n{Colors.WARNING}⚠️  Already at first comment{Colors.ENDC}")
                time.sleep(1)
            
        elif choice == 's':
            # Save progress
            save_progress(df, output_path)
            time.sleep(1)
            
        elif choice == 'q':
            # Quit
            print(f"\n{Colors.WARNING}⚠️  Quit requested{Colors.ENDC}")
            save_choice = input(f"Save progress before quitting? (y/n): ").strip().lower()
            if save_choice in ['y', 'yes', '']:
                save_progress(df, output_path)
            print(f"\n{Colors.OKBLUE}👋 Goodbye!{Colors.ENDC}")
            return
            
        else:
            # Invalid input
            print(f"\n{Colors.WARNING}⚠️  Invalid choice: '{choice}'{Colors.ENDC}")
            print("Valid options: j (support), k (oppose), l (neutral), Enter (keep), b (back), s (save), q (quit)")
            time.sleep(2)
        
        # Auto-save
        if reviewed_count > 0 and reviewed_count % args.autosave_every == 0:
            save_progress(df, output_path)
            time.sleep(1)
    
    # Final save
    save_progress(df, output_path)
    
    # Show summary
    show_summary(df, reviewed_count, changed_count, start_time)
    
    print(f"\n{Colors.BOLD}Output saved to: {Colors.OKGREEN}{output_path}{Colors.ENDC}")
    print(f"{Colors.BOLD}Ready for training!{Colors.ENDC} 🚀\n")


if __name__ == "__main__":
    main()
