"""
Streamlit Dashboard for Reddit Stance Classification

Interactive web application for exploring stance predictions on Reddit comments.
"""

import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Optional, Dict, Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import praw
import streamlit as st
import yaml
from dotenv import load_dotenv

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / 'src'))


# Load environment and config
load_dotenv()

@st.cache_resource
def load_config() -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open('config.yaml', 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        st.warning("Config file not found, using defaults")
        return {}


@st.cache_data
def load_predictions(preds_path: str) -> Optional[pd.DataFrame]:
    """
    Load predictions from parquet file.
    
    Args:
        preds_path: Path to predictions parquet
    
    Returns:
        DataFrame with predictions or None if not found
    """
    try:
        df = pd.read_parquet(preds_path)
        
        # Filter out bot comments if body_clean exists
        if 'body_clean' in df.columns:
            initial_count = len(df)
            df = df[~df['body_clean'].apply(is_bot_comment)].copy()
            if len(df) < initial_count:
                print(f"Filtered out {initial_count - len(df)} bot comments")
        
        return df
    except FileNotFoundError:
        return None


@st.cache_data
def load_sample_data(sample_path: str) -> Optional[pd.DataFrame]:
    """
    Load sample data from CSV.
    
    Args:
        sample_path: Path to sample CSV
    
    Returns:
        DataFrame with sample data or None if not found
    """
    try:
        df = pd.read_csv(sample_path)
        # Add mock predictions if not present
        if 'pred_label' not in df.columns:
            df['pred_label'] = 'neutral'
        if 'pred_proba' not in df.columns:
            df['pred_proba'] = 0.5
        return df
    except FileNotFoundError:
        return None


def is_bot_comment(text: str, author_hash: str = None) -> bool:
    """
    Check if a comment is from a bot (AutoModerator, etc.).
    
    Args:
        text: Comment text
        author_hash: Hashed author name
    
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


def clean_text_simple(text: str) -> str:
    """
    Simple text cleaning for display.
    
    Args:
        text: Raw text
    
    Returns:
        Cleaned text
    """
    if not isinstance(text, str):
        return ""
    
    # Remove URLs
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def hash_author(author: str) -> str:
    """Hash author name for anonymization."""
    return hashlib.sha256(author.encode('utf-8')).hexdigest()


def crawl_single_url(url: str) -> Optional[pd.DataFrame]:
    """
    Crawl a single Reddit URL and return comments.
    
    Args:
        url: Reddit post URL
    
    Returns:
        DataFrame with comments or None if failed
    """
    try:
        # Get credentials
        client_id = os.getenv('REDDIT_CLIENT_ID')
        client_secret = os.getenv('REDDIT_CLIENT_SECRET')
        user_agent = os.getenv('REDDIT_USER_AGENT')
        
        if not all([client_id, client_secret, user_agent]):
            st.error("Reddit API credentials not found in .env file")
            return None
        
        # Initialize Reddit client
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent
        )
        
        # Get submission
        submission = reddit.submission(url=url)
        submission.comments.replace_more(limit=0)
        
        # Extract comments
        comments_data = []
        for comment in submission.comments.list():
            author_name = str(comment.author) if comment.author else '[deleted]'
            
            comment_data = {
                'comment_id': comment.id,
                'post_id': submission.id,
                'body': comment.body,
                'body_clean': clean_text_simple(comment.body),
                'created_utc': int(comment.created_utc),
                'score': comment.score,
                'author_hash': hash_author(author_name)
            }
            comments_data.append(comment_data)
        
        if not comments_data:
            st.warning("No comments found in this post")
            return None
        
        df = pd.DataFrame(comments_data)
        
        # Filter out deleted/removed
        df = df[~df['body'].isin(['[deleted]', '[removed]'])].copy()
        
        # Filter out bot comments
        initial_count = len(df)
        df = df[~df['body'].apply(is_bot_comment)].copy()
        bot_count = initial_count - len(df)
        
        if bot_count > 0:
            st.info(f"Filtered out {bot_count} bot comment(s)")
        
        return df
        
    except Exception as e:
        st.error(f"Error crawling URL: {str(e)}")
        return None


def predict_on_data(df: pd.DataFrame, model_path: str) -> pd.DataFrame:
    """
    Apply baseline model predictions to DataFrame.
    
    Args:
        df: DataFrame with body_clean column
        model_path: Path to trained model (.pkl)
    
    Returns:
        DataFrame with predictions added
    """
    try:
        import joblib
        
        model = joblib.load(model_path)
        
        # Predict
        probabilities = model.predict_proba(df['body_clean'])
        pred_labels = model.predict(df['body_clean'])
        pred_proba = probabilities.max(axis=1)
        
        df['pred_label'] = pred_labels
        df['pred_proba'] = pred_proba
        
        return df
        
    except Exception as e:
        st.error(f"Error making predictions: {str(e)}")
        return df


@st.cache_resource
def load_transformer_model(model_dir: str):
    """
    Load transformer model (cached).
    
    Args:
        model_dir: Path to transformer model directory
    
    Returns:
        (model, tokenizer, device) tuple
    """
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        
        # Verify label mapping is correct
        if hasattr(model.config, 'id2label'):
            id2label = model.config.id2label
            # Check if labels are correct (not LABEL_0, etc.)
            if '0' in id2label and id2label['0'] == 'LABEL_0':
                # Fix the label mapping
                model.config.id2label = {0: 'neutral', 1: 'oppose', 2: 'support'}
                model.config.label2id = {'neutral': 0, 'oppose': 1, 'support': 2}
        
        model.to(device)
        model.eval()
        
        return model, tokenizer, device
        
    except Exception as e:
        st.error(f"Error loading transformer model: {str(e)}")
        return None, None, None


def predict_with_transformer(df: pd.DataFrame, model_dir: str, max_length: int = 196, batch_size: int = 32) -> pd.DataFrame:
    """
    Apply transformer model predictions to DataFrame.
    
    Args:
        df: DataFrame with body_clean column
        model_dir: Path to transformer model directory
        max_length: Max sequence length
        batch_size: Batch size for inference
    
    Returns:
        DataFrame with predictions added
    """
    try:
        import torch
        import numpy as np
        
        # Load model
        model, tokenizer, device = load_transformer_model(model_dir)
        
        if model is None:
            st.error("Failed to load transformer model")
            return df
        
        # Get label mapping
        id2label = model.config.id2label
        
        all_preds = []
        all_probas = []
        
        # Process in batches
        texts = df['body_clean'].tolist()
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            encodings = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors='pt'
            )
            
            # Move to device
            encodings = {k: v.to(device) for k, v in encodings.items()}
            
            # Predict
            with torch.no_grad():
                outputs = model(**encodings)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                
                batch_preds = torch.argmax(probs, dim=1).cpu().numpy()
                batch_probas = torch.max(probs, dim=1).values.cpu().numpy()
                
                all_preds.extend(batch_preds)
                all_probas.extend(batch_probas)
        
        # Map predictions to labels
        pred_labels = [id2label[int(p)] for p in all_preds]
        
        df['pred_label'] = pred_labels
        df['pred_proba'] = all_probas
        
        return df
        
    except Exception as e:
        st.error(f"Error making transformer predictions: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return df


def plot_model_comparison(df: pd.DataFrame) -> None:
    """
    Display side-by-side comparison of baseline vs transformer predictions.
    
    Args:
        df: DataFrame with predictions from both models
    """
    st.header("⚡ Model Comparison Analysis")
    
    # Agreement metrics
    agreement = (df['pred_label_baseline'] == df['pred_label_transformer']).sum()
    agreement_pct = agreement / len(df) * 100
    
    st.markdown(f"""
    <div style="background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); 
                padding: 1.5rem; border-radius: 10px; color: white; margin-bottom: 1rem;">
        <h3 style="margin: 0;">Model Agreement: {agreement_pct:.1f}%</h3>
        <p style="margin: 0.5rem 0 0 0;">
            {agreement} out of {len(df)} comments have matching predictions
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Side-by-side distribution comparison
    comp_col1, comp_col2 = st.columns(2)
    
    with comp_col1:
        st.subheader("🔵 Baseline Model")
        baseline_counts = df['pred_label_baseline'].value_counts()
        
        chart_data_bl = pd.DataFrame({
            'Stance': [s.title() for s in baseline_counts.index],
            'Count': baseline_counts.values
        })
        st.bar_chart(chart_data_bl.set_index('Stance'))
        
        # Stats
        for label, count in baseline_counts.items():
            pct = count / len(df) * 100
            st.write(f"**{label.title()}**: {count} ({pct:.1f}%)")
    
    with comp_col2:
        st.subheader("🟣 Transformer Model")
        transformer_counts = df['pred_label_transformer'].value_counts()
        
        chart_data_tr = pd.DataFrame({
            'Stance': [s.title() for s in transformer_counts.index],
            'Count': transformer_counts.values
        })
        st.bar_chart(chart_data_tr.set_index('Stance'))
        
        # Stats
        for label, count in transformer_counts.items():
            pct = count / len(df) * 100
            st.write(f"**{label.title()}**: {count} ({pct:.1f}%)")
    
    # Disagreement analysis
    st.markdown("---")
    st.subheader("🔍 Disagreement Analysis")
    
    disagreements = df[df['pred_label_baseline'] != df['pred_label_transformer']].copy()
    
    if len(disagreements) > 0:
        st.write(f"Found **{len(disagreements)}** comments where models disagree ({len(disagreements)/len(df)*100:.1f}%)")
        
        # Show disagreement breakdown
        disagree_breakdown = disagreements.groupby(['pred_label_baseline', 'pred_label_transformer']).size().reset_index(name='count')
        disagree_breakdown = disagree_breakdown.sort_values('count', ascending=False)
        
        st.write("**Most Common Disagreements:**")
        for _, row in disagree_breakdown.head(5).iterrows():
            st.write(f"• Baseline: **{row['pred_label_baseline'].title()}** → Transformer: **{row['pred_label_transformer'].title()}** ({row['count']} cases)")
        
        # Show sample disagreements
        if st.checkbox("Show sample disagreements", value=False):
            st.dataframe(
                disagreements[['body_clean', 'pred_label_baseline', 'pred_proba_baseline', 
                              'pred_label_transformer', 'pred_proba_transformer']].head(10),
                use_container_width=True
            )
    else:
        st.success("🎉 Perfect agreement! Both models predict the same labels for all comments.")
    
    # Confidence comparison
    st.markdown("---")
    st.subheader("📊 Confidence Comparison")
    
    conf_comp_col1, conf_comp_col2, conf_comp_col3 = st.columns(3)
    
    with conf_comp_col1:
        bl_conf = df['pred_proba_baseline'].mean()
        st.metric("Baseline Avg Confidence", f"{bl_conf:.2%}")
    
    with conf_comp_col2:
        tr_conf = df['pred_proba_transformer'].mean()
        st.metric("Transformer Avg Confidence", f"{tr_conf:.2%}")
    
    with conf_comp_col3:
        conf_diff = tr_conf - bl_conf
        st.metric("Difference", f"{conf_diff:+.2%}", 
                 delta=f"{'Transformer higher' if conf_diff > 0 else 'Baseline higher'}")


def plot_stance_distribution(df: pd.DataFrame) -> None:
    """
    Display stance distribution with modern visualizations including pie charts.
    
    Args:
        df: DataFrame with pred_label column
    """
    if 'pred_label' not in df.columns:
        st.warning("No prediction labels found")
        return
    
    # Count labels
    label_counts = df['pred_label'].value_counts()
    total = len(df)
    
    st.markdown('<div class="section-header">📊 Stance Distribution Analysis</div>', unsafe_allow_html=True)
    
    # Create three columns for visualizations
    viz_col1, viz_col2, viz_col3 = st.columns([1.5, 1.5, 1])
    
    with viz_col1:
        st.subheader("📊 Bar Chart")
        
        # Color mapping
        color_map = {
            'support': '#38ef7d',
            'oppose': '#f45c43',
            'neutral': '#f2c94c'
        }
        
        # Create interactive bar chart with Plotly
        fig_bar = go.Figure(data=[
            go.Bar(
                x=[s.title() for s in label_counts.index],
                y=label_counts.values,
                marker_color=[color_map.get(label.lower(), '#667eea') for label in label_counts.index],
                text=label_counts.values,
                textposition='auto',
                hovertemplate='<b>%{x}</b><br>Count: %{y}<br>Percentage: %{customdata:.1f}%<extra></extra>',
                customdata=[(count/total)*100 for count in label_counts.values]
            )
        ])
        fig_bar.update_layout(
            title="",
            xaxis_title="Stance",
            yaxis_title="Count",
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with viz_col2:
        st.subheader("🥧 Pie Chart")
        
        # Create interactive pie chart with Plotly
        colors_pie = [color_map.get(label.lower(), '#667eea') for label in label_counts.index]
        
        fig_pie = go.Figure(data=[
            go.Pie(
                labels=[s.title() for s in label_counts.index],
                values=label_counts.values,
                hole=0.4,  # Donut chart
                marker=dict(colors=colors_pie),
                textinfo='label+percent',
                textfont=dict(size=12),
                hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
            )
        ])
        fig_pie.update_layout(
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            showlegend=False,
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with viz_col3:
        st.subheader("📈 Stats")
        
        # Color mapping for different stances
        emoji_colors = {
            'support': ('🟢', '#38ef7d'),
            'oppose': ('🔴', '#f45c43'),
            'neutral': ('🟡', '#f2c94c')
        }
        
        # Display statistics with styled cards
        for label, count in label_counts.items():
            percentage = (count / total) * 100
            emoji, color = emoji_colors.get(label.lower(), ('⚪', '#667eea'))
            
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {color}22 0%, {color}44 100%); 
                        padding: 0.8rem; border-radius: 10px; margin-bottom: 0.8rem;
                        border-left: 4px solid {color};">
                <div style="font-size: 1.4rem; margin-bottom: 0.2rem;">{emoji}</div>
                <div style="font-size: 1.1rem; font-weight: bold; color: #333;">{label.title()}</div>
                <div style="font-size: 1.3rem; font-weight: bold; color: {color};">{count}</div>
                <div style="font-size: 0.9rem; color: #666;">{percentage:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Add confidence distribution if available
    if 'pred_proba' in df.columns:
        st.markdown("---")
        st.markdown('<div class="section-header">🎯 Confidence Distribution</div>', unsafe_allow_html=True)
        
        conf_col1, conf_col2 = st.columns([2.5, 1])
        
        with conf_col1:
            # Create bins
            bins = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            labels_bins = ['<40%', '40-50%', '50-60%', '60-70%', '70-80%', '80-90%', '90-100%']
            
            df_temp = df.copy()
            df_temp['confidence_bin'] = pd.cut(df_temp['pred_proba'], bins=bins, labels=labels_bins, include_lowest=True)
            
            conf_counts = df_temp['confidence_bin'].value_counts().sort_index()
            
            # Create confidence histogram with Plotly
            fig_conf = go.Figure(data=[
                go.Bar(
                    x=conf_counts.index.astype(str),
                    y=conf_counts.values,
                    marker_color='#667eea',
                    text=conf_counts.values,
                    textposition='auto',
                    hovertemplate='<b>%{x}</b><br>Count: %{y}<extra></extra>'
                )
            ])
            fig_conf.update_layout(
                title="Confidence Ranges",
                xaxis_title="Confidence Range",
                yaxis_title="Count",
                height=300,
                margin=dict(l=0, r=0, t=40, b=0),
                showlegend=False,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_conf, use_container_width=True)
        
        with conf_col2:
            # Confidence metrics
            mean_conf = df['pred_proba'].mean()
            median_conf = df['pred_proba'].median()
            high_conf = (df['pred_proba'] >= 0.7).sum()
            high_conf_pct = (high_conf / len(df)) * 100
            
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea22 0%, #764ba244 100%); 
                        padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                <div style="font-size: 0.9rem; color: #666;">Mean Confidence</div>
                <div style="font-size: 1.8rem; font-weight: bold; color: #667eea;">{mean_conf:.1%}</div>
            </div>
            
            <div style="background: linear-gradient(135deg, #667eea22 0%, #764ba244 100%); 
                        padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
                <div style="font-size: 0.9rem; color: #666;">Median Confidence</div>
                <div style="font-size: 1.8rem; font-weight: bold; color: #667eea;">{median_conf:.1%}</div>
            </div>
            
            <div style="background: linear-gradient(135deg, #38ef7d22 0%, #11998e44 100%); 
                        padding: 1rem; border-radius: 10px;">
                <div style="font-size: 0.9rem; color: #666;">High Confidence (≥70%)</div>
                <div style="font-size: 1.5rem; font-weight: bold; color: #11998e;">{high_conf}</div>
                <div style="font-size: 0.9rem; color: #666;">({high_conf_pct:.0f}%)</div>
            </div>
            """, unsafe_allow_html=True)


def filter_dataframe(
    df: pd.DataFrame,
    selected_labels: list,
    min_proba: float,
    score_range: tuple,
    is_comparison: bool = False,
    stance_filter_mode: str = "Either Model"
) -> pd.DataFrame:
    """
    Filter DataFrame based on user selections.
    
    Args:
        df: Input DataFrame
        selected_labels: List of labels to include
        min_proba: Minimum prediction probability
        score_range: Tuple of (min_score, max_score)
        is_comparison: Whether in comparison mode
        stance_filter_mode: How to filter stances in comparison mode
    
    Returns:
        Filtered DataFrame
    """
    filtered_df = df.copy()
    
    # Filter by label
    if selected_labels:
        if is_comparison:
            # Handle comparison mode filtering
            if stance_filter_mode == "Both Models":
                # Both models must match selected stances
                filtered_df = filtered_df[
                    filtered_df['pred_label_baseline'].isin(selected_labels) &
                    filtered_df['pred_label_transformer'].isin(selected_labels)
                ]
            elif stance_filter_mode == "Baseline Only":
                filtered_df = filtered_df[filtered_df['pred_label_baseline'].isin(selected_labels)]
            elif stance_filter_mode == "Transformer Only":
                filtered_df = filtered_df[filtered_df['pred_label_transformer'].isin(selected_labels)]
            else:  # Either Model
                filtered_df = filtered_df[
                    filtered_df['pred_label_baseline'].isin(selected_labels) |
                    filtered_df['pred_label_transformer'].isin(selected_labels)
                ]
        else:
            filtered_df = filtered_df[filtered_df['pred_label'].isin(selected_labels)]
    
    # Filter by probability
    if is_comparison:
        # Filter by minimum confidence from either model
        if 'pred_proba_baseline' in filtered_df.columns and 'pred_proba_transformer' in filtered_df.columns:
            filtered_df = filtered_df[
                (filtered_df['pred_proba_baseline'] >= min_proba) |
                (filtered_df['pred_proba_transformer'] >= min_proba)
            ]
    else:
        if 'pred_proba' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['pred_proba'] >= min_proba]
    
    # Filter by score
    if 'score' in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df['score'] >= score_range[0]) &
            (filtered_df['score'] <= score_range[1])
        ]
    
    return filtered_df


def main():
    """Main Streamlit application."""
    
    # Page config
    st.set_page_config(
        page_title="Reddit Stance Classifier",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Enhanced Custom CSS for modern UI
    st.markdown("""
        <style>
        /* Main header gradient */
        .main-header {
            text-align: center;
            padding: 2.5rem 0 1.5rem 0;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            color: white;
            border-radius: 15px;
            margin-bottom: 2rem;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        /* Button styling */
        .stButton>button {
            width: 100%;
            border-radius: 8px;
            height: 3rem;
            font-weight: bold;
            transition: all 0.3s ease;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        }
        
        /* Metric cards */
        .metric-card {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 1.5rem;
            border-radius: 12px;
            text-align: center;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.08);
        }
        
        /* Comment cards */
        .comment-card {
            background: white;
            border-left: 4px solid #667eea;
            border-radius: 10px;
            padding: 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
            transition: all 0.3s ease;
        }
        .comment-card:hover {
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
            transform: translateX(5px);
        }
        
        /* Stance badges */
        .stance-badge {
            display: inline-block;
            padding: 0.4rem 1rem;
            border-radius: 20px;
            font-weight: bold;
            font-size: 0.9rem;
            margin-right: 0.5rem;
        }
        .stance-support {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            color: white;
        }
        .stance-oppose {
            background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
            color: white;
        }
        .stance-neutral {
            background: linear-gradient(135deg, #f2994a 0%, #f2c94c 100%);
            color: white;
        }
        
        /* Confidence bar */
        .confidence-bar {
            background: #e0e0e0;
            border-radius: 10px;
            height: 8px;
            overflow: hidden;
            margin-top: 0.5rem;
        }
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 0.3s ease;
        }
        
        /* Section headers */
        .section-header {
            color: #667eea;
            font-size: 1.8rem;
            font-weight: bold;
            margin-top: 2rem;
            margin-bottom: 1rem;
            border-bottom: 3px solid #667eea;
            padding-bottom: 0.5rem;
        }
        
        /* Comparison mode badge */
        .comparison-badge {
            background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
            color: white;
            padding: 0.5rem 1rem;
            border-radius: 20px;
            display: inline-block;
            font-weight: bold;
            margin-bottom: 1rem;
        }
        
        /* Hide default streamlit elements for cleaner look */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
        <div class="main-header">
            <h1>💬 Reddit Stance Classification Dashboard</h1>
            <p>Analyze political discussions on Reddit with AI-powered stance detection</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Load config
    config = load_config()
    paths_config = config.get('paths', {})
    
    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'data_source' not in st.session_state:
        st.session_state.data_source = None
    if 'comparison_mode' not in st.session_state:
        st.session_state.comparison_mode = False
    if 'reload_requested' not in st.session_state:
        st.session_state.reload_requested = False
    
    # Model Selection Section (Top of page)
    st.header("🤖 Model Selection")
    
    model_col1, model_col2, model_col3 = st.columns([2, 2, 1])
    
    with model_col1:
        model_choice = st.selectbox(
            "Select Model",
            ["Baseline (TF-IDF + LogReg)", "Transformer (DistilRoBERTa)", "Compare Both"],
            help="Choose which model's predictions to view"
        )
    
    # Reset comparison mode if not "Compare Both"
    if model_choice == "Compare Both":
        st.session_state.comparison_mode = True
    else:
        st.session_state.comparison_mode = False
    
    with model_col2:
        if model_choice == "Baseline (TF-IDF + LogReg)":
            preds_file = paths_config.get('preds_parquet', 'data/labels/preds.parquet')
            st.info("📊 Using baseline TF-IDF + Logistic Regression predictions")
        elif model_choice == "Transformer (DistilRoBERTa)":
            preds_file = 'data/labels/preds_transformer.parquet'
            st.info("🚀 Using fine-tuned DistilRoBERTa transformer predictions")
        else:
            st.info("⚡ Comparison mode: View predictions from both models side-by-side")
    
    with model_col3:
        if model_choice != "Compare Both":
            if Path(preds_file).exists():
                st.success("✅ Available")
            else:
                st.error("❌ Not found")
        else:
            # Show "Reload" button for switching models
            if st.session_state.data is not None:
                if st.button("🔄 Reload", help="Reload data with selected model"):
                    st.session_state.data = None
                    st.session_state.data_source = None
                    st.rerun()
    
    st.markdown("---")
    
    # Data Loading Section (Main Page)
    st.header("📥 Load Data")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        url_input = st.text_input(
            "Enter Reddit Post URL",
            placeholder="https://reddit.com/r/politics/comments/...",
            help="Paste a Reddit post URL to fetch and analyze its comments"
        )
    
    with col2:
        st.write("")  # Spacing
        st.write("")  # Spacing
    
    # Buttons in a row
    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])
    
    with btn_col1:
        crawl_clicked = st.button("🔍 Crawl This URL", type="primary", use_container_width=True)
    
    with btn_col2:
        sample_clicked = st.button("📦 Use Sample Data", use_container_width=True)
    
    # Initialize reload_clicked outside the column scope
    reload_clicked = False
    
    with btn_col3:
        # Add reload button if data is already loaded
        if st.session_state.data is not None:
            reload_clicked = st.button("🔄 Reload with Selected Model", use_container_width=True, 
                                      help="Reload data with currently selected model")
    
    # Handle button clicks
    if crawl_clicked:
        if url_input:
            with st.spinner("🕷️ Crawling Reddit..."):
                df = crawl_single_url(url_input)
                if df is not None:
                    # Add predictions based on selected model
                    if model_choice == "Baseline (TF-IDF + LogReg)":
                        # Use baseline model
                        model_path = paths_config.get('model_out', 'models/baseline_tfidf_lr.pkl')
                        if Path(model_path).exists():
                            with st.spinner("🤖 Making baseline predictions..."):
                                df = predict_on_data(df, model_path)
                        else:
                            st.error(f"❌ Baseline model not found at: {model_path}")
                    
                    elif model_choice == "Transformer (DistilRoBERTa)":
                        # Use transformer model
                        transformer_dir = 'models/transformer_distilroberta/best'
                        if Path(transformer_dir).exists():
                            with st.spinner("🤖 Making transformer predictions (using GPU)..."):
                                df = predict_with_transformer(df, transformer_dir)
                        else:
                            st.error(f"❌ Transformer model not found at: {transformer_dir}")
                    
                    elif model_choice == "Compare Both":
                        # Predict with both models
                        baseline_path = paths_config.get('model_out', 'models/baseline_tfidf_lr.pkl')
                        transformer_dir = 'models/transformer_distilroberta/best'
                        
                        if Path(baseline_path).exists() and Path(transformer_dir).exists():
                            # Baseline predictions
                            with st.spinner("🤖 Making baseline predictions..."):
                                df_baseline = df.copy()
                                df_baseline = predict_on_data(df_baseline, baseline_path)
                            
                            # Transformer predictions
                            with st.spinner("🤖 Making transformer predictions (using GPU)..."):
                                df_transformer = df.copy()
                                df_transformer = predict_with_transformer(df_transformer, transformer_dir)
                            
                            # Merge both predictions
                            df = df_baseline.merge(
                                df_transformer[['comment_id', 'pred_label', 'pred_proba']],
                                on='comment_id',
                                suffixes=('_baseline', '_transformer'),
                                how='inner'
                            )
                            st.session_state.data_source = "comparison"
                        else:
                            st.error("❌ One or both models not found")
                            df = None
                    
                    if df is not None:
                        st.session_state.data = df
                        if st.session_state.data_source != "comparison":
                            st.session_state.data_source = "crawled"
                        st.success(f"✅ Loaded {len(df)} comments from URL with {model_choice} predictions")
                        st.rerun()
        else:
            st.warning("⚠️ Please enter a Reddit URL first")
    
    # Handle reload button
    if reload_clicked:
        st.session_state.reload_requested = True
        st.rerun()
    
    # Auto-trigger reload if requested
    if st.session_state.reload_requested:
        st.session_state.reload_requested = False
        
        # Check if we have crawled data
        if st.session_state.data_source == "crawled":
            # Re-predict crawled data with selected model
            df = st.session_state.data.copy()
            
            # Remove old prediction columns if they exist
            if 'pred_label' in df.columns:
                df = df.drop(columns=['pred_label', 'pred_proba'])
            
            if model_choice == "Baseline (TF-IDF + LogReg)":
                model_path = paths_config.get('model_out', 'models/baseline_tfidf_lr.pkl')
                if Path(model_path).exists():
                    with st.spinner("🤖 Re-predicting with baseline model..."):
                        df = predict_on_data(df, model_path)
                    st.session_state.data = df
                    st.success(f"✅ Re-predicted {len(df)} comments with baseline model")
                    st.rerun()
                else:
                    st.error(f"❌ Baseline model not found")
            
            elif model_choice == "Transformer (DistilRoBERTa)":
                transformer_dir = 'models/transformer_distilroberta/best'
                if Path(transformer_dir).exists():
                    with st.spinner("🤖 Re-predicting with transformer model (using GPU)..."):
                        df = predict_with_transformer(df, transformer_dir)
                    st.session_state.data = df
                    st.success(f"✅ Re-predicted {len(df)} comments with transformer model")
                    st.rerun()
                else:
                    st.error(f"❌ Transformer model not found")
            
            elif model_choice == "Compare Both":
                st.warning("⚠️ Cannot switch to comparison mode on crawled data. Please crawl again with 'Compare Both' selected.")
        
        else:
            # For sample/prediction data, reload from files based on selection
            sample_clicked = True  # Simulate clicking sample data button
    
    if sample_clicked:
        # Load data based on model choice
        if st.session_state.comparison_mode:
            # Load both prediction files for comparison
            baseline_path = paths_config.get('preds_parquet', 'data/labels/preds.parquet')
            transformer_path = 'data/labels/preds_transformer.parquet'
            
            df_baseline = load_predictions(baseline_path)
            df_transformer = load_predictions(transformer_path)
            
            if df_baseline is not None and df_transformer is not None:
                # Merge both predictions
                df_merged = df_baseline.merge(
                    df_transformer[['comment_id', 'pred_label', 'pred_proba']],
                    on='comment_id',
                    suffixes=('_baseline', '_transformer'),
                    how='inner'
                )
                st.session_state.data = df_merged
                st.session_state.data_source = "comparison"
                st.success(f"✅ Loaded {len(df_merged)} comments with predictions from both models")
                st.rerun()
            elif df_baseline is None:
                st.error("❌ Baseline predictions not found at: " + baseline_path)
            elif df_transformer is None:
                st.error("❌ Transformer predictions not found at: " + transformer_path)
        else:
            # Load single model predictions
            df = load_predictions(preds_file)
            
            if df is None:
                # Fallback to sample data
                sample_path = paths_config.get('sample_comments', 'data/sample/sample_comments.csv')
                df = load_sample_data(sample_path)
            
            if df is not None:
                st.session_state.data = df
                st.session_state.data_source = "sample"
                st.success(f"✅ Loaded {len(df)} sample comments")
                st.rerun()
            else:
                st.error("❌ No sample data or predictions found")
    
    st.markdown("---")
    
    # Check if data is loaded
    if st.session_state.data is None:
        # Show welcome/instructions
        st.info("👆 **Get started by loading data above!**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🔍 Crawl Reddit Post
            - Paste any Reddit post URL
            - Fetches all comments in real-time
            - Automatically predicts stances
            - Great for analyzing specific discussions
            """)
        
        with col2:
            st.markdown("""
            ### 📦 Use Sample Data
            - Pre-processed predictions
            - Faster to explore
            - Good for testing filters
            - Shows the full pipeline results
            """)
        
        return
    
    df = st.session_state.data
    
    # Summary metrics at the top
    st.header("📊 Overview")
    
    # Check if in comparison mode
    is_comparison = st.session_state.comparison_mode and st.session_state.data_source == "comparison"
    
    if is_comparison:
        # Comparison metrics
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        with metric_col1:
            st.metric("Total Comments", len(df))
        
        with metric_col2:
            agreement = (df['pred_label_baseline'] == df['pred_label_transformer']).mean()
            st.metric("Model Agreement", f"{agreement:.1%}", 
                     help="Percentage of comments where both models agree")
        
        with metric_col3:
            baseline_conf = df['pred_proba_baseline'].mean()
            st.metric("Baseline Confidence", f"{baseline_conf:.1%}")
        
        with metric_col4:
            transformer_conf = df['pred_proba_transformer'].mean()
            conf_diff = transformer_conf - baseline_conf
            st.metric("Transformer Confidence", f"{transformer_conf:.1%}",
                     delta=f"{conf_diff:+.1%}")
    else:
        # Single model metrics
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        with metric_col1:
            st.metric("Total Comments", len(df))
        
        with metric_col2:
            if 'post_id' in df.columns:
                st.metric("Unique Posts", df['post_id'].nunique())
            else:
                st.metric("Unique Posts", "N/A")
        
        with metric_col3:
            if 'pred_label' in df.columns:
                most_common = df['pred_label'].mode()[0] if len(df) > 0 else "N/A"
                st.metric("Most Common Stance", most_common.title())
            else:
                st.metric("Most Common Stance", "N/A")
        
        with metric_col4:
            if 'pred_proba' in df.columns:
                avg_conf = df['pred_proba'].mean()
                st.metric("Avg Confidence", f"{avg_conf:.1%}")
            else:
                st.metric("Avg Confidence", "N/A")
    
    st.markdown("---")
    
    # Filters Section (Expander for cleaner look)
    with st.expander("🔧 **Filters & Options**", expanded=False):
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        
        with filter_col1:
            # Label filter - handle comparison mode
            if is_comparison:
                # Get unique labels from both models
                baseline_labels = df['pred_label_baseline'].unique().tolist() if 'pred_label_baseline' in df.columns else []
                transformer_labels = df['pred_label_transformer'].unique().tolist() if 'pred_label_transformer' in df.columns else []
                available_labels = sorted(list(set(baseline_labels + transformer_labels)))
                
                stance_filter_mode = st.radio(
                    "Filter by Stance",
                    ["Both Models", "Baseline Only", "Transformer Only", "Either Model"],
                    help="Choose how to filter stances in comparison mode"
                )
                
                selected_labels = st.multiselect(
                    "Select Stances",
                    options=available_labels,
                    default=available_labels
                )
            else:
                available_labels = df['pred_label'].unique().tolist() if 'pred_label' in df.columns else []
                selected_labels = st.multiselect(
                    "Select Stances",
                    options=available_labels,
                    default=available_labels
                )
        
        with filter_col2:
            # Probability filter
            min_proba = st.slider(
                "Minimum Confidence",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05
            )
        
        with filter_col3:
            # Score filter
            if 'score' in df.columns:
                min_score = int(df['score'].min())
                max_score = int(df['score'].max())
                
                # Only show slider if there's a range
                if min_score < max_score:
                    score_range = st.slider(
                        "Comment Score Range",
                        min_value=min_score,
                        max_value=max_score,
                        value=(min_score, max_score)
                    )
                else:
                    st.text(f"Score: {min_score} (all)")
                    score_range = (min_score, max_score)
            else:
                score_range = (0, 100)
    
    # Apply filters
    if is_comparison:
        filtered_df = filter_dataframe(df, selected_labels, min_proba, score_range, 
                                       is_comparison=True, stance_filter_mode=stance_filter_mode)
    else:
        filtered_df = filter_dataframe(df, selected_labels, min_proba, score_range)
    
    # Show filtered count
    if len(filtered_df) < len(df):
        st.info(f"🔍 Showing **{len(filtered_df)}** of **{len(df)}** comments after filtering")
    
    # Main content
    if len(filtered_df) == 0:
        st.warning("⚠️ No comments match the current filters. Try adjusting the filters above.")
        return
    
    # Visualizations - show comparison or single model
    if is_comparison:
        plot_model_comparison(filtered_df)
    else:
        plot_stance_distribution(filtered_df)
    
    st.markdown("---")
    
    # Comments View Section
    st.markdown('<div class="section-header">� Individual Comments</div>', unsafe_allow_html=True)
    
    # View controls
    control_col1, control_col2, control_col3 = st.columns([2, 1, 1])
    
    with control_col1:
        view_mode = st.radio(
            "Display Mode",
            options=["📇 Card View", "📊 Table View"],
            horizontal=True,
            help="Choose how to display comments"
        )
    
    with control_col2:
        comments_per_page = st.selectbox(
            "Comments per page",
            options=[5, 10, 20, 50],
            index=1
        )
    
    with control_col3:
        # Download button
        csv = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="reddit_stance_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    # Pagination
    total_pages = (len(filtered_df) - 1) // comments_per_page + 1
    
    if total_pages > 1:
        page = st.number_input(
            f"Page (1-{total_pages})",
            min_value=1,
            max_value=total_pages,
            value=1
        )
    else:
        page = 1
    
    # Show page
    start_idx = (page - 1) * comments_per_page
    end_idx = start_idx + comments_per_page
    page_df = filtered_df.iloc[start_idx:end_idx]
    
    # Display based on view mode
    if view_mode == "📇 Card View":
        # Card-based display
        for idx, row in page_df.iterrows():
            if is_comparison:
                # Comparison card
                agreement = '✅' if row['pred_label_baseline'] == row['pred_label_transformer'] else '❌'
                
                # Stance colors
                stance_colors = {
                    'support': '#38ef7d',
                    'oppose': '#f45c43',
                    'neutral': '#f2c94c'
                }
                
                bl_color = stance_colors.get(row['pred_label_baseline'].lower(), '#667eea')
                tr_color = stance_colors.get(row['pred_label_transformer'].lower(), '#764ba2')
                
                st.markdown(f"""
                <div class="comment-card">
                    <div style="display: flex; justify-content: space-between; align-items: start; margin-bottom: 1rem;">
                        <div>
                            <span class="stance-badge stance-{row['pred_label_baseline'].lower()}">{row['pred_label_baseline'].title()}</span>
                            <span style="color: #666; font-size: 0.9rem;">Baseline: {row['pred_proba_baseline']:.1%}</span>
                        </div>
                        <div style="text-align: right;">
                            <span class="stance-badge stance-{row['pred_label_transformer'].lower()}">{row['pred_label_transformer'].title()}</span>
                            <span style="color: #666; font-size: 0.9rem;">Transformer: {row['pred_proba_transformer']:.1%}</span>
                        </div>
                    </div>
                    <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin-bottom: 0.8rem;">
                        <p style="margin: 0; color: #333; line-height: 1.6;">{row['body_clean'][:300]}{'...' if len(row['body_clean']) > 300 else ''}</p>
                    </div>
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="color: #666; font-size: 0.9rem;">
                            {agreement} Agreement | Score: {row.get('score', 'N/A')}
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # Single model card
                label = row['pred_label']
                confidence = row['pred_proba']
                score = row.get('score', 'N/A')
                
                st.markdown(f"""
                <div class="comment-card">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                        <span class="stance-badge stance-{label.lower()}">{label.title()}</span>
                        <span style="color: #667eea; font-weight: bold; font-size: 1.1rem;">{confidence:.1%}</span>
                    </div>
                    <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin-bottom: 0.8rem;">
                        <p style="margin: 0; color: #333; line-height: 1.6;">{row['body_clean'][:300]}{'...' if len(row['body_clean']) > 300 else ''}</p>
                    </div>
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: {confidence*100}%;"></div>
                    </div>
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 0.5rem;">
                        <span style="color: #666; font-size: 0.9rem;">Score: {score}</span>
                        <span style="color: #666; font-size: 0.9rem;">Confidence: {confidence:.1%}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
    else:
        # Table view
        if is_comparison:
            display_columns = ['body_clean', 
                              'pred_label_baseline', 'pred_proba_baseline',
                              'pred_label_transformer', 'pred_proba_transformer',
                              'score']
            
            display_df = page_df[display_columns].copy()
            
            # Rename columns
            column_renames = {
                'body_clean': 'Comment',
                'pred_label_baseline': 'Baseline',
                'pred_proba_baseline': 'BL Conf.',
                'pred_label_transformer': 'Transformer',
                'pred_proba_transformer': 'TR Conf.',
                'score': 'Score'
            }
            display_df = display_df.rename(columns=column_renames)
            
            # Format confidence
            display_df['BL Conf.'] = display_df['BL Conf.'].apply(lambda x: f"{x:.1%}")
            display_df['TR Conf.'] = display_df['TR Conf.'].apply(lambda x: f"{x:.1%}")
            
            # Add agreement
            display_df['Match'] = page_df.apply(
                lambda row: '✅' if row['pred_label_baseline'] == row['pred_label_transformer'] else '❌',
                axis=1
            )
        else:
            display_columns = ['body_clean', 'pred_label', 'pred_proba', 'score']
            display_df = page_df[display_columns].copy()
            
            # Rename columns
            column_renames = {
                'body_clean': 'Comment',
                'pred_label': 'Stance',
                'pred_proba': 'Confidence',
                'score': 'Score'
            }
            display_df = display_df.rename(columns=column_renames)
            
            # Format confidence
            display_df['Confidence'] = display_df['Confidence'].apply(lambda x: f"{x:.1%}")
        
        # Show table with full width and dynamic height
        st.dataframe(
            display_df,
            use_container_width=True,
            height=min(600, len(display_df) * 50 + 50),  # Dynamic height based on rows
            hide_index=True
        )
    
    # Pagination info
    if total_pages > 1:
        st.caption(f"Showing {start_idx + 1}-{min(end_idx, len(filtered_df))} of {len(filtered_df)} comments | Page {page}/{total_pages}")
    
    # Footer - Dynamic based on model selection
    st.markdown("---")
    
    footer_col1, footer_col2 = st.columns([2, 1])
    
    with footer_col1:
        st.markdown("""
        ### 🤖 About This Dashboard
        This dashboard classifies Reddit comments into three stance categories:
        - **🟢 Support**: Agrees with or endorses a position
        - **🔴 Oppose**: Disagrees with or opposes a position
        - **🟡 Neutral**: Factual statements, questions, or unclear stance
        
        The models are trained on manually labeled political discussion comments from r/politics.
        """)
    
    with footer_col2:
        # Dynamic model info based on selection
        if is_comparison:
            st.markdown("""
            ### 📊 Model Info
            **Comparing Two Models:**
            
            **Baseline:**
            - Algorithm: Logistic Regression
            - Features: TF-IDF (1-2 grams)
            
            **Transformer:**
            - Model: DistilRoBERTa
            - Fine-tuned on stance data
            
            """)
        elif model_choice == "Transformer (DistilRoBERTa)":
            st.markdown("""
            ### 📊 Model Info
            - **Model**: DistilRoBERTa
            - **Type**: Transformer (Fine-tuned)
            - **Architecture**: 6-layer, 768-hidden
            - **Training**: Stance-specific data
            - **Confidence**: Softmax probabilities
            
            """)
        else:  # Baseline
            st.markdown("""
            ### 📊 Model Info
            - **Algorithm**: Logistic Regression
            - **Features**: TF-IDF (1-2 grams)
            - **Classes**: 3 (balanced)
            - **Confidence**: Probability scores
            
            """)
        
        # Add a reset button
        if st.button("🔄 Clear Data & Start Over", use_container_width=True):
            st.session_state.data = None
            st.session_state.data_source = None
            st.rerun()


if __name__ == "__main__":
    main()
