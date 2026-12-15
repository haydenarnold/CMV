import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import matplotlib.ticker as mticker

plt.rcParams['font.family'] = 'Arial'

# ==============================================================================
# ---  CONFIGURATION  ---
# ==============================================================================
DOCUMENTS_FILE = 'cmv_titles_with_topics.csv'
NO_OP_REPLY_FILE = 'no_op_reply_posts.csv'  # post_ids where OP did not reply to any commenter
OUTPUT_DIR = 'temporal_visualizations_monthly'
DPI = 300
ROLLING_WINDOW = 6  # 6-month rolling average for smoothing

# Define topic baskets for thematic analysis
KEY_TOPICS = [
    'Israel and Palestine', 'Artificial Intelligence', 'Religion', 'Social Media and Censorship', 'Feminism'
]
IDENTITY_TOPICS = [
    'Feminism', 'Racism', 'Transgenderism', 'LGBTQ', 'White Privilege', 'Cultural Appropriation'
]
ECONOMIC_TOPICS = [
    'Taxes', 'Minimum Wage', 'Jobs and Unemployment', 'Wealth Inequality', 'Capitalism', 'Housing Supply and Pricing'
]

# ==============================================================================
# ---  HELPER FUNCTIONS  ---
# ==============================================================================
def setup_output_directory():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

def save_plot(fig, filename_base):
    png_path = os.path.join(OUTPUT_DIR, f"{filename_base}.png")
    pdf_path = os.path.join(OUTPUT_DIR, f"{filename_base}.pdf")
    fig.savefig(png_path, dpi=DPI, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    print(f"  - Saved {png_path} and {pdf_path}")
    plt.close(fig)

def create_monthly_summary(df, group_col, value_col, agg_func='size'):
    """Helper to create a monthly time-series summary from the main dataframe."""
    if agg_func == 'size':
        series = df.groupby(['month', group_col]).size().unstack(fill_value=0)
    else: # Assumes 'mean' for other cases
        series = df.groupby(['month', group_col])[value_col].mean().unstack(fill_value=0)
    return series

# ==============================================================================
# ---  VISUALIZATION FUNCTIONS  ---
# ==============================================================================

def plot_1_topic_trends(df):
    print("\n1. Generating Monthly Popularity of Key Topics...")
    monthly_counts = create_monthly_summary(df, 'topic_title', None, 'size')
    trends_smoothed = monthly_counts[KEY_TOPICS].rolling(window=ROLLING_WINDOW).mean()

    fig, ax = plt.subplots(figsize=(18, 9))
    sns.lineplot(data=trends_smoothed, ax=ax, linewidth=2.5, palette='Spectral_r', dashes=False)
    ax.set_title(f'Monthly Popularity of Key Topics ({ROLLING_WINDOW}-Month Rolling Average)', fontsize=24, pad=20)
    ax.set_xlabel('Year', fontsize=18)
    ax.set_ylabel('Average Monthly Posts', fontsize=18)
    ax.legend(title='Topic', fontsize=16)
    ax.tick_params(axis='both', labelsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.margins(x=0.01)
    save_plot(fig, "01_topic_popularity_monthly")

def plot_2_political_evolution(df):
    print("\n2. Generating Monthly Evolution of Political Discourse...")
    political_trend = df.groupby('month')['topic_politicality'].mean() * 100
    political_trend_smoothed = political_trend.rolling(window=ROLLING_WINDOW).mean()
    
    fig, ax = plt.subplots(figsize=(15, 9))
    sns.lineplot(x=political_trend.index, y=political_trend.values, ax=ax, color='#D3D3D3', label='Monthly Percentage')
    sns.lineplot(x=political_trend_smoothed.index, y=political_trend_smoothed.values, ax=ax, color='black', linewidth=2.5, label=f'{ROLLING_WINDOW}-Month Rolling Average')
    #ax.set_title('Evolution of Political Discourse on r/ChangeMyView', fontsize=20, pad=20)
    ax.set_xlabel('Year', fontsize=20)
    ax.set_ylabel('Percentage of Posts on Political Topics', fontsize=20)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    #ax.set_ylim(bottom=0)
    ax.margins(x=0.01)
    ax.tick_params(axis='both', labelsize=18)
    ax.legend(fontsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    save_plot(fig, "02_political_discourse_monthly")

def plot_3_identity_topics(df):
    print("\n3. Generating Thematic Evolution of Identity Topics...")
    df_identity = df[df['topic_title'].isin(IDENTITY_TOPICS)]
    monthly_counts = create_monthly_summary(df_identity, 'topic_title', None, 'size')
    
    # Use percentages for the stacked plot for better comparison over time
    monthly_totals = monthly_counts.sum(axis=1)
    monthly_percentages = monthly_counts.divide(monthly_totals, axis=0).fillna(0) * 100
    trends_smoothed = monthly_percentages.rolling(window=ROLLING_WINDOW).mean()

    fig, ax = plt.subplots(figsize=(18, 9))
    ax.stackplot(trends_smoothed.index, trends_smoothed.T, labels=trends_smoothed.columns,
                 colors=sns.color_palette("viridis", len(trends_smoothed.columns)))
    ax.set_title(f'Thematic Composition of Identity-Related Topics ({ROLLING_WINDOW}-Month Rolling Average)', fontsize=24, pad=20)
    ax.set_xlabel('Year', fontsize=18)
    ax.set_ylabel('Percentage of Posts within Theme (%)', fontsize=18)
    ax.set_ylim(0, 100)
    ax.margins(x=0.01, y=0)
    ax.tick_params(axis='both', labelsize=16)
    ax.legend(loc='upper left', fontsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    save_plot(fig, "03_identity_topics_evolution")

def plot_4_economic_topics(df):
    print("\n4. Generating Thematic Evolution of Economic Topics...")
    df_economic = df[df['topic_title'].isin(ECONOMIC_TOPICS)]
    monthly_counts = create_monthly_summary(df_economic, 'topic_title', None, 'size')
    
    monthly_totals = monthly_counts.sum(axis=1)
    monthly_percentages = monthly_counts.divide(monthly_totals, axis=0).fillna(0) * 100
    trends_smoothed = monthly_percentages.rolling(window=ROLLING_WINDOW).mean()

    fig, ax = plt.subplots(figsize=(18, 9))
    ax.stackplot(trends_smoothed.index, trends_smoothed.T, labels=trends_smoothed.columns,
                 colors=sns.color_palette("plasma", len(trends_smoothed.columns)))
    ax.set_title(f'Thematic Composition of Economic Topics ({ROLLING_WINDOW}-Month Rolling Average)', fontsize=24, pad=20)
    ax.set_xlabel('Year', fontsize=18)
    ax.set_ylabel('Percentage of Posts within Theme (%)', fontsize=18)
    ax.set_ylim(0, 100)
    ax.margins(x=0.01, y=0)
    ax.tick_params(axis='both', labelsize=16)
    ax.legend(loc='upper left', fontsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    save_plot(fig, "04_economic_topics_evolution")

def plot_5_confidence_over_time(df):
    print("\n5. Generating Monthly Model Confidence Trend...")
    confidence_trend = df.groupby('month')['topic_probability'].mean()
    confidence_trend_smoothed = confidence_trend.rolling(window=ROLLING_WINDOW).mean()
    
    fig, ax = plt.subplots(figsize=(18, 9))
    sns.lineplot(x=confidence_trend.index, y=confidence_trend.values, ax=ax, color='#cccccc', label='Monthly Average', alpha=0.7)
    sns.lineplot(x=confidence_trend_smoothed.index, y=confidence_trend_smoothed.values, ax=ax, color='#00688b', linewidth=2.5, label=f'{ROLLING_WINDOW}-Month Rolling Average')
    ax.set_title('Average Topic Model Confidence Over Time', fontsize=24, pad=20)
    ax.set_xlabel('Year', fontsize=18)
    ax.set_ylabel('Mean Topic Probability', fontsize=18)
    ax.set_ylim(0, 1)
    ax.margins(x=0.01)
    ax.tick_params(axis='both', labelsize=16)
    ax.legend(fontsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    save_plot(fig, "05_model_confidence_monthly")

def plot_6_moral_debate(df):
    print("\n6. Generating Trend in Abstract Moral Debate...")
    df_moral = df[df['topic_title'] == 'Wrong vs Right']
    moral_trend = df_moral.groupby('month').size()
    moral_trend_smoothed = moral_trend.rolling(window=ROLLING_WINDOW).mean()

    fig, ax = plt.subplots(figsize=(18, 9))
    sns.lineplot(x=moral_trend_smoothed.index, y=moral_trend_smoothed.values, ax=ax, color='#5e3c99', linewidth=2.5)
    ax.fill_between(moral_trend_smoothed.index, moral_trend_smoothed.values, color='#5e3c99', alpha=0.1)
    
    ax.set_title(f'Prevalence of "Wrong vs Right" Topic ({ROLLING_WINDOW}-Month Rolling Average)', fontsize=24, pad=20)
    ax.set_xlabel('Year', fontsize=18)
    ax.set_ylabel('Average Monthly Posts', fontsize=18)
    ax.margins(x=0.01)
    ax.set_ylim(bottom=0)
    ax.tick_params(axis='both', labelsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    save_plot(fig, "06_abstract_moral_debate_monthly")

# ==============================================================================
# ---  MAIN EXECUTION  ---
# ==============================================================================
if __name__ == "__main__":
    print("="*80)
    print("Starting Comprehensive Temporal Visualization Generation")
    print("="*80)
    
    setup_output_directory()
    sns.set_theme(style="white")
    
    try:
        print(f"Loading document data from: {DOCUMENTS_FILE}")
        df = pd.read_csv(DOCUMENTS_FILE)
        
        # Keep only posts where OP never replied to a commenter (or there were no comments)
        keep = set(pd.read_csv(NO_OP_REPLY_FILE)['post_id'].astype(str))
        df = df[df['url'].str.extract(r'comments/(\w+)/')[0].isin(keep)].copy()
        print(f"Posts with no OP reply to commenters: {len(df)}")

        df['created_utc'] = pd.to_datetime(df['created_utc'], unit='s')
        df['month'] = df['created_utc'].dt.to_period('M').dt.to_timestamp()
        
    except FileNotFoundError as e:
        print(f"\nERROR: Could not find '{e.filename}'")
        print("Please ensure it is in the same directory as this script.")
        exit()
    except Exception as e:
        print(f"An error occurred during data processing: {e}")
        exit()

    # --- Generate all six plots ---
    #plot_1_topic_trends(df)
    plot_2_political_evolution(df)
    #plot_3_identity_topics(df)
    #plot_4_economic_topics(df)
    #plot_5_confidence_over_time(df)
    #plot_6_moral_debate(df)

    print("\n" + "="*80)
    print(f"SUCCESS! All visualizations saved to '{OUTPUT_DIR}' directory.")
    print("="*80)

