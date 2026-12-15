
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

plt.rcParams['font.family'] = 'Arial'

# Try to import wordcloud, and provide a friendly error message if it's not installed.
try:
    from wordcloud import WordCloud
except ImportError:
    print("WordCloud library not found.")
    print("Please install it by running: pip install wordcloud")
    WordCloud = None

# ==============================================================================
# ---  CONFIGURATION  ---
# ==============================================================================
TOPICS_FILE = 'bertopic_topics.csv'
DOCUMENTS_FILE = 'cmv_titles_bertopic.csv' # Using the specified document file
NO_OP_REPLY_FILE = 'no_op_reply_posts.csv'  # post_ids where OP did not reply to any commenter
THREAD_MAP_FILE = 'cmv_titles_with_topics.csv'  # maps thread_id -> post url
OUTPUT_DIR = 'topic_visualizations'
DPI = 300

# ==============================================================================
# ---  HELPER FUNCTIONS  ---
# ==============================================================================
def setup_output_directory():
    """Creates the output directory if it doesn't exist."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

def save_plot(fig, filename_base):
    """Saves the given figure as both PNG and PDF in the output directory."""
    png_path = os.path.join(OUTPUT_DIR, f"{filename_base}.png")
    pdf_path = os.path.join(OUTPUT_DIR, f"{filename_base}.pdf")
    
    fig.savefig(png_path, dpi=DPI, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    print(f"  - Saved {png_path}")
    print(f"  - Saved {pdf_path}")
    plt.close(fig)

# ==============================================================================
# ---  VISUALIZATION FUNCTIONS  ---
# ==============================================================================

def plot_political_distribution(df_topics):
    """
    Generates a pie chart of the distribution of documents in political vs. non-political topics.
    """
    print("\n1. Generating Political vs. Non-Political Document Distribution...")
    
    # Calculate the total number of documents in political vs non-political topics
    political_doc_counts = df_topics.groupby('Politicality')['Count'].sum()
    labels = {0: 'Non-Political', 1: 'Political'}
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.pie(political_doc_counts, 
           labels=[labels[i] for i in political_doc_counts.index], 
           autopct='%1.1f%%', 
           startangle=140, 
           colors=["#D6CCF5", "#7B6DCC"],
           textprops={'fontsize': 18})
    ax.set_title('Proportion of Documents in Political vs. Non-Political Topics', fontsize=22, pad=20)
    
    save_plot(fig, "01_political_document_distribution")

def plot_top_n_topics_by_politicality(df_topics, n=15):
    """
    Generates side-by-side horizontal bar charts for the top N political and non-political topics.
    """
    print(f"\n2. Generating Top {n} Political & Non-Political Topics...")
    
    df_political = df_topics[df_topics['Politicality'] == 1].nlargest(n, 'Count').sort_values('Count', ascending=True)
    df_non_political = df_topics[df_topics['Politicality'] == 0].nlargest(n, 'Count').sort_values('Count', ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(22, 12), sharex=True)
    #fig.suptitle(f'Top {n} Most Discussed Topics by Politicality', fontsize=24, y=1.02)

    # Political Topics
    axes[0].barh(df_political['Title'], df_political['Count'], color="black")
    axes[0].set_title('Political Topics', fontsize=30)
    axes[0].set_xlabel('Document Count', fontsize=24)
    axes[0].tick_params(axis='both', labelsize=22)
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    # Non-Political Topics
    axes[1].barh(df_non_political['Title'], df_non_political['Count'], color="black")
    axes[1].set_title('Non-Political Topics', fontsize=30)
    axes[1].set_xlabel('Document Count', fontsize=24)
    axes[1].tick_params(axis='both', labelsize=22)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    save_plot(fig, "02_top_topics_by_politicality")

def plot_topic_size_distribution(df_topics):
    """
    Generates a histogram showing the distribution of topic sizes.
    """
    print("\n3. Generating Topic Size Distribution...")
    
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.histplot(data=df_topics, x='Count', bins=50, kde=True, ax=ax)
    ax.set_title('Distribution of Topic Sizes', fontsize=22)
    ax.set_xlabel('Number of Documents in Topic', fontsize=18)
    ax.set_ylabel('Number of Topics', fontsize=18)
    ax.set_yscale('log')
    ax.set_xscale('log')
    ax.tick_params(axis='both', labelsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    save_plot(fig, "03_topic_size_distribution")

def plot_model_confidence(df_docs):
    """
    Generates a histogram of the model's prediction probabilities.
    """
    print("\n4. Generating Model Confidence Distribution...")
    
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.histplot(data=df_docs, x='Probability', bins=50, kde=True, ax=ax, color='purple')
    ax.set_title('Distribution of Document-Topic Assignment Probabilities', fontsize=22)
    ax.set_xlabel('Probability', fontsize=18)
    ax.set_ylabel('Number of Documents', fontsize=18)
    ax.tick_params(axis='both', labelsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    save_plot(fig, "04_model_confidence_distribution")

def plot_title_wordcloud(df_topics):
    """
    Generates a word cloud from the 'Title' column of the topics file.
    """
    if not WordCloud:
        print("\nSkipping Word Cloud visualization because the 'wordcloud' library is not installed.")
        return
        
    print("\n5. Generating Topic Title Word Cloud...")
    
    # Combine all topic titles into a single string
    text = ' '.join(df_topics['Title'].dropna())
    
    wordcloud = WordCloud(width=1600, height=800, background_color='white', colormap='viridis').generate(text)
    
    fig, ax = plt.subplots(figsize=(20, 10))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.set_axis_off()
    ax.set_title('Word Cloud of Topic Titles', fontsize=24, pad=20)
    
    save_plot(fig, "05_topic_title_wordcloud")

def plot_size_comparison_boxplot(df_topics):
    """
    Generates a boxplot comparing the size distributions of political and non-political topics.
    """
    print("\n6. Generating Topic Size Comparison Boxplot...")
    
    df_topics['Category'] = df_topics['Politicality'].map({0: 'Non-Political', 1: 'Political'})
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.boxplot(data=df_topics, x='Category', y='Count', ax=ax, palette='coolwarm')
    ax.set_title('Comparison of Topic Sizes', fontsize=22)
    ax.set_xlabel('Topic Category', fontsize=18)
    ax.set_ylabel('Number of Documents (Log Scale)', fontsize=18)
    ax.set_yscale('log')
    ax.tick_params(axis='both', labelsize=16)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    save_plot(fig, "06_topic_size_comparison_boxplot")


# ==============================================================================
# ---  MAIN EXECUTION  ---
# ==============================================================================
if __name__ == "__main__":
    print("="*80)
    print("Starting Visualization Generation Script")
    print("="*80)
    
    # Set up the environment
    setup_output_directory()
    sns.set_theme(style="white")
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

    # Load the datasets
    try:
        print(f"Loading topic data from: {TOPICS_FILE}")
        df_topics_raw = pd.read_csv(TOPICS_FILE)
        # Filter out the outlier topic for most visualizations
        df_topics = df_topics_raw[df_topics_raw['Topic'] != -1].copy()

        print(f"Loading document data from: {DOCUMENTS_FILE}")
        df_docs = pd.read_csv(DOCUMENTS_FILE)

        # Restrict to posts where OP never replied to a commenter (or had no comments),
        # and recompute topic counts from that subset.
        keep = set(pd.read_csv(NO_OP_REPLY_FILE)['post_id'].astype(str))
        m = pd.read_csv(THREAD_MAP_FILE, usecols=['thread_id', 'url'])
        m['post_id'] = m['url'].str.extract(r'comments/(\w+)/')[0]
        keep_threads = set(m.loc[m['post_id'].isin(keep), 'thread_id'])
        df_docs = df_docs[df_docs['thread_id'].isin(keep_threads)].copy()
        print(f"Posts with no OP reply to commenters: {len(df_docs)}")
        counts = df_docs['Topic'].value_counts()
        df_topics['Count'] = df_topics['Topic'].map(counts).fillna(0).astype(int)
    except FileNotFoundError as e:
        print(f"\nERROR: Could not find a required data file: {e.filename}")
        print("Please ensure both 'bertopic_topics.csv' and 'cmv_titles_bertopic.csv' are in the same directory as this script.")
        exit()

    # --- Generate all plots ---
    #plot_political_distribution(df_topics)
    plot_top_n_topics_by_politicality(df_topics, n=10)
    #plot_topic_size_distribution(df_topics)
    #plot_model_confidence(df_docs)
    #plot_title_wordcloud(df_topics)
    #plot_size_comparison_boxplot(df_topics)

    print("\n" + "="*80)
    print("SUCCESS! All visualizations have been saved to the 'topic_visualizations' directory.")
    print("="*80)
