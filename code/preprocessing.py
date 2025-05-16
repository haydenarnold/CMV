import pandas as pd
import re
import nltk
import string
import ast # For safely evaluating string representations of lists
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
from bs4 import BeautifulSoup # For more robust HTML/Markdown stripping if needed
import contractions # For expanding contractions like "don't" to "do not"
import emoji # For handling emojis
import time

# --- Download NLTK resources (if not already downloaded) ---
try:
    nltk.data.find('corpora/wordnet')
except nltk.downloader.DownloadError:
    nltk.download('wordnet')
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords')
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except nltk.downloader.DownloadError:
    nltk.download('averaged_perceptron_tagger')

# --- Constants ---
STOP_WORDS = set(stopwords.words('english'))
# Add custom stopwords if needed, e.g., common Reddit/CMV terms
CUSTOM_STOP_WORDS = {"cmv", "op", "edit", "eta", "tldr", "dr", "tl", "selftext", "thread_body"}
STOP_WORDS.update(CUSTOM_STOP_WORDS)

LEMMATIZER = WordNetLemmatizer()
MIN_TOKENS_AFTER_PREPROCESSING = 5 # Filter out very short texts

# --- Helper function to convert NLTK POS tags to WordNet POS tags ---
def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return nltk.corpus.wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return nltk.corpus.wordnet.VERB
    elif treebank_tag.startswith('N'):
        return nltk.corpus.wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return nltk.corpus.wordnet.ADV
    else:
        return nltk.corpus.wordnet.NOUN # Default to noun

# --- Main Preprocessing Function ---
def preprocess_text(text):
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Remove Quoted Text (lines starting with '>')
    lines = text.split('\n')
    cleaned_lines = [line for line in lines if not line.strip().startswith('>')]
    text = "\n".join(cleaned_lines)

    # 2. Lowercasing
    text = text.lower()

    # 3. URL Removal/Replacement
    text = re.sub(r'https?://\S+|www\.\S+', '<URL>', text)

    # 4. Markdown Stripping (Basic - for more complex, consider markdown library)
    # Remove bold/italics markers (keeping the content)
    text = re.sub(r'\*([^*]+)\*', r'\1', text) # Italics *text*
    text = re.sub(r'_([^_]+)_', r'\1', text) # Italics _text_
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text) # Bold **text**
    text = re.sub(r'__([^_]+)__', r'\1', text) # Bold __text__
    text = re.sub(r'~~([^~]+)~~', r'\1', text) # Strikethrough
    # Remove list markers (keeping the content)
    text = re.sub(r'^\s*[\*\-\+]\s+', '', text, flags=re.MULTILINE) # Bullet points
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE) # Numbered lists
    # Remove heading markers
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    # Remove spoiler tags >!text!< (keeping the content)
    text = re.sub(r'>!([^!<]+)!<', r'\1', text)


    # 5. User/Subreddit Mention Removal/Replacement
    text = re.sub(r'/u/\w+|u/\w+', '<USER_MENTION>', text)
    text = re.sub(r'/r/\w+|r/\w+', '<SUBREDDIT_MENTION>', text)

    # 6. Emoji Removal (or replacement with text description)
    text = emoji.replace_emoji(text, replace='') # Removes emojis

    # 7. Contraction Expansion
    text = contractions.fix(text)

    # 8. Punctuation Removal (keep apostrophes within words if not handled by contractions, but contractions.fix usually does)
    # string.punctuation already includes apostrophe. If contractions.fix is good, we can remove all.
    translator = str.maketrans('', '', string.punctuation)
    text = text.translate(translator)

    # 9. Number Removal/Replacement
    text = re.sub(r'\b\d+\b', '<NUM>', text) # Replaces standalone numbers

    # 10. Tokenization
    tokens = word_tokenize(text)

    # 11. Stopword Removal
    tokens = [word for word in tokens if word not in STOP_WORDS and len(word) > 1] # also remove single char tokens

    # 12. Lemmatization (with POS tagging for better accuracy)
    pos_tags = pos_tag(tokens)
    lemmatized_tokens = [LEMMATIZER.lemmatize(word, get_wordnet_pos(pos)) for word, pos in pos_tags]

    # Filter out if too few tokens remain
    if len(lemmatized_tokens) < MIN_TOKENS_AFTER_PREPROCESSING:
        return ""

    # 13. Rejoin tokens and remove extra whitespace
    processed_text = " ".join(lemmatized_tokens).strip()
    processed_text = re.sub(r'\s+', ' ', processed_text) # Normalize multiple spaces to one

    return processed_text

# --- Main Processing Logic ---
def process_cmv_data(filepath="test.csv"):
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None

    processed_data = []
    processed_selftexts_cache = {} # Cache for unique selftexts

    print(f"Starting preprocessing of {len(df)} rows...")
    for index, row in df.iterrows():
        if (index + 1) % 100 == 0:
            print(f"Processing row {index+1}/{len(df)}...")

        # Use the first part of the ID to identify unique OPs/threads
        # Assuming ID structure is something like 'threadid_commentid' or just a unique thread ID
        # For the sample data, the first 24 chars of 'id' seem to be the thread ID.
        thread_id_part = str(row['id'])[:24] # Adjust if ID structure is different

        # Preprocess selftext (OP's post)
        original_selftext = row['selftext']
        cleaned_selftext = ""
        if pd.notna(original_selftext) and original_selftext.strip():
            if thread_id_part in processed_selftexts_cache:
                cleaned_selftext = processed_selftexts_cache[thread_id_part]
            else:
                cleaned_selftext = preprocess_text(original_selftext)
                processed_selftexts_cache[thread_id_part] = cleaned_selftext

        # Preprocess thread_body (comments)
        # thread_body is a string representation of a list of comments
        original_thread_body_str = row['thread_body']
        cleaned_comments_for_row = []

        if pd.notna(original_thread_body_str):
            try:
                # Safely evaluate the string to a list
                comments_list = ast.literal_eval(original_thread_body_str)
                if isinstance(comments_list, list):
                    for comment_text in comments_list:
                        if pd.notna(comment_text) and isinstance(comment_text, str) and comment_text.strip():
                            cleaned_comment = preprocess_text(comment_text)
                            cleaned_comments_for_row.append(cleaned_comment)
                        else:
                            cleaned_comments_for_row.append("") # Handle empty/NaN comments within the list
                else:
                    # If not a list (e.g., single comment string not in list format, though sample shows list)
                    if isinstance(original_thread_body_str, str) and original_thread_body_str.strip():
                         cleaned_comments_for_row.append(preprocess_text(original_thread_body_str))
                    else:
                         cleaned_comments_for_row.append("")
            except (ValueError, SyntaxError):
                # If ast.literal_eval fails, it might be a single comment string or malformed
                # Fallback: treat as a single string if it's a string
                if isinstance(original_thread_body_str, str) and original_thread_body_str.strip():
                    cleaned_comments_for_row.append(preprocess_text(original_thread_body_str))
                else:
                    cleaned_comments_for_row.append("")
        else:
            cleaned_comments_for_row.append("") # Handle cases where thread_body is NaN

        # Store original IDs and scores for linking later
        processed_data.append({
            'original_id': row['id'],
            'original_selftext': original_selftext,
            'cleaned_selftext': cleaned_selftext,
            'original_thread_body_comments': original_thread_body_str, # Store the original string
            'cleaned_thread_body_comments': cleaned_comments_for_row, # This will be a list of cleaned comments
            'is_delta': row['is_delta'], # Keep other relevant columns
            'score': row['score'],
            'thread_score': row['thread_score']
        })

    print("Preprocessing finished.")
    return pd.DataFrame(processed_data)

# --- Example Usage ---
if __name__ == "__main__":
    before = time.time()
    processed_df = process_cmv_data("../../../Dropbox/cmv.csv")
    print(f"Completed process in {time.time() - before} seconds.")

    if processed_df is not None:
        # Save to a new CSV
        processed_df.drop(['original_selftext', 'original_thread_body_comments'], axis=1).to_csv("processed_cmv_data.csv", index=False)
        print("\nProcessed data saved to 'processed_cmv_data.csv'")