"""
1. Challenger Cleaning

Removes from each comment the quotes of the post (selftext) and of the previous
comment, swaps URLs for <URL>, and then preprocesses the text (lowercasing,
markdown stripping, stopword removal, lemmatization, ...).

Usage:
    python challenger_cleaning.py --input final_dataset_1.csv --output cleaned_dataset.csv
"""

import argparse
import re
import string

import contractions  # For expanding contractions like "don't" to "do not"
import emoji  # For handling emojis
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag
from nltk.tokenize import word_tokenize
from tqdm import tqdm

# --- Download NLTK resources (if not already downloaded) ---
# punkt_tab / averaged_perceptron_tagger_eng are required by newer NLTK versions.
for resource in ['wordnet', 'punkt', 'punkt_tab', 'stopwords',
                 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng']:
    nltk.download(resource, quiet=True)

# =============================================================================
# 1.1. Preprocessing constants
# =============================================================================
STOP_WORDS = set(stopwords.words('english'))
# Custom stopwords: common Reddit/CMV terms
CUSTOM_STOP_WORDS = {"cmv", "op", "edit", "eta", "tldr", "dr", "tl", "selftext", "thread_body"}
STOP_WORDS.update(CUSTOM_STOP_WORDS)

LEMMATIZER = WordNetLemmatizer()
MIN_TOKENS_AFTER_PREPROCESSING = 5  # Filter out very short texts


# =============================================================================
# 1.2. Removing Quotes and URLs
# =============================================================================
def clean_thread_body_1(row):
    '''
    1. thread_body에서 '>'로 시작하고 '\n'으로 끝나는 모든 문자열을 찾습니다.
    2. 찾은 문자열이 selftext에 존재하는지 확인합니다.
    3. 존재한다면 thread_body에서 해당 문자열을 제거합니다.
    4. 최종적으로 수정된 thread_body를 반환합니다.
    '''
    thread_body_list = row['thread_body']
    selftext = row['selftext']

    cleaned_body = []
    for comment in thread_body_list:
        # Find all substrings starting with '>' and ending with '\n\n'
        matches = re.findall(r'(>.*?\n\n)', comment)
        for match in matches:
            # Check if the match exists in selftext
            if isinstance(selftext, str) and re.sub(r'[>\n]', '', match).strip() in selftext:
                # Remove the match from thread_body
                comment = comment.replace(match, '')
        cleaned_body.append(comment)

    return cleaned_body


def clean_thread_body_2(row):
    '''
    1. reference 텍스트 만들기: thread_body[:-1]
    2. thread_body에서 '>'로 시작하고 '\n'으로 끝나는 모든 문자열을 찾습니다.
    3. 찾은 문자열이 reference에 존재하는지 확인합니다.
    4. 존재한다면 thread_body에서 해당 문자열을 제거합니다.
    5. 최종적으로 수정된 thread_body를 반환합니다.
    '''
    thread_body_list = row['thread_body']

    cleaned_body = []
    for idx, comment in enumerate(thread_body_list):
        # Check if the sentence starts with '>' and ends with '\n\n'
        matches = re.findall(r'(>.*?\n\n)', comment)
        reference = thread_body_list[idx - 1] if idx > 0 else None
        if reference:
            for match in matches:
                # Check if the match exists in the reference
                if re.sub(r'[>\n]', '', match).strip() in reference:
                    # Remove the match from thread_body
                    comment = comment.replace(match, '')
        cleaned_body.append(comment)

    return cleaned_body


URL_PATTERN = r'(\(?https?://[^\s]+\)?)'


def replace_urls(text):  # 없애는 대신 <URL>로 바꿈
    return re.sub(URL_PATTERN, '<URL>', text) if isinstance(text, str) else text


def remove_urls(row):
    return [replace_urls(comment) for comment in row['thread_body']]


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
        return nltk.corpus.wordnet.NOUN  # Default to noun


# --- Main Preprocessing Function ---
def preprocess_text(text):
    if not isinstance(text, str) or not text.strip():
        return ""

    # Lowercasing
    text = text.lower()

    # Markdown stripping (keeping the content)
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Italics *text*
    text = re.sub(r'_([^_]+)_', r'\1', text)  # Italics _text_
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Bold **text**
    text = re.sub(r'__([^_]+)__', r'\1', text)  # Bold __text__
    text = re.sub(r'~~([^~]+)~~', r'\1', text)  # Strikethrough
    # Remove list markers (keeping the content)
    text = re.sub(r'^\s*[\*\-\+]\s+', '', text, flags=re.MULTILINE)  # Bullet points
    text = re.sub(r'^\s*\d+\.\s+', '', text, flags=re.MULTILINE)  # Numbered lists
    # Remove heading markers
    text = re.sub(r'^#+\s*', '', text, flags=re.MULTILINE)
    # Remove spoiler tags >!text!< (keeping the content)
    text = re.sub(r'>!([^!<]+)!<', r'\1', text)

    # User/Subreddit mention replacement
    text = re.sub(r'/u/\w+|u/\w+', '<USER>', text)
    text = re.sub(r'/r/\w+|r/\w+', '<SUBREDDIT>', text)

    # Emoji removal
    text = emoji.replace_emoji(text, replace='')

    # Contraction expansion
    text = contractions.fix(text)

    # Punctuation removal (keep < and > so that <URL>, <USER>, ... tokens survive)
    punct_to_remove = string.punctuation.replace("<", "").replace(">", "")
    translator = str.maketrans('', '', punct_to_remove)
    text = text.translate(translator)

    # Number replacement
    text = re.sub(r'\b\d+\b', '<NUM>', text)  # Replaces standalone numbers

    # Change abbreviations to full forms
    abbreviations = {
        r'\bAITA\b': 'Am I the Asshole',
        r'\bYTA\b': 'You are the Asshole',
        r'\bNTA\b': 'Not the Asshole',
        r'\bIMO\b': 'In my opinion',
        r'\bIMHO\b': 'In my humble opinion'
    }
    for abbr, full in abbreviations.items():
        text = re.sub(abbr, full, text, flags=re.IGNORECASE)

    # Tokenization
    tokens = word_tokenize(text)

    # Stopword removal (also remove single char tokens)
    tokens = [word for word in tokens if word not in STOP_WORDS and len(word) > 1]

    # Lemmatization (with POS tagging for better accuracy)
    pos_tags = pos_tag(tokens)
    lemmatized_tokens = [LEMMATIZER.lemmatize(word, get_wordnet_pos(pos)) for word, pos in pos_tags]

    # Filter out if too few tokens remain
    if len(lemmatized_tokens) < MIN_TOKENS_AFTER_PREPROCESSING:
        return ""

    # Rejoin tokens and normalize whitespace
    processed_text = " ".join(lemmatized_tokens).strip()
    processed_text = re.sub(r'\s+', ' ', processed_text)

    return processed_text


# =============================================================================
# Pipeline
# =============================================================================
POST_TEXT_CANDIDATES = ['selftext', 'selftext_comment']


def get_post_text_col(df):
    """Post 본문 열 이름 (데이터셋에 따라 'selftext' 또는 'selftext_comment')."""
    for col in POST_TEXT_CANDIDATES:
        if col in df.columns:
            return col
    raise KeyError(f"No post text column found (expected one of {POST_TEXT_CANDIDATES})")


def clean_challenger(df):
    text_col = get_post_text_col(df)

    # 텍스트 처리를 위해 selftext가 null이면 제거
    df = df.dropna(subset=text_col)

    # post와 thread_id별로 묶어야 quote가 있는지 확인 가능하기 때문에 그룹화. 그 이후 다시 explode.
    grouped_body = df.groupby('thread_id')['body'].apply(list)
    grouped_id = df.groupby('thread_id')['comment_id'].apply(list)
    grouped_body_df = grouped_body.to_frame().reset_index()
    grouped_id = grouped_id.to_frame().reset_index()
    grouped_body_df = grouped_body_df.merge(
        df[['thread_id', text_col]].rename(columns={text_col: 'selftext'}), on='thread_id', how='left')
    grouped_body_df = grouped_body_df.merge(grouped_id, on='thread_id', how='left')
    cache = grouped_body_df.drop_duplicates('thread_id').copy()

    # clean_thread_body_* / remove_urls read the comment list from 'thread_body'
    cache['thread_body'] = cache['body']
    cache['thread_body'] = cache.apply(clean_thread_body_1, axis=1)
    cache['thread_body'] = cache.apply(clean_thread_body_2, axis=1)
    cache['body'] = cache.apply(remove_urls, axis=1)
    cache = cache.explode(['body', 'comment_id'])

    df = df.merge(cache[['comment_id', 'body']], how='left', on='comment_id')
    df['processed_body'] = [preprocess_text(x) for x in tqdm(df['body_y'], desc="Preprocessing body_y")]
    df = df.drop('body_y', axis=1)
    return df


def main():
    parser = argparse.ArgumentParser(description="Challenger cleaning")
    parser.add_argument('--input', default='final_dataset_1.csv')
    parser.add_argument('--output', default='cleaned_dataset.csv')
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df = clean_challenger(df)
    df.to_csv(args.output, index=False)
    print(f"Saved cleaned data ({len(df)} rows) to {args.output}")


if __name__ == '__main__':
    main()
