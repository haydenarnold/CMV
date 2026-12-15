"""
2. Training Word2Vec Model + 3. Calculating evidence and intuition scores
(+ 4. time-aware delta ratios for OPs and commenters)

- Trains a skip-gram Word2Vec model on the challengers' preprocessed comments.
- Wraps the word vectors in a SentenceTransformer (mean pooling) to embed texts.
- Score = cosine similarity between each text and the mean embedding of the
  evidence / intuition keywords, adjusted for length (10-token bins) and z-scored.
  Comments -> *_comment columns. Posts are de-duplicated by post_id, scored and
  z-scored among posts, then attached to every row -> *_post columns.
- delta_ratio (OP): share of the OP's earlier posts in which they gave a delta.
  delta_ratio_c (commenter): share of the author's earlier comments that
  received a delta. Same definition as final_dataset_3(delta_ratios_fixed).csv.

Requires challenger_cleaning.py in the same folder (shared preprocessing).

Usage:
    python w2v_score.py --input cleaned_dataset.csv --model word2vec_0728.model --output scored_dataset.csv
    python w2v_score.py --skip-training   # reuse an already trained model
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from scipy.stats import zscore
from sentence_transformers import SentenceTransformer, util
from sentence_transformers.models import Pooling
from tqdm import tqdm

from challenger_cleaning import get_post_text_col, preprocess_text, replace_urls

EVIDENCE_KEYWORDS = [
    "accurate", "exact", "intelligence", "precise", "search",
    "analyse", "examination", "investigate", "procedure", "show",
    "analysis", "examine", "investigation", "process", "statistics",
    "correct", "expert", "knowledge", "proof", "study",
    "correction", "explore", "lab", "question", "trial",
    "data", "fact", "learn", "read", "real",
    "dossier", "find", "logic", "reason", "true",
    "education", "findings", "logical", "research", "truth",
    "evidence", "information", "method", "science", "truthful",
    "evident", "inquiry", "pinpoint", "scientific"
]

INTUITION_KEYWORDS = [
    "advice", "doubt", "mislead", "suggestion",
    "belief", "fake", "mistaken", "suspicion",
    "believe", "fake news", "mistrust", "view",
    "bogus", "feeling", "opinion", "viewpoint",
    "common sense", "genuine", "perspective", "wrong",
    "deceive", "guess", "phony",
    "deception", "gut", "point of view",
    "dishonest", "instinct", "propaganda",
    "dishonesty", "intuition", "sense",
    "distrust", "lie", "suggest"
]


# =============================================================================
# 2. Training Word2Vec Model
# =============================================================================
class EpochLogger(CallbackAny2Vec):
    def __init__(self):
        self.epoch = 0
        self.start_time = time.time()

    def on_epoch_begin(self, model):
        print(f"Epoch #{self.epoch + 1} 시작")

    def on_epoch_end(self, model):
        elapsed = time.time() - self.start_time
        print(f"Epoch #{self.epoch + 1} 종료 - 누적 시간: {elapsed:.2f}초")
        self.epoch += 1


class MySentences:
    """문장을 generator로 반환하는 iterable 클래스 (epoch마다 다시 순회 가능)."""

    def __init__(self, texts):
        self.texts = texts  # DataFrame의 Series 또는 리스트

    def __iter__(self):
        for line in tqdm(self.texts, desc="Streaming"):
            yield line.split()


def train_word2vec(df, model_path):
    # challenger의 댓글만 선택
    train = df[df['ChallengerOP'] == 'C'].dropna(subset='processed_body')
    train = train[train['processed_body'].str.strip() != '']

    sentences = MySentences(train['processed_body'])
    w2v_model = Word2Vec(
        sentences=sentences,
        vector_size=300,  # 논문 기준
        window=5,
        min_count=10,  # 최소 등장 횟수
        workers=8,  # 병렬 처리
        sg=1,  # skip-gram
        epochs=10,
        callbacks=[EpochLogger()],
    )
    w2v_model.save(model_path)
    print(f"Saved Word2Vec model to {model_path}")
    return w2v_model


# =============================================================================
# Word2Vec -> SentenceTransformer
# =============================================================================
class WordEmbeddings(nn.Module):
    """Custom Word2Vec embedding module for SentenceTransformer."""

    def __init__(self, word_vectors=None):
        super().__init__()
        if word_vectors is not None:
            self.word2idx = {word: idx for idx, word in enumerate(word_vectors.index_to_key)}
            self.idx2word = word_vectors.index_to_key
            self.embedding = nn.Embedding.from_pretrained(
                embeddings=torch.tensor(word_vectors.vectors), freeze=True
            )
        else:
            self.word2idx = {}
            self.idx2word = []
            self.embedding = None

    def forward(self, features):
        sentences = features['text']
        batch_indices = []
        max_len = 0

        # 토큰 인덱스 변환 및 최대 길이 계산 (OOV -> index 0)
        for sentence in sentences:
            tokens = sentence.strip().split()
            indices = [self.word2idx.get(token, 0) for token in tokens]
            batch_indices.append(indices)
            max_len = max(max_len, len(indices))

        # 패딩
        padded_indices = []
        attention_masks = []
        for indices in batch_indices:
            pad_len = max_len - len(indices)
            padded_indices.append(indices + [0] * pad_len)
            attention_masks.append([1] * len(indices) + [0] * pad_len)

        device = self.embedding.weight.device
        indices_tensor = torch.tensor(padded_indices, dtype=torch.long, device=device)  # (batch, max_len)
        features['token_embeddings'] = self.embedding(indices_tensor)  # (batch, max_len, dim)
        features['attention_mask'] = torch.tensor(attention_masks, device=device)
        return features

    def tokenize(self, texts):
        return {'text': texts}

    def get_word_embedding_dimension(self):
        return self.embedding.embedding_dim

    def save(self, output_path):
        os.makedirs(output_path, exist_ok=True)
        with open(os.path.join(output_path, 'vocab.txt'), 'w', encoding='utf-8') as f:
            for word in self.idx2word:
                f.write(f"{word}\n")
        torch.save(self.embedding.state_dict(), os.path.join(output_path, 'embeddings.pt'))

    def load(self, input_path):
        with open(os.path.join(input_path, 'vocab.txt'), 'r', encoding='utf-8') as f:
            self.idx2word = [line.strip() for line in f]
            self.word2idx = {word: idx for idx, word in enumerate(self.idx2word)}
        weight = torch.load(os.path.join(input_path, 'embeddings.pt'))
        self.embedding = nn.Embedding(len(self.idx2word), weight['weight'].shape[1])
        self.embedding.load_state_dict(weight)
        self.embedding.weight.requires_grad = False


def build_sentence_model(w2v_model):
    word_embedding_model = WordEmbeddings(w2v_model.wv)
    pooling_model = Pooling(word_embedding_model.get_word_embedding_dimension(), pooling_mode_mean_tokens=True)
    return SentenceTransformer(modules=[word_embedding_model, pooling_model])


# =============================================================================
# 3. Calculating evidence and intuition scores (comments + posts)
# =============================================================================
def get_embeddings(text, model):
    corpus_embeddings = model.encode(text, batch_size=1024, show_progress_bar=True, convert_to_tensor=True)
    assert len(corpus_embeddings) == len(text)
    return corpus_embeddings


def length_adjustment_bin(df, length_column='length', minimum_length=10):
    bins = range(0, df[length_column].max() + minimum_length, minimum_length)
    df[f'{length_column}_bin'] = pd.cut(df[length_column], bins=bins)
    df['evidence_mean'] = df.groupby(f'{length_column}_bin', observed=False)['avg_evidence_score'].transform('mean')
    df['evidence_adj'] = df['avg_evidence_score'] - df['evidence_mean']

    df['intuition_mean'] = df.groupby(f'{length_column}_bin', observed=False)['avg_intuition_score'].transform('mean')
    df['intuition_adj'] = df['avg_intuition_score'] - df['intuition_mean']
    return df


def evidence_minus_intuition_score(df, evidence_column='evidence_adj', intuition_column='intuition_adj'):
    # nan_policy='omit': empty texts (length 0) fall outside every bin and get NaN;
    # without this a single NaN would turn the whole z-score column into NaN.
    df[['evidence_z', 'intuition_z']] = df[[evidence_column, intuition_column]].apply(zscore, nan_policy='omit')
    df['evidence_minus_intuition_score'] = df['evidence_z'] - df['intuition_z']
    return df


def score_texts(texts, model, keyword_embeddings, chunk_size=200000):
    """
    texts: preprocessed texts (Series). Returns a DataFrame (same index) with
    length, avg_evidence_score, avg_intuition_score, evidence_z, intuition_z,
    evidence_minus_intuition_score — length-adjusted and z-scored within `texts`.
    """
    evidence_embeddings, intuition_embeddings = keyword_embeddings
    texts = texts.fillna('')  # Empty strings become NaN when read back from CSV

    evidence_sim = torch.Tensor()
    intuition_sim = torch.Tensor()
    for idx in range(0, len(texts), chunk_size):
        batch_text = list(texts.iloc[idx:idx + chunk_size])
        text_embeddings = get_embeddings(batch_text, model)
        evidence_sim = torch.cat((evidence_sim, util.cos_sim(text_embeddings, evidence_embeddings).cpu()), 0)
        intuition_sim = torch.cat((intuition_sim, util.cos_sim(text_embeddings, intuition_embeddings).cpu()), 0)

    out = pd.DataFrame(index=texts.index)
    out['avg_evidence_score'] = np.average(evidence_sim.numpy(), axis=1)
    out['avg_intuition_score'] = np.average(intuition_sim.numpy(), axis=1)
    out['length'] = texts.apply(lambda x: len(x.split()))
    out = length_adjustment_bin(df=out)
    out = evidence_minus_intuition_score(out, evidence_column='evidence_adj', intuition_column='intuition_adj')
    return out.drop(columns=['length_bin', 'evidence_mean', 'intuition_mean', 'evidence_adj', 'intuition_adj'])


SCORE_COLUMNS = ['length', 'avg_evidence_score', 'avg_intuition_score',
                 'evidence_z', 'intuition_z', 'evidence_minus_intuition_score']


def calculate_comment_scores(df, model, keyword_embeddings):
    """Comment scores (all rows, as in the notebook) -> *_comment columns."""
    scores = score_texts(df['processed_body'], model, keyword_embeddings)
    for col in SCORE_COLUMNS:
        df[f'{col}_comment'] = scores[col]
    return df


def calculate_post_scores(df, model, keyword_embeddings):
    """
    Post scores: posts are de-duplicated by post_id, preprocessed with the same
    pipeline as comments, length-adjusted and z-scored across posts only,
    then attached back to every row of that post -> *_post columns.
    """
    text_col = get_post_text_col(df)
    posts = df.drop_duplicates('post_id')[['post_id', text_col]].set_index('post_id')
    posts['processed_post'] = [preprocess_text(replace_urls(x))
                               for x in tqdm(posts[text_col], desc="Preprocessing posts")]

    scores = score_texts(posts['processed_post'], model, keyword_embeddings)
    df['processed_post'] = df['post_id'].map(posts['processed_post'])
    for col in SCORE_COLUMNS:
        df[f'{col}_post'] = df['post_id'].map(scores[col])
    return df


# =============================================================================
# 4. Time-aware delta ratios (only information available BEFORE each time point)
#    Same definition as CMV_MFT/cmv_moral_framing.ipynb (cell 60), which produced
#    final_dataset_3(delta_ratios_fixed).csv.
# =============================================================================
def calculate_delta_ratios(df):
    """
    - delta_ratio   (OP, post level): among the OP's posts written before this
                    post (by post_date), share in which the OP gave >= 1 delta.
    - delta_ratio_c (author, comment level): among the author's comments written
                    before this comment (by comment_date), share with is_delta == 1.
    No earlier post/comment -> 0.
    """
    work = df[['post_id', 'OP', 'post_date', 'comment_id', 'author', 'comment_date', 'is_delta']].copy()
    work['post_date'] = pd.to_numeric(work['post_date'], errors='coerce')
    work['comment_date'] = pd.to_numeric(work['comment_date'], errors='coerce')
    work['is_delta'] = (pd.to_numeric(work['is_delta'], errors='coerce').fillna(0) > 0).astype(int)

    # 1) OP: post 단위 — 해당 post에서 OP가 delta를 1개 이상 주었는지
    post_level = (
        work.groupby('post_id', as_index=False)
            .agg(OP=('OP', 'first'), post_date=('post_date', 'first'), thread_has_delta=('is_delta', 'max'))
            .sort_values(['OP', 'post_date', 'post_id'])
            .reset_index(drop=True)
    )
    grp = post_level.groupby('OP')
    post_level['op_prior_delta_cnt'] = grp['thread_has_delta'].cumsum() - post_level['thread_has_delta']
    post_level['op_prior_thread_cnt'] = grp.cumcount()
    post_level['delta_ratio'] = np.where(
        post_level['op_prior_thread_cnt'] > 0,
        post_level['op_prior_delta_cnt'] / post_level['op_prior_thread_cnt'],
        0.0,
    )

    # 2) Commenter: 댓글 단위 — 이전에 작성한 댓글들 중 delta를 받은 비율
    comment_level = (
        work[['comment_id', 'author', 'comment_date', 'is_delta']]
            .drop_duplicates('comment_id')
            .sort_values(['author', 'comment_date', 'comment_id'])
            .reset_index(drop=True)
    )
    grp = comment_level.groupby('author')
    comment_level['author_prior_delta_cnt'] = grp['is_delta'].cumsum() - comment_level['is_delta']
    comment_level['author_prior_comment_cnt'] = grp.cumcount()
    comment_level['delta_ratio_c'] = np.where(
        comment_level['author_prior_comment_cnt'] > 0,
        comment_level['author_prior_delta_cnt'] / comment_level['author_prior_comment_cnt'],
        0.0,
    )

    # 3) 원래 데이터에 붙이기
    df['delta_ratio'] = df['post_id'].map(post_level.set_index('post_id')['delta_ratio']).fillna(0.0)
    df['delta_ratio_c'] = df['comment_id'].map(comment_level.set_index('comment_id')['delta_ratio_c']).fillna(0.0)
    return df


def main():
    parser = argparse.ArgumentParser(description="Word2Vec training + evidence/intuition scores + delta ratios")
    parser.add_argument('--input', default='cleaned_dataset.csv', help='output of challenger_cleaning.py')
    parser.add_argument('--model', default='word2vec_0728.model', help='path to save/load the Word2Vec model')
    parser.add_argument('--output', default='scored_dataset.csv')
    parser.add_argument('--skip-training', action='store_true', help='load --model instead of training')
    args = parser.parse_args()

    df = pd.read_csv(args.input)

    # 2. Word2Vec
    if args.skip_training:
        w2v_model = Word2Vec.load(args.model)
    else:
        w2v_model = train_word2vec(df, args.model)

    # 3. Scores
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    model = build_sentence_model(w2v_model).to(device)

    # Keyword embeddings (mean over keywords) — shared by comments and posts
    keyword_embeddings = (torch.mean(get_embeddings(EVIDENCE_KEYWORDS, model), dim=0),
                          torch.mean(get_embeddings(INTUITION_KEYWORDS, model), dim=0))

    df = calculate_comment_scores(df, model, keyword_embeddings)
    df = calculate_post_scores(df, model, keyword_embeddings)

    # 4. Delta ratios
    df = calculate_delta_ratios(df)

    df.to_csv(args.output, index=False)
    print(f"Saved scored data ({len(df)} rows) to {args.output}")


if __name__ == '__main__':
    main()
