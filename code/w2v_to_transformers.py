import os
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Pooling
from typing import List


# 🧱 1. Custom Word2Vec Embedding 모듈 정의
class WordEmbeddings(nn.Module):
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

        # 토큰 인덱스 변환 및 최대 길이 계산
        for sentence in sentences:
            tokens = sentence.strip().split()
            indices = [self.word2idx.get(token, 0) for token in tokens]
            batch_indices.append(indices)
            if len(indices) > max_len:
                max_len = len(indices)

        # 패딩
        padded_indices = []
        attention_masks = []
        for indices in batch_indices:
            pad_len = max_len - len(indices)
            padded = indices + [0] * pad_len
            mask = [1] * len(indices) + [0] * pad_len
            padded_indices.append(padded)
            attention_masks.append(mask)

        indices_tensor = torch.tensor(padded_indices, dtype=torch.long)  # (batch, max_len)
        emb = self.embedding(indices_tensor)           # (batch, max_len, dim)
        features['token_embeddings'] = emb
        features['attention_mask'] = torch.tensor(attention_masks)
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

# 3. WordEmbeddings 모듈 생성
# model_path = 'word2vec_0712.model'
# w2v_model = Word2Vec.load(model_path)
# word_vectors = w2v_model.wv
# word_embedding_model = WordEmbeddings(word_vectors)

# # 4. Pooling 구성
# pooling_model = Pooling(word_embedding_model.get_word_embedding_dimension(), pooling_mode_mean_tokens=True)

# # 5. SentenceTransformer 모델 통합
# model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

# # 6. 저장
# model.save("./sentence_transformer_0728")

# 경로 예시
embedding_path = "sentence_transformer_0728/0_WordEmbeddings"
pooling_path = "sentence_transformer_0728/1_Pooling"


device = 'mps' if torch.cuda.is_available() else 'cpu'
# 1. WordEmbedding 로드
embedding_model = WordEmbeddings()
embedding_model.load(embedding_path)

# 2. Pooling 모듈 로드
pooling_model = Pooling.load(pooling_path)

# 3. SentenceTransformer 수동 조립
model = SentenceTransformer(modules=[embedding_model, pooling_model])
