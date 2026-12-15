import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer
from nltk.corpus import stopwords
import re
from tqdm import tqdm

OVERALL_TOPIC_OUTPUT = 'overall_topic_data_bert.csv'
DOCUMENT_TOPIC_OUTPUT = 'document_topic_data_bert.csv'
MODEL_OUTPUT = 'bertopic_model'

print("Processing dataset..")
df = pd.read_csv('REPLACE WITH CMV TITLE FILE.csv')
print(f"Processed. There are {df.shape[0]} titles including duplicates.")

# Keep thread_id and remove duplicates based on title
titles = df[['title', 'thread_id']].drop_duplicates(subset='title').reset_index(drop=True)
print(f"After duplicate removal, there are {titles.shape[0]} titles remaining.")

raw_docs = titles['title'].tolist()
thread_ids = titles['thread_id'].tolist()

print("Beginning preprocessing to remove stopwords..")
docs = []
for doc in tqdm(raw_docs):
    doc = doc.lower()
    doc = re.sub(r'\W+', ' ', doc)
    doc = ' '.join([word for word in doc.split() if word not in ENGLISH_STOP_WORDS and word not in set(stopwords.words("english"))])
    docs.append(doc)
print("Preprocessing complete.\nBeginning topic modeling..")

embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
topic_model = BERTopic(
    embedding_model=embedding_model,
    hdbscan_model=HDBSCAN(min_cluster_size=100, min_samples=5, prediction_data=True),
    calculate_probabilities=False
)

topics, probs = topic_model.fit_transform(docs)

print("Finished fit-transform. Reducing number of topics.")
topics_reduced = topic_model.reduce_outliers(docs, topics)
topic_model.topics_ = topics_reduced

print(f"Topic modeling completed. Outputting overall data to {OVERALL_TOPIC_OUTPUT} and document-specific data to {DOCUMENT_TOPIC_OUTPUT}, and saving model to {MODEL_OUTPUT}.")
topic_model.get_topic_info().to_csv(OVERALL_TOPIC_OUTPUT, index=False)

# Merge thread_id back into document info
doc_info = topic_model.get_document_info(docs)
doc_info['thread_id'] = thread_ids
doc_info.to_csv(DOCUMENT_TOPIC_OUTPUT, index=False)

topic_model.save(MODEL_OUTPUT, save_embedding_model=True)

print("Process successful. Exiting program.")
