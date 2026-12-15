from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary
from bertopic import BERTopic
from nltk.corpus import stopwords
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm import tqdm
import pandas as pd

def compute_coherence(docs, topic_model):
    # Tokenize
    tokenized_docs = [doc.split() for doc in docs]
    dictionary = Dictionary(tokenized_docs)

    # Extract top words for each topic
    topics = topic_model.get_topic_info()
    topic_words = []
    for topic_id in topics['Topic']:
        if topic_id == -1:
            continue
        words = [word for word, _ in topic_model.get_topic(topic_id)]
        topic_words.append(words)

    # Build coherence model
    coherence_model = CoherenceModel(
        topics=topic_words,
        texts=tokenized_docs,
        dictionary=dictionary,
        coherence='c_v'
    )
    return coherence_model.get_coherence()


if __name__ == "__main__":
    import pandas as pd
    from bertopic import BERTopic

    print("Processing dataset..")
    df = pd.read_csv('REPLACE WITH CMV TITLE DATASET.csv')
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

    # Load BERTopic model
    topic_model = BERTopic.load("bertopic_model")

    coherence_score = compute_coherence(docs, topic_model)
    print(f"Coherence Score: {coherence_score:.4f}")

