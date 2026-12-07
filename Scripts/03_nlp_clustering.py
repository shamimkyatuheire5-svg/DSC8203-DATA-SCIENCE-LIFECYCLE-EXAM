"""
DSC8203 Data Science Lifecycle
Script 3: NLP Text Preprocessing, K-Means Clustering, and Integration
"""

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SEED = 42
np.random.seed(SEED)
ACCESS_PREFIX = "B40082_A12345"

def run_nlp():
    print("--- 1. Loading Text Data ---")
    text_df = pd.read_csv(f"../data/{ACCESS_PREFIX}_text.csv")

    print("--- 2. Text Preprocessing (Keeping Negations) ---")
    negations = {"no", "not", "nor", "never", "cannot", "without"}
    custom_stopwords = list(ENGLISH_STOP_WORDS - negations)

    def preprocess_text(doc):
        doc = str(doc).lower()
        doc = re.sub(r"[^a-z\s]", " ", doc)
        tokens = [w for w in doc.split() if w not in custom_stopwords and len(w) > 1]
        return " ".join(tokens)

    text_df["clean_text"] = text_df["text_document"].apply(preprocess_text)

    print("--- 3. TF-IDF & K-Means Clustering ---")
    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=2)
    X_tfidf = vectorizer.fit_transform(text_df["clean_text"])

    # Determine optimal K using Silhouette Score
    sil_scores = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(X_tfidf)
        sil_scores[k] = silhouette_score(X_tfidf, labels)
    print(f"Silhouette Scores: { {k: round(v, 3) for k, v in sil_scores.items()} }")

    best_k = max(sil_scores, key=sil_scores.get)
    kmeans = KMeans(n_clusters=best_k, random_state=SEED, n_init=10)
    text_df["theme_cluster"] = kmeans.fit_predict(X_tfidf)

    terms = vectorizer.get_feature_names_out()
    print("\nTop Terms per Cluster:")
    for i in range(best_k):
        top_idx = kmeans.cluster_centers_[i].argsort()[-6:][::-1]
        print(f"Cluster {i}: {[terms[idx] for idx in top_idx]}")

    print("\n--- 4. Direct Integration (Regional NLP Signal) ---")
    # Extracting a 'financial pressure' signal from the text
    text_df["is_financial"] = text_df["clean_text"].str.contains("fee|fund|money|expensive|cost|poverty").astype(int)
    region_nlp = text_df.groupby("region")["is_financial"].mean().reset_index().rename(columns={"is_financial": "regional_cost_pressure"})
    
    print("Regional Cost Pressure Extracted:")
    print(region_nlp)
    
    # Save the integrated feature for Part B (Optional: can be merged directly in the notebook)
    region_nlp.to_csv(f"../data/{ACCESS_PREFIX}_nlp_features.csv", index=False)

if __name__ == "__main__":
    run_nlp()