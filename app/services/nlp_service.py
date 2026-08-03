import os
import re
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
SENTIMENT_MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.pkl")
REVIEWS_DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data", "reviews.csv")

STOP_WORDS = set([
    "a", "an", "the", "and", "or", "but", "if", "because", "as", "until", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now", "is", "am",
    "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did"
])

class NLPService:
    def __init__(self):
        self.model = self._load_or_train_sentiment_model()

    def preprocess_text(self, text: str) -> str:
        """Text cleaning pipeline: lowercasing, punctuation removal, stopword removal, tokenization"""
        if not text:
            return ""
        # Lowercase
        text = text.lower()
        # Remove punctuation & special characters
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        # Tokenize
        tokens = text.split()
        # Remove stopwords
        cleaned_tokens = [tok for tok in tokens if tok not in STOP_WORDS and len(tok) > 1]
        return " ".join(cleaned_tokens)

    def _load_or_train_sentiment_model(self) -> Pipeline:
        if os.path.exists(SENTIMENT_MODEL_PATH):
            try:
                with open(SENTIMENT_MODEL_PATH, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass

        # Train baseline model if artifact does not exist
        return self.train_and_save_sentiment_model()

    def train_and_save_sentiment_model(self) -> Pipeline:
        reviews_file = os.path.abspath(REVIEWS_DATA_PATH)
        if os.path.exists(reviews_file):
            df = pd.read_csv(reviews_file)
            X = df['review_text'].apply(self.preprocess_text)
            y = df['sentiment']
        else:
            # Synthetic training fallback
            X = ["great excellent quality loved it", "terrible broken bad customer service", "average item normal ok"]
            y = ["positive", "negative", "neutral"]

        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000, ngram_range=(1, 2))),
            ('clf', LogisticRegression(C=1.0, max_iter=200, class_weight='balanced'))
        ])
        pipeline.fit(X, y)

        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(SENTIMENT_MODEL_PATH, "wb") as f:
            pickle.dump(pipeline, f)

        return pipeline

    def analyze_sentiment(self, text: str) -> dict:
        if not text or not text.strip():
            return {
                "text": text,
                "sentiment": "neutral",
                "confidence": 0.5,
                "probabilities": {"positive": 0.33, "negative": 0.33, "neutral": 0.34}
            }

        cleaned = self.preprocess_text(text)
        
        # Simple lexicon booster for extreme cases
        pos_keywords = {"great", "awesome", "excellent", "love", "fantastic", "amazing", "good", "nice", "perfect"}
        neg_keywords = {"terrible", "worst", "bad", "damaged", "broken", "disappointed", "hate", "unhappy", "poor"}
        
        words = set(cleaned.split())
        pos_count = len(words.intersection(pos_keywords))
        neg_count = len(words.intersection(neg_keywords))

        try:
            probs = self.model.predict_proba([cleaned])[0]
            classes = list(self.model.classes_)
            prob_dict = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
            
            # Ensure all 3 labels exist in prob_dict
            for label in ["positive", "negative", "neutral"]:
                if label not in prob_dict:
                    prob_dict[label] = 0.0

            if pos_count > neg_count and pos_count >= 1:
                prob_dict["positive"] = min(1.0, prob_dict.get("positive", 0.5) + 0.25)
            elif neg_count > pos_count and neg_count >= 1:
                prob_dict["negative"] = min(1.0, prob_dict.get("negative", 0.5) + 0.25)

            # Re-normalize
            total = sum(prob_dict.values())
            prob_dict = {k: round(v / total, 4) for k, v in prob_dict.items()}

            top_sentiment = max(prob_dict, key=prob_dict.get)
            confidence = prob_dict[top_sentiment]

        except Exception:
            top_sentiment = "neutral"
            confidence = 0.5
            prob_dict = {"positive": 0.33, "negative": 0.33, "neutral": 0.34}

        return {
            "text": text,
            "sentiment": top_sentiment,
            "confidence": confidence,
            "probabilities": prob_dict
        }
