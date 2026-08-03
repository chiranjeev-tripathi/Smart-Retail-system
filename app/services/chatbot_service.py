import os
import json
import random
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
CHATBOT_MODEL_PATH = os.path.join(MODELS_DIR, "chatbot_model.pkl")
INTENTS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "data", "intents.json")

class ChatbotService:
    def __init__(self):
        self.intents = self._load_intents()
        self.model = self._load_or_train_chatbot_model()

    def _load_intents(self) -> dict:
        intents_file = os.path.abspath(INTENTS_PATH)
        if os.path.exists(intents_file):
            try:
                with open(intents_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"intents": []}

    def _clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        return text.strip()

    def _load_or_train_chatbot_model(self) -> Pipeline:
        if os.path.exists(CHATBOT_MODEL_PATH):
            try:
                with open(CHATBOT_MODEL_PATH, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass

        return self.train_and_save_chatbot_model()

    def train_and_save_chatbot_model(self) -> Pipeline:
        X = []
        y = []
        for intent in self.intents.get("intents", []):
            tag = intent["tag"]
            for pattern in intent["patterns"]:
                X.append(self._clean_text(pattern))
                y.append(tag)

        if len(X) == 0:
            X = ["hello", "bye", "hours"]
            y = ["greeting", "goodbye", "store_hours"]

        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
            ('clf', LogisticRegression(C=1.0, max_iter=200))
        ])
        pipeline.fit(X, y)

        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(CHATBOT_MODEL_PATH, "wb") as f:
            pickle.dump(pipeline, f)

        return pipeline

    def _match_rule_based(self, cleaned_msg: str):
        best_intent = None
        highest_score = 0.0

        msg_words = set(cleaned_msg.split())

        for intent in self.intents.get("intents", []):
            for pattern in intent["patterns"]:
                clean_p = self._clean_text(pattern)
                
                # Exact match check
                if cleaned_msg == clean_p:
                    return intent, 1.0
                
                # Substring match
                if clean_p in cleaned_msg or cleaned_msg in clean_p:
                    score = len(clean_p) / max(len(cleaned_msg), 1)
                    if score > highest_score:
                        highest_score = min(0.95, score)
                        best_intent = intent
                
                # Word overlap score
                p_words = set(clean_p.split())
                if p_words:
                    overlap = len(msg_words.intersection(p_words)) / len(p_words)
                    if overlap > highest_score and overlap > 0.6:
                        highest_score = float(overlap * 0.9)
                        best_intent = intent

        if best_intent and highest_score >= 0.5:
            return best_intent, round(highest_score, 4)

        return None, 0.0

    def get_response(self, message: str) -> dict:
        if not message or not message.strip():
            return {
                "user_message": message,
                "intent": "empty_query",
                "reply": "I'm listening! Please type a question about our retail services, products, or store policies.",
                "confidence": 1.0,
                "source": "rule-based"
            }

        cleaned = self._clean_text(message)

        # Step 1: Rule-based matching
        matched_intent, rule_confidence = self._match_rule_based(cleaned)
        if matched_intent:
            reply = random.choice(matched_intent["responses"])
            return {
                "user_message": message,
                "intent": matched_intent["tag"],
                "reply": reply,
                "confidence": rule_confidence,
                "source": "rule-based"
            }

        # Step 2: ML Fallback classifier
        try:
            probs = self.model.predict_proba([cleaned])[0]
            top_idx = int(probs.argmax())
            ml_intent_tag = self.model.classes_[top_idx]
            ml_confidence = round(float(probs[top_idx]), 4)

            if ml_confidence >= 0.25:
                for intent in self.intents.get("intents", []):
                    if intent["tag"] == ml_intent_tag:
                        reply = random.choice(intent["responses"])
                        return {
                            "user_message": message,
                            "intent": ml_intent_tag,
                            "reply": reply,
                            "confidence": ml_confidence,
                            "source": "ml-classifier"
                        }
        except Exception:
            pass

        # Step 3: Generic polite fallback
        fallback_replies = [
            "I'm sorry, I didn't quite understand your request. You can ask about store hours, return policies, shipping, or order tracking!",
            "Thank you for contacting Smart Retail Support. Could you please rephrase your question?",
            "I am still learning! For urgent inquiries, please contact our support desk at support@smartretail.ai."
        ]

        return {
            "user_message": message,
            "intent": "unknown_fallback",
            "reply": random.choice(fallback_replies),
            "confidence": 0.0,
            "source": "fallback"
        }
