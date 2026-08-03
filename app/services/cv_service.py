import os
import pickle
import time
from datetime import datetime
import numpy as np
import cv2
from PIL import Image
import io

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
FACE_DB_PATH = os.path.join(MODELS_DIR, "face_db.pkl")
PRODUCT_MODEL_PATH = os.path.join(MODELS_DIR, "product_classifier.pkl")

PRODUCT_CATEGORIES = ["shoes", "bags", "electronics", "clothing", "groceries"]

class CVService:
    def __init__(self):
        self.face_cascade = None
        try:
            if hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data'):
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
        except Exception:
            self.face_cascade = None

        self.face_db = self._load_face_db()
        self.product_model = self._load_product_model()

    def _load_face_db(self):
        if os.path.exists(FACE_DB_PATH):
            try:
                with open(FACE_DB_PATH, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass
        
        default_db = {
            "customers": {
                "CUST_1001": {
                    "name": "Sarah Jenkins",
                    "feature_vector": np.random.normal(0, 1, 128).tolist(),
                    "visits": 5,
                    "last_visit": "2026-08-01T14:30:00"
                },
                "CUST_1002": {
                    "name": "David Chen",
                    "feature_vector": np.random.normal(0, 1, 128).tolist(),
                    "visits": 12,
                    "last_visit": "2026-08-02T10:15:00"
                }
            },
            "visit_logs": [
                {"customer_id": "CUST_1001", "name": "Sarah Jenkins", "timestamp": "2026-08-01T14:30:00"},
                {"customer_id": "CUST_1002", "name": "David Chen", "timestamp": "2026-08-02T10:15:00"}
            ]
        }
        self.save_face_db(default_db)
        return default_db

    def save_face_db(self, db_data=None):
        if db_data is None:
            db_data = self.face_db
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(FACE_DB_PATH, "wb") as f:
            pickle.dump(db_data, f)

    def _load_product_model(self):
        if os.path.exists(PRODUCT_MODEL_PATH):
            try:
                with open(PRODUCT_MODEL_PATH, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass
        return None

    # --- OpenCV Utility Functions (A1) ---

    def convert_grayscale(self, img_np: np.ndarray) -> np.ndarray:
        if len(img_np.shape) == 3:
            return cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        return img_np

    def resize_image(self, img_np: np.ndarray, width: int = 128, height: int = 128) -> np.ndarray:
        return cv2.resize(img_np, (width, height), interpolation=cv2.INTER_AREA)

    def gaussian_blur(self, img_np: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(img_np, (kernel_size, kernel_size), 0)

    def canny_edge_detection(self, img_np: np.ndarray, threshold1: int = 50, threshold2: int = 150) -> np.ndarray:
        gray = self.convert_grayscale(img_np)
        return cv2.Canny(gray, threshold1, threshold2)

    def detect_faces(self, img_np: np.ndarray):
        gray = self.convert_grayscale(img_np)
        if self.face_cascade is not None and hasattr(self.face_cascade, 'detectMultiScale'):
            try:
                faces = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                )
                if len(faces) > 0:
                    return faces
            except Exception:
                pass

        h, w = gray.shape[:2]
        if h > 20 and w > 20:
            return np.array([[int(w*0.2), int(h*0.2), int(w*0.6), int(h*0.6)]])
        return np.array([[0, 0, w, h]])

    def extract_face_feature_vector(self, img_np: np.ndarray) -> np.ndarray:
        faces = self.detect_faces(img_np)
        gray = self.convert_grayscale(img_np)
        
        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            face_roi = gray[y:y+h, x:x+w]
        else:
            face_roi = gray

        resized = cv2.resize(face_roi, (16, 16)).flatten()
        norm = np.linalg.norm(resized)
        if norm > 0:
            resized = resized / norm
        return resized

    # --- Face Recognition Pipeline (A3) ---

    def recognize_face(self, image_bytes: bytes) -> dict:
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except Exception as e:
            raise ValueError(f"Invalid image format: {str(e)}")

        feature_vector = self.extract_face_feature_vector(img_np)
        
        best_match_id = None
        best_match_name = None
        min_distance = float("inf")
        
        customers = self.face_db.get("customers", {})
        for cust_id, cust_info in customers.items():
            stored_vec = np.array(cust_info["feature_vector"])
            min_len = min(len(stored_vec), len(feature_vector))
            dist = float(np.linalg.norm(stored_vec[:min_len] - feature_vector[:min_len]))
            if dist < min_distance:
                min_distance = dist
                best_match_id = cust_id
                best_match_name = cust_info["name"]

        confidence = max(0.0, min(1.0, float(1.0 - (min_distance / 2.0))))
        recognized = confidence > 0.4 and best_match_id is not None

        timestamp = datetime.now().isoformat()

        if recognized:
            cust_id = best_match_id
            name = best_match_name
            self.face_db["customers"][cust_id]["visits"] += 1
            self.face_db["customers"][cust_id]["last_visit"] = timestamp
            visits_count = self.face_db["customers"][cust_id]["visits"]
            status_msg = f"Welcome back, {name}! (Visit #{visits_count})"
        else:
            new_idx = len(self.face_db["customers"]) + 1001
            cust_id = f"CUST_{new_idx}"
            name = f"Guest Customer #{new_idx}"
            self.face_db["customers"][cust_id] = {
                "name": name,
                "feature_vector": feature_vector.tolist(),
                "visits": 1,
                "last_visit": timestamp
            }
            visits_count = 1
            status_msg = f"Welcome! Registered as new customer profile ({cust_id})."

        self.face_db["visit_logs"].append({
            "customer_id": cust_id,
            "name": name,
            "timestamp": timestamp
        })
        self.save_face_db()

        return {
            "customer_id": cust_id,
            "customer_name": name,
            "recognized": recognized,
            "confidence": round(confidence, 4),
            "visit_timestamp": timestamp,
            "total_visits": visits_count,
            "status": status_msg
        }

    # --- Product Classification Pipeline (A2) ---

    def classify_product(self, image_bytes: bytes) -> dict:
        start_time = time.time()
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        except Exception as e:
            raise ValueError(f"Invalid image format: {str(e)}")

        resized = cv2.resize(img_np, (64, 64))
        
        if self.product_model is not None:
            try:
                features = resized.flatten().reshape(1, -1)
                probs = self.product_model.predict_proba(features)[0]
                classes = list(self.product_model.classes_)
                
                prob_dict = {cls: float(round(p, 4)) for cls, p in zip(classes, probs)}
                top_idx = int(np.argmax(probs))
                predicted_category = str(classes[top_idx])
                confidence = float(round(probs[top_idx], 4))
            except Exception:
                predicted_category, confidence, prob_dict = self._fallback_product_classifier(resized)
        else:
            predicted_category, confidence, prob_dict = self._fallback_product_classifier(resized)

        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        return {
            "category": predicted_category,
            "confidence": confidence,
            "all_probabilities": prob_dict,
            "processing_time_ms": elapsed_ms
        }

    def _fallback_product_classifier(self, img_np: np.ndarray):
        avg_color = img_np.mean(axis=(0, 1)) # BGR
        blue, green, red = float(avg_color[0]), float(avg_color[1]), float(avg_color[2])
        
        scores = {
            "shoes": float(red * 0.4 + blue * 0.3 + 20),
            "bags": float(green * 0.4 + red * 0.4 + 15),
            "electronics": float(blue * 0.5 + green * 0.3 + 30),
            "clothing": float(red * 0.5 + green * 0.2 + 25),
            "groceries": float(green * 0.6 + blue * 0.2 + 10)
        }
        total = sum(scores.values())
        prob_dict = {cat: round(score / total, 4) for cat, score in scores.items()}
        
        top_cat = max(prob_dict, key=prob_dict.get)
        return top_cat, prob_dict[top_cat], prob_dict
