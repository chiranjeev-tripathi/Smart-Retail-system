import pytest
import io
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

def create_dummy_image_bytes(format="JPEG", size=(100, 100), color=(128, 128, 128)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color)
    img.save(buf, format=format)
    return buf.getvalue()

# --- 1. /health Endpoint ---
def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "models_loaded" in data

# --- 2. /recognize-face Endpoint ---
def test_recognize_face_happy_path(client):
    img_bytes = create_dummy_image_bytes()
    files = {"file": ("test_face.jpg", img_bytes, "image/jpeg")}
    response = client.post("/recognize-face", files=files)
    assert response.status_code == 200
    data = response.json()
    assert "customer_id" in data
    assert "status" in data
    assert "confidence" in data
    assert isinstance(data["recognized"], bool)

def test_recognize_face_invalid_file_type(client):
    files = {"file": ("document.txt", b"Hello world text", "text/plain")}
    response = client.post("/recognize-face", files=files)
    assert response.status_code == 400
    assert "must be a valid image" in response.json()["detail"]

# --- 3. /classify-product Endpoint ---
def test_classify_product_happy_path(client):
    img_bytes = create_dummy_image_bytes(color=(200, 50, 50))
    files = {"file": ("shoe.jpg", img_bytes, "image/jpeg")}
    response = client.post("/classify-product", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["category"] in ["shoes", "bags", "electronics", "clothing", "groceries"]
    assert 0.0 <= data["confidence"] <= 1.0
    assert "all_probabilities" in data
    assert "processing_time_ms" in data

def test_classify_product_empty_file(client):
    files = {"file": ("empty.png", b"", "image/png")}
    response = client.post("/classify-product", files=files)
    assert response.status_code == 400
    assert "Uploaded file is empty" in response.json()["detail"]

# --- 4. /analyze-sentiment Endpoint ---
def test_analyze_sentiment_positive_happy_path(client):
    payload = {"text": "The quality of these shoes is fantastic! Super fast delivery."}
    response = client.post("/analyze-sentiment", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "positive"
    assert data["confidence"] > 0.0
    assert "probabilities" in data

def test_analyze_sentiment_negative_happy_path(client):
    payload = {"text": "Terrible customer service and broken product upon arrival."}
    response = client.post("/analyze-sentiment", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "negative"

def test_analyze_sentiment_empty_payload_error(client):
    payload = {"text": "   "}
    response = client.post("/analyze-sentiment", json=payload)
    assert response.status_code == 400
    assert "must not be empty" in response.json()["detail"]

# --- 5. /chatbot Endpoint ---
def test_chatbot_faq_happy_path(client):
    payload = {"message": "What are your store hours?"}
    response = client.post("/chatbot", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "store_hours"
    assert "open" in data["reply"].lower() or "hours" in data["reply"].lower()
    assert data["source"] in ["rule-based", "ml-classifier"]

def test_chatbot_unknown_query_fallback(client):
    payload = {"message": "xyz987 quantum mechanics astrophysical galaxy"}
    response = client.post("/chatbot", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert data["confidence"] >= 0.0

def test_chatbot_empty_message_error(client):
    payload = {"message": ""}
    response = client.post("/chatbot", json=payload)
    assert response.status_code == 400
    assert "must not be empty" in response.json()["detail"]

# --- 6. /dashboard/stats Endpoint ---
def test_dashboard_stats_happy_path(client):
    response = client.get("/dashboard/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_visits" in data
    assert "unique_customers" in data
    assert "sentiment_distribution" in data
    assert "product_classification_counts" in data
    assert "recent_visits" in data
    assert isinstance(data["recent_visits"], list)

def test_dashboard_stats_invalid_api_key(client):
    headers = {"X-API-Key": "wrong-key-value"}
    response = client.get("/dashboard/stats", headers=headers)
    assert response.status_code == 401
    assert "Invalid API Key" in response.json()["detail"]
