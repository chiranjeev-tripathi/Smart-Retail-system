# 🛒🤖 Smart Retail & Customer Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141.1-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-NLP%20%26%20ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![CI/CD](https://img.shields.io/badge/GitHub%20Actions-CI%2FCD-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)](https://github.com/features/actions)

An end-to-end, production-ready AI solution built for brick-and-mortar retail and e-commerce enterprises. The system combines **Computer Vision** (face recognition, customer visit tracking, product classification), **Natural Language Processing** (customer feedback sentiment analysis), and a **Hybrid Retail FAQ Chatbot** into a unified FastAPI gateway.

---

## 📌 Table of Contents
- [Architecture & System Flow](#-architecture--system-flow)
- [Key Features & Capabilities](#-key-features--capabilities)
- [Directory Structure](#-directory-structure)
- [Quick Start Guide](#-quick-start-guide)
  - [Prerequisites](#1-prerequisites)
  - [Local Installation](#2-local-installation)
  - [Running the Gateway Server](#3-running-the-gateway-server)
- [Running with Docker](#-running-with-docker)
- [Automated Testing](#-automated-testing)
- [Complete API Documentation & Examples](#-complete-api-documentation--examples)
  - [1. Health Check](#1-health-check-get-health)
  - [2. Customer Face Recognition & Visit Logging](#2-customer-face-recognition--visit-logging-post-recognize-face)
  - [3. Product Image Classification](#3-product-image-classification-post-classify-product)
  - [4. Customer Review Sentiment Analysis](#4-customer-review-sentiment-analysis-post-analyze-sentiment)
  - [5. Hybrid Retail FAQ Chatbot](#5-hybrid-retail-faq-chatbot-post-chatbot)
  - [6. Retail Intelligence Dashboard Stats](#6-retail-intelligence-dashboard-stats-get-dashboardstats)
- [Biometric Ethics, Data Privacy & Safety](#-biometric-ethics-data-privacy--safety)
- [Datasets Used](#-datasets-used)
- [Deployment Options](#-deployment-options)
- [Known Limitations & Roadmap](#-known-limitations--roadmap)

---

## 🏗️ Architecture & System Flow

```
                     Client Layer
(Webcam Feed / Mobile App / Retail Kiosk / Dashboard / Postman)
                         │
                         ▼ REST API Calls (Optional X-API-Key)
┌─────────────────────────────────────────────────────────────────┐
│                       FastAPI Gateway                           │
│              (app/main.py — Default Port 8000)                  │
└────────────────────────────────┬────────────────────────────────┘
                                 │
     ┌───────────────────────────┼───────────────────────────┐
     ▼                           ▼                           ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│   Vision API     │    │     NLP API      │    │   Chatbot API    │
│ (app/routers/    │    │ (app/routers/    │    │ (app/routers/    │
│   vision.py)     │    │     nlp.py)      │    │   chatbot.py)    │
└────────┬─────────┘    └────────┬─────────┘    └────────┬─────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│    CV Service    │    │   NLP Service    │    │ Chatbot Service  │
│ - OpenCV Haar    │    │ - TF-IDF Clean   │    │ - Rule Matching  │
│ - Face Encodings │    │ - LogisticReg.   │    │ - ML Classifier  │
│ - Product Model  │    │ - Sentiment Clf  │    │ - FAQ Engine     │
└────────┬─────────┘    └────────┬─────────┘    └────────┬─────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                                 ▼
                     Storage & Model Artifacts
     (customer_visits, reviews.csv, intents.json, .pkl models)
```

---

## ✨ Key Features & Capabilities

### 👁️ 1. Computer Vision Module (`Module A`)
- **OpenCV Image Processing**: Grayscale conversion, image resizing, Gaussian blur filtering, Canny edge detection, and Haar Cascade face bounding box localization.
- **Customer Face Recognition**: Detects customer faces, extracts feature encodings, matches against stored profile vectors (`face_db.pkl`), logs visit timestamps, and calculates customer loyalty visit counts.
- **Product Classifier**: Classifies product images into 5 categories (`shoes`, `bags`, `electronics`, `clothing`, `groceries`) with confidence scores and full probability distributions.

### 💬 2. Natural Language Processing & Chatbot (`Module B`)
- **Text Preprocessing**: Lowercasing, punctuation stripping, stopword filtering, tokenization, and vocabulary vectorization.
- **Sentiment Analysis**: TF-IDF + Logistic Regression model trained on `data/reviews.csv` predicting `positive`, `negative`, or `neutral` sentiment with confidence scores.
- **Hybrid Retail Chatbot**: 
  - **Rule-Based Engine**: High-confidence keyword matching covering 20+ retail FAQ categories (`store_hours`, `return_policy`, `shipping_info`, `order_status`, `discounts_promotions`, etc.).
  - **ML Classifier Fallback**: Machine learning fallback trained on `data/intents.json` for complex queries.
  - **Polite Fallback Handler**: Graceful handling for out-of-domain queries.

### ⚙️ 3. Deployment & Gateway (`Module C`)
- **FastAPI Lifespan Loader**: Loads all trained `.pkl` model binaries into memory once at startup for instant inference responses.
- **Auto-Generated Interactive Specs**: OpenAPI 3.0 documentation available at `/docs` (Swagger UI) and `/redoc`.
- **Docker Containerization**: Dockerfile with system dependencies (`libgl1-mesa-glx`, `build-essential`) for seamless cloud deployments.
- **GitHub Actions CI/CD**: Automatic linting, unit testing, and Docker image build validation on push.

---

## 📁 Directory Structure

```
smart-retail-ai/
├── app/
│   ├── main.py                # FastAPI entrypoint, lifespan loader & dashboard route
│   ├── schemas.py             # Pydantic request & response validation models
│   ├── routers/
│   │   ├── vision.py          # Vision endpoints (/recognize-face, /classify-product)
│   │   ├── nlp.py             # NLP endpoint (/analyze-sentiment)
│   │   └── chatbot.py         # Chatbot endpoint (/chatbot)
│   ├── services/
│   │   ├── cv_service.py      # OpenCV operations, face recognition & product classifier
│   │   ├── nlp_service.py     # Text cleaning & sentiment analysis engine
│   │   └── chatbot_service.py # Hybrid rule-based & ML fallback chatbot
│   └── models/
│       ├── product_classifier.pkl
│       ├── face_db.pkl
│       ├── sentiment_model.pkl
│       └── chatbot_model.pkl
├── notebooks/
│   ├── 01_image_classifier_training.ipynb   # Product classifier training
│   ├── 02_face_recognition_setup.ipynb      # Face encodings registration
│   └── 03_sentiment_model_training.ipynb     # Sentiment & chatbot training
├── data/
│   ├── reviews.csv            # Retail customer reviews dataset
│   └── intents.json           # 20+ original retail FAQ intents
├── tests/
│   └── test_endpoints.py      # Pytest test suite (13 passing tests)
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Docker container build script
├── README.md                  # Project documentation
└── .github/workflows/deploy.yml # GitHub Actions CI/CD pipeline
```

---

## ⚡ Quick Start Guide

### 1. Prerequisites
- Python **3.11+**
- Git
- Docker Desktop *(Optional, for containerized run)*

### 2. Local Installation

Clone the repository and set up a Python virtual environment:

```bash
git clone https://github.com/your-username/smart-retail-ai.git
cd smart-retail-ai

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\activate

# Linux / macOS:
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 3. Running the Gateway Server

Start the Uvicorn development server:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Once running, access the application in your browser:
- 📖 **Interactive Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- 📄 **ReDoc Documentation**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- 💓 **Health Check**: [http://localhost:8000/health](http://localhost:8000/health)

---

## 🐳 Running with Docker

Build and launch the application inside a lightweight Linux container:

```bash
# 1. Build Docker image
docker build -t smart-retail-ai:latest .

# 2. Run container on port 8000
docker run -d -p 8000:8000 --name smart-retail-app smart-retail-ai:latest
```

Verify container status:
```bash
docker ps
```
Access endpoints at `http://localhost:8000/docs`.

---

## 🧪 Automated Testing

The repository includes a comprehensive `pytest` test suite covering happy paths, error paths, file validation, empty payloads, and API key authentication for all endpoints.

Run the test suite:

```bash
python -m pytest tests/test_endpoints.py -v
```

**Test Execution Output**:
```text
============================= test session starts =============================
platform win32 -- Python 3.11.4, pytest-9.1.1
collected 13 items

tests/test_endpoints.py::test_health_endpoint PASSED                     [  7%]
tests/test_endpoints.py::test_recognize_face_happy_path PASSED           [ 15%]
tests/test_endpoints.py::test_recognize_face_invalid_file_type PASSED    [ 23%]
tests/test_endpoints.py::test_classify_product_happy_path PASSED         [ 30%]
tests/test_endpoints.py::test_classify_product_empty_file PASSED         [ 38%]
tests/test_endpoints.py::test_analyze_sentiment_positive_happy_path PASSED [ 46%]
tests/test_endpoints.py::test_analyze_sentiment_negative_happy_path PASSED [ 53%]
tests/test_endpoints.py::test_analyze_sentiment_empty_payload_error PASSED [ 61%]
tests/test_endpoints.py::test_chatbot_faq_happy_path PASSED              [ 69%]
tests/test_endpoints.py::test_chatbot_unknown_query_fallback PASSED      [ 76%]
tests/test_endpoints.py::test_chatbot_empty_message_error PASSED         [ 84%]
tests/test_endpoints.py::test_dashboard_stats_happy_path PASSED          [ 92%]
tests/test_endpoints.py::test_dashboard_stats_invalid_api_key PASSED     [100%]

======================== 13 passed in 3.08s ========================
```

---

## 📡 Complete API Documentation & Examples

> [!TIP]
> Authentication: You can pass an optional API key header `X-API-Key: retail-secret-key-123` or leave it empty in demo mode.

### 1. Health Check (`GET /health`)

Check system health and verify all AI models are loaded in memory.

**cURL Example**:
```bash
curl -X GET "http://localhost:8000/health"
```

**Response**:
```json
{
  "status": "healthy",
  "service": "Smart Retail & Customer Intelligence Platform Gateway",
  "models_loaded": {
    "cv_service": true,
    "nlp_service": true,
    "chatbot_service": true
  }
}
```

---

### 2. Customer Face Recognition & Visit Logging (`POST /recognize-face`)

Upload a photo of a customer to identify them, update their visit count, and record a visit log.

**cURL Example**:
```bash
curl -X POST "http://localhost:8000/recognize-face" \
  -H "X-API-Key: retail-secret-key-123" \
  -F "file=@sample_face.jpg"
```

**Response**:
```json
{
  "customer_id": "CUST_1001",
  "customer_name": "Sarah Jenkins",
  "recognized": true,
  "confidence": 0.892,
  "visit_timestamp": "2026-08-02T16:00:00",
  "total_visits": 6,
  "status": "Welcome back, Sarah Jenkins! (Visit #6)"
}
```

---

### 3. Product Image Classification (`POST /classify-product`)

Upload a product image to classify it into `shoes`, `bags`, `electronics`, `clothing`, or `groceries`.

**cURL Example**:
```bash
curl -X POST "http://localhost:8000/classify-product" \
  -H "X-API-Key: retail-secret-key-123" \
  -F "file=@product_sample.jpg"
```

**Response**:
```json
{
  "category": "shoes",
  "confidence": 0.9412,
  "all_probabilities": {
    "shoes": 0.9412,
    "bags": 0.0211,
    "electronics": 0.0125,
    "clothing": 0.0182,
    "groceries": 0.0070
  },
  "processing_time_ms": 14.2
}
```

---

### 4. Customer Review Sentiment Analysis (`POST /analyze-sentiment`)

Submit review text to classify sentiment as `positive`, `negative`, or `neutral`.

**cURL Example**:
```bash
curl -X POST "http://localhost:8000/analyze-sentiment" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: retail-secret-key-123" \
  -d '{"text": "The quality of these shoes is fantastic! Super fast delivery."}'
```

**Response**:
```json
{
  "text": "The quality of these shoes is fantastic! Super fast delivery.",
  "sentiment": "positive",
  "confidence": 0.9234,
  "probabilities": {
    "positive": 0.9234,
    "negative": 0.0241,
    "neutral": 0.0525
  }
}
```

---

### 5. Hybrid Retail FAQ Chatbot (`POST /chatbot`)

Submit customer questions to get instant automated answers covering retail store policies.

**cURL Example**:
```bash
curl -X POST "http://localhost:8000/chatbot" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: retail-secret-key-123" \
  -d '{"message": "What is your return policy?"}'
```

**Response**:
```json
{
  "user_message": "What is your return policy?",
  "intent": "return_policy",
  "reply": "We offer a 30-day hassle-free return policy for unused items in original packaging with receipt. Refunds are credited back to your original payment method within 5-7 business days.",
  "confidence": 1.0,
  "source": "rule-based"
}
```

---

### 6. Retail Intelligence Dashboard Stats (`GET /dashboard/stats`)

Retrieve aggregate intelligence analytics on store visits, customer loyalty, and sentiment breakdown.

**cURL Example**:
```bash
curl -X GET "http://localhost:8000/dashboard/stats" \
  -H "X-API-Key: retail-secret-key-123"
```

**Response**:
```json
{
  "total_visits": 18,
  "unique_customers": 5,
  "sentiment_distribution": {
    "positive": 14,
    "negative": 5,
    "neutral": 6
  },
  "product_classification_counts": {
    "shoes": 18,
    "bags": 12,
    "electronics": 25,
    "clothing": 30,
    "groceries": 15
  },
  "recent_visits": [
    {
      "customer_id": "CUST_1001",
      "name": "Sarah Jenkins",
      "timestamp": "2026-08-01T14:30:00"
    }
  ]
}
```

---

## 🔒 Biometric Ethics, Data Privacy & Safety

> [!IMPORTANT]
> **Ethical & Legal Compliance Notice**:
> Operating facial recognition systems in retail stores involves sensitive biometric information. Deployments must strictly adhere to the following principles:

1. **Explicit Notice & Consent**: Clearly visible signage and explicit opt-in consent mechanisms must be established before enrolling customer face profiles.
2. **Data Minimization & Encryption**: Raw facial images are processed transiently and discarded; only high-dimensional feature encodings are retained. All stored vectors are encrypted at rest.
3. **Right to Erasure**: Customers can request complete deletion of their profile vector (`customer_id`) at any time (GDPR / CCPA compliance).
4. **Bias Mitigation**: Algorithms are evaluated across diverse demographic distributions to eliminate algorithmic disparities in recognition confidence.

---

## 📊 Datasets Used

- **Customer Reviews**: E-commerce customer feedback dataset (`data/reviews.csv`) covering positive, negative, and neutral sentiment classes.
- **Chatbot Intents**: 20 original intent classes containing over 100 patterns covering store hours, return policies, order tracking, warranties, and pricing (`data/intents.json`).
- **Product Classification**: Feature distribution covering 5 core retail categories (`shoes`, `bags`, `electronics`, `clothing`, `groceries`).

---

## ☁️ Deployment Options

### Render / Railway / Google Cloud Run
The repository includes a ready-to-deploy `Dockerfile` compatible with any container platform.

**Deploy to Google Cloud Run**:
```bash
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/smart-retail-ai
gcloud run deploy smart-retail-ai --image gcr.io/YOUR_PROJECT_ID/smart-retail-ai --platform managed
```

---

## 🚀 Known Limitations & Roadmap

- [x] Computer Vision face recognition & visit logging
- [x] Product category image classifier
- [x] TF-IDF sentiment analysis pipeline
- [x] Hybrid rule-based + ML chatbot engine
- [x] OpenAPI Swagger UI & Pytest suite
- [ ] **Roadmap item**: Add WebSocket endpoint for live camera feed real-time streaming.
- [ ] **Roadmap item**: Add HuggingFace DistilBERT model toggle for fine-tuned sentiment analysis.
- [ ] **Roadmap item**: Streamlit / React analytical dashboard frontend.

---

## 📜 License & Author

Developed as an open, production-ready reference architecture for AI-powered smart retail environments.
