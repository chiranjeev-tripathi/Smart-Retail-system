from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from datetime import datetime

class FaceRecognitionResponse(BaseModel):
    customer_id: str = Field(..., description="ID of recognized customer or 'NEW_CUSTOMER'")
    customer_name: Optional[str] = Field(None, description="Customer name if registered")
    recognized: bool = Field(..., description="Whether the face was recognized")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")
    visit_timestamp: str = Field(..., description="ISO 8601 timestamp of visit")
    total_visits: int = Field(..., description="Total visit count for customer")
    status: str = Field(..., description="Customer status or welcome message")

class ProductClassificationResponse(BaseModel):
    category: str = Field(..., description="Predicted product category (shoes, bags, electronics, clothing, groceries)")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")
    all_probabilities: Dict[str, float] = Field(..., description="Confidence scores for all categories")
    processing_time_ms: float = Field(..., description="Inference processing time in milliseconds")

class SentimentRequest(BaseModel):
    text: str = Field(..., json_schema_extra={"example": "The product quality is amazing!"}, description="Review text to analyze")

class SentimentResponse(BaseModel):
    text: str = Field(..., description="Original input text")
    sentiment: str = Field(..., description="Predicted sentiment: positive, negative, or neutral")
    confidence: float = Field(..., description="Confidence score between 0.0 and 1.0")
    probabilities: Dict[str, float] = Field(..., description="Probability breakdown for each sentiment class")

class ChatbotRequest(BaseModel):
    message: str = Field(..., json_schema_extra={"example": "What are your store hours?"}, description="User query message")

class ChatbotResponse(BaseModel):
    user_message: str = Field(..., description="Original user message")
    intent: str = Field(..., description="Matched intent tag")
    reply: str = Field(..., description="Bot response message")
    confidence: float = Field(..., description="Intent confidence score")
    source: str = Field(..., description="Resolution strategy: rule-based or ml-classifier or fallback")

class DashboardStatsResponse(BaseModel):
    total_visits: int = Field(..., description="Total recorded customer visits")
    unique_customers: int = Field(..., description="Count of unique identified customers")
    sentiment_distribution: Dict[str, int] = Field(..., description="Distribution of analyzed sentiments")
    product_classification_counts: Dict[str, int] = Field(..., description="Counts of classified products by category")
    recent_visits: List[Dict[str, str]] = Field(..., description="List of recent customer visit logs")
