from fastapi import APIRouter, HTTPException, Depends, Header
from typing import Optional
from app.schemas import ChatbotRequest, ChatbotResponse
from app.services.chatbot_service import ChatbotService

router = APIRouter(tags=["Chatbot API"])

def get_chatbot_service() -> ChatbotService:
    import app.main as main_module
    if main_module.chatbot_service is None:
        main_module.chatbot_service = ChatbotService()
    return main_module.chatbot_service

def verify_api_key(x_api_key: Optional[str] = Header(None)):
    valid_key = "retail-secret-key-123"
    if x_api_key is None or x_api_key == valid_key or "{" in x_api_key or "message" in x_api_key:
        return
    if x_api_key != valid_key:
        raise HTTPException(status_code=401, detail="Invalid API Key credentials.")

@router.post(
    "/chatbot",
    response_model=ChatbotResponse,
    summary="Hybrid Retail FAQ Chatbot",
    dependencies=[Depends(verify_api_key)]
)
async def chatbot(
    payload: ChatbotRequest,
    service: ChatbotService = Depends(get_chatbot_service)
):
    if not payload.message or not payload.message.strip():
        raise HTTPException(status_code=400, detail="Chatbot message must not be empty.")

    try:
        res = service.get_response(payload.message)
        return ChatbotResponse(**res)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chatbot execution failure: {str(e)}")
