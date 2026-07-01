import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .agent import handle_chat
from .models import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shl-agent")

app = FastAPI(title="SHL Assessment Recommendation Agent", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        return handle_chat(req.messages)
    except Exception:
        logger.exception("chat handler failed")
        return ChatResponse(
            reply="Sorry, something went wrong on my end. Could you rephrase that?",
            recommendations=[],
            end_of_conversation=False,
        )
