"""FastAPI direct request/response service for the GENTS concierge.

No Celery, Redis, task polling, or in-memory task-result dictionary is used.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent import agent_is_configured, starti

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
logger = logging.getLogger("gents-api")

app = FastAPI(
    title="GENTS Virtual Grooming & Wholesale Concierge",
    version="2.0.0",
    description="Direct-response GENTS AI Concierge API.",
)

origins_raw = os.getenv("CORS_ORIGINS", "*").strip()
allowed_origins = [origin.strip() for origin in origins_raw.split(",") if origin.strip()]
if not allowed_origins:
    allowed_origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=3000)
    thread_id: str | None = Field(default=None, max_length=128)


class ChatResponse(BaseModel):
    Answer: str
    Thread_Id: str
    Products: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "Welcome to the GENTS Virtual Grooming & Wholesale Concierge API!"}


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness endpoint; intentionally does not call external AI providers."""
    return {
        "ok": True,
        "service": "GENTS AI Concierge",
        "mode": "direct",
        "agent_configured": agent_is_configured(),
    }


@app.post("/chat", response_model=ChatResponse)
async def chat_point(request: ChatRequest) -> ChatResponse:
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Please enter a question.")

    thread_id = request.thread_id or str(uuid.uuid4())
    try:
        # LangGraph invoke is synchronous. Run it in a worker thread so the
        # FastAPI event loop remains available for health checks/other requests.
        result = await asyncio.to_thread(starti, query, thread_id)
        if not isinstance(result, dict):
            raise RuntimeError("Agent returned an invalid response type.")

        answer = result.get("Answer")
        products = result.get("Products", [])
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Agent returned an empty answer.")
        if not isinstance(products, list) or any(not isinstance(item, dict) for item in products):
            logger.warning("Agent returned an invalid product list; returning an empty list")
            products = []

        return ChatResponse(Answer=answer, Thread_Id=thread_id, Products=products)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("GENTS chat generation failed for thread %s", thread_id)
        # Keep sensitive provider details in Railway logs, not in the public response.
        if isinstance(exc, RuntimeError) and "GROQ_API_KEYS or GROQ_API_KEY is not configured" in str(exc):
            raise HTTPException(
                status_code=503,
                detail="The GENTS API is online, but its AI provider key is not configured.",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail="The GENTS assistant could not generate a response. Please try again. If the issue continues, contact GENTS support.",
        ) from exc
