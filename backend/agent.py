"""GENTS LangGraph agent with per-request Groq key rotation and thread memory."""

from __future__ import annotations

import json
import logging
import os
import threading
from itertools import count
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from prompts import system_prompt
from tools.product_lookup_tool import search_gents_products
from tools.rag_tool import get_rag_context
from tools.rewards_calculate_tool import calculate_gents_rewards

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)
logger = logging.getLogger("gents-agent")

memory = MemorySaver()
tools = [calculate_gents_rewards, get_rag_context, search_gents_products]

_agents_by_key: dict[str, Any] = {}
_agent_lock = threading.Lock()
_key_counter = count()


def get_groq_api_keys() -> list[str]:
    """Accept both documented plural key list and the common single-key name."""
    raw = os.getenv("GROQ_API_KEYS", "").strip()
    keys = [part.strip() for part in raw.split(",") if part.strip()]
    if not keys:
        single = os.getenv("GROQ_API_KEY", "").strip()
        if single:
            keys = [single]
    # Preserve order but avoid duplicate retries.
    return list(dict.fromkeys(keys))


def agent_is_configured() -> bool:
    return bool(get_groq_api_keys())


def _build_agent(api_key: str):
    llm = ChatGroq(
        api_key=api_key,
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
        temperature=0.2,
        max_retries=2,
        timeout=60,
    )
    return create_react_agent(
        llm,
        checkpointer=memory,
        tools=tools,
        prompt=system_prompt,
    )


def _get_agent(api_key: str):
    with _agent_lock:
        agent_graph = _agents_by_key.get(api_key)
        if agent_graph is None:
            agent_graph = _build_agent(api_key)
            _agents_by_key[api_key] = agent_graph
        return agent_graph


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                pieces.append(item["text"])
            elif isinstance(item, str):
                pieces.append(item)
        return "\n".join(pieces)
    return str(content) if content is not None else ""


def _extract_products(messages: list[Any]) -> tuple[list[dict[str, Any]], bool, bool]:
    products: list[dict[str, Any]] = []
    product_search_used = False
    product_payload_valid = False

    for message in messages:
        if getattr(message, "type", None) != "tool" or getattr(message, "name", None) != "search_gents_products":
            continue
        product_search_used = True
        raw_content = _message_content_to_text(getattr(message, "content", ""))
        try:
            payload = json.loads(raw_content)
            candidate = payload.get("products", []) if isinstance(payload, dict) else []
            if isinstance(candidate, list) and all(isinstance(item, dict) for item in candidate):
                products = candidate
                product_payload_valid = True
        except (json.JSONDecodeError, TypeError, ValueError):
            logger.warning("Product lookup returned an invalid JSON payload")
        break

    return products, product_search_used, product_payload_valid


def run_agent(user_input: str, thread_id: str) -> dict[str, Any]:
    keys = get_groq_api_keys()
    if not keys:
        raise RuntimeError("GROQ_API_KEYS or GROQ_API_KEY is not configured on the backend.")

    start_index = next(_key_counter) % len(keys)
    ordered_keys = keys[start_index:] + keys[:start_index]
    last_error: Exception | None = None
    response: dict[str, Any] | None = None

    # The tools are read-only; trying the next configured key after a provider
    # failure does not create duplicate purchases, orders, or customer records.
    for api_key in ordered_keys:
        try:
            graph = _get_agent(api_key)
            config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
            result = graph.invoke({"messages": [("user", user_input)]}, config=config)
            if not isinstance(result, dict) or not isinstance(result.get("messages"), list):
                raise RuntimeError("LangGraph returned an invalid response structure.")
            response = result
            break
        except Exception as exc:
            last_error = exc
            logger.warning("Agent attempt failed using one configured Groq key: %s", type(exc).__name__)

    if response is None:
        assert last_error is not None
        raise last_error

    messages = response["messages"]
    last_user_index = max(
        (index for index, message in enumerate(messages) if getattr(message, "type", None) == "human"),
        default=-1,
    )
    current_turn_messages = messages[last_user_index + 1:]
    products, product_search_used, product_payload_valid = _extract_products(current_turn_messages)

    answer = _message_content_to_text(getattr(messages[-1], "content", "")) if messages else ""
    if product_search_used:
        if not product_payload_valid:
            answer = "I couldn't retrieve product information right now. Please try again."
            products = []
        elif products:
            answer = f"I found {len(products)} matching GENTS products. You can compare them below."
        else:
            answer = "I couldn't find matching products in the GENTS catalogue. Try another product type or budget."

    if not answer.strip():
        answer = "I'm sorry, I couldn't prepare an answer just now. Please try again."

    return {"Answer": answer, "Products": products}


def starti(query: str, thread_id: str) -> dict[str, Any]:
    result = run_agent(query, thread_id=thread_id)
    logger.info("Generated GENTS answer for thread %s", thread_id)
    return result
