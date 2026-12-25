"""GENTS LangGraph agent with per-request Groq key rotation and thread memory."""

from __future__ import annotations

import json
import logging
import os
import re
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
from tools.product_lookup_tool import search_gents_products, search_products_catalog
from tools.rag_tool import get_rag_context
from tools.rewards_calculate_tool import calculate_gents_rewards

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)
logger = logging.getLogger("gents-agent")

memory = MemorySaver()
tools = [calculate_gents_rewards, get_rag_context, search_gents_products]

_agents_by_key: dict[str, Any] = {}
_agent_lock = threading.Lock()
_key_counter = count()
_recent_product_searches: dict[str, str] = {}
_product_search_lock = threading.Lock()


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


def _is_simple_greeting(user_input: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", " ", user_input.lower()).strip()
    return normalized in {
        "hi", "hello", "hey", "hii", "hiii", "good morning", "good afternoon",
        "good evening", "salam", "assalam o alaikum", "aoa", "hu",
    }


def _extract_product_request(user_input: str, thread_id: str | None = None) -> tuple[str, int, float | None] | None:
    """Recognize simple shopping requests so catalogue search never depends on an LLM tool call."""
    text = user_input.lower()
    normalized = re.sub(r"[^a-z0-9$]+", " ", text).strip()
    tokens = set(normalized.split())

    # Preserve the current category for conversational follow-ups such as
    # "show as many as you can" / "jitne de sakte ho products utne do".
    asks_for_more = (
        ("jitne" in tokens and "utne" in tokens)
        or "as many" in normalized
        or (bool(tokens & {"more", "all", "maximum"}) and bool(tokens & {"products", "product", "items", "item", "roducts"}))
    )
    if asks_for_more and thread_id:
        with _product_search_lock:
            previous_search = _recent_product_searches.get(thread_id)
        if previous_search:
            return previous_search, 8, None

    # Do not reinterpret grooming/how-to or skin-care questions as shopping.
    if re.search(r"\b(how|why|when|use|using|clean|cleaning|shave|shaving technique|razor burn|irritation|rash)\b", normalized):
        return None

    has_razor = bool(re.search(r"\b(razor|razors|shavette)\b", normalized))
    has_kit = bool(re.search(r"\b(kit|kits|set|sets)\b", normalized))
    has_beard = "beard" in normalized
    has_shaving = "shaving" in normalized or "shave" in normalized
    has_accessory = bool(re.search(r"\b(brush|soap|mug|bowl|blade|blades|travel bag)\b", normalized))

    shopping_cues = bool(re.search(
        r"\b(show|find|recommend|suggest|buy|shop|available|products?|options?|give|want|need|looking|best|good|koi|acha|achay|ache|achi|chahiye|do|de|dikhao|dijiye|one|two|three|four|five|six|seven|eight)\b",
        normalized,
    ))
    if not (has_razor or (has_kit and (has_shaving or has_beard)) or has_accessory):
        return None
    # A short category-only message such as "razor" or "shaving kits" is also a search.
    if not shopping_cues and len(normalized.split()) > 3:
        return None

    if has_beard and has_kit:
        search_term = "beard kit"
    elif has_shaving and has_kit:
        search_term = "shaving kit"
    elif has_razor:
        search_term = "razor"
    elif has_accessory:
        search_term = next((word for word in ("brush", "soap", "mug", "bowl", "blade", "travel bag") if word in normalized), "shaving accessory")
    else:
        return None

    requested_count = 8
    count_match = re.search(r"\b(\d{1,2})\s*(?:products?|items?|options?|kits?|razors?)\b", normalized)
    if count_match:
        requested_count = int(count_match.group(1))
    else:
        # Roman Urdu / conversational phrasing: "razor do 1", "kits de 7".
        trailing_count = re.search(r"\b(?:do|de|show|give|send)\s+(\d{1,2})\s*$", normalized)
        if trailing_count:
            requested_count = int(trailing_count.group(1))
        else:
            word_counts = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
            for word, value in word_counts.items():
                if re.search(rf"\b{word}\b", normalized):
                    requested_count = value
                    break
    requested_count = max(1, min(requested_count, 8))

    budget: float | None = None
    budget_match = re.search(r"(?:\$\s*(\d+(?:\.\d{1,2})?)|\b(?:under|below|less than|up to|max|maximum|within)\s*\$?\s*(\d+(?:\.\d{1,2})?))\b", normalized)
    if budget_match:
        budget = float(next(group for group in budget_match.groups() if group is not None))

    return search_term, requested_count, budget


def run_agent(user_input: str, thread_id: str) -> dict[str, Any]:
    # Greetings and local catalogue searches do not need a Groq request. This
    # keeps simple customer flows available during temporary LLM/tool outages.
    if _is_simple_greeting(user_input):
        return {
            "Answer": "Hello! Welcome to GENTS. How can I help you with shaving products or grooming today?",
            "Products": [],
        }

    product_request = _extract_product_request(user_input, thread_id)
    if product_request is not None:
        search_term, result_limit, budget = product_request
        try:
            payload = search_products_catalog(search_term, max_price_usd=budget, limit=result_limit)
        except Exception:
            logger.exception("Local GENTS product catalogue search failed")
            raise RuntimeError("The GENTS product catalogue could not be searched.")
        products = payload.get("products", [])
        with _product_search_lock:
            _recent_product_searches[thread_id] = search_term
            # Keep the lightweight follow-up cache bounded in a long-running service.
            while len(_recent_product_searches) > 200:
                _recent_product_searches.pop(next(iter(_recent_product_searches)))
        if products:
            answer = f"I found {len(products)} matching GENTS products. You can compare them below."
        else:
            answer = "I couldn't find matching products in the GENTS catalogue. Try another product type or budget."
        return {"Answer": answer, "Products": products}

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
            logger.exception("Agent attempt failed using one configured Groq key (%s)", type(exc).__name__)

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
