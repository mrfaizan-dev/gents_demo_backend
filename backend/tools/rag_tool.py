"""Lightweight local retrieval over the supplied GENTS company documents.

This deliberately avoids runtime embedding/API dependencies: the official
company knowledge is shipped with the backend and is searchable immediately.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from langchain_core.tools import tool

DOCS_FILE = Path(__file__).resolve().parents[1] / "data" / "company_docs.txt"

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "give", "has", "have", "how", "i", "in", "is",
    "it", "me", "my", "of", "on", "or", "our", "please", "the", "their",
    "there", "they", "to", "us", "we", "what", "when", "where", "which",
    "who", "with", "you", "your", "tell", "explain", "about", "much", "many",
    "gents", "gbs", "company", "official", "policy",
}

_SYNONYMS = {
    "delivery": {"shipping", "ship", "tracking", "dispatch"},
    "shipping": {"delivery", "ship", "tracking", "fee", "cost", "charge"},
    "fee": {"shipping", "delivery", "cost", "charge", "price"},
    "cost": {"fee", "charge", "shipping", "price"},
    "refund": {"return", "returns", "restocking"},
    "returns": {"return", "refund", "restocking"},
    "return": {"returns", "refund", "restocking"},
    "shaving": {"shave", "razor", "lather", "soap"},
    "shave": {"shaving", "razor", "lather", "soap"},
    "routine": {"ritual", "steps", "soften", "lather", "finish"},
    "wholesale": {"retailer", "barbershop", "distributor", "faire"},
    "history": {"story", "opened", "2008", "2010"},
}


def _tokens(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {word for word in words if word not in _STOP_WORDS and len(word) > 1}


def _expand_terms(query: str) -> set[str]:
    terms = _tokens(query)
    expanded = set(terms)
    for term in terms:
        expanded.update(_SYNONYMS.get(term, set()))
    return expanded


def _make_chunks(text: str) -> list[str]:
    paragraphs = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"\n\s*\n", text)]
    paragraphs = [part for part in paragraphs if part]
    chunks: list[str] = []
    pending_heading = ""
    for paragraph in paragraphs:
        # Short standalone labels (e.g. "Soften", "The Ritual") belong with
        # the descriptive paragraph immediately following them.
        if len(paragraph) <= 90 and not paragraph.endswith((".", "?", "!", ":")):
            pending_heading = f"{pending_heading} {paragraph}".strip()
            continue
        chunk = f"{pending_heading}\n{paragraph}".strip() if pending_heading else paragraph
        pending_heading = ""
        chunks.append(chunk)
    if pending_heading:
        chunks.append(pending_heading)
    return chunks


@lru_cache(maxsize=1)
def _load_chunks() -> tuple[str, ...]:
    if not DOCS_FILE.is_file():
        raise FileNotFoundError(f"GENTS company knowledge file is missing: {DOCS_FILE}")
    content = DOCS_FILE.read_text(encoding="utf-8-sig")
    return tuple(_make_chunks(content))


def retrieve_company_knowledge(query: str, limit: int = 4) -> str:
    """Return the most relevant document excerpts for an English customer query."""
    query = query.strip()
    if not query:
        return "No search query was provided."

    terms = _expand_terms(query)
    if not terms:
        return "No relevant GENTS information was found in the supplied company documents."

    # The five-step ritual is a single instructional answer. Return all five
    # steps together so retrieval never returns only a partial routine.
    query_lower = query.lower()
    asks_for_ritual = (
        ("step" in query_lower or "routine" in query_lower or "ritual" in query_lower)
        and any(word in query_lower for word in ("shav", "razor", "groom", "traditional", "gents"))
    ) or "five step" in query_lower or "5 step" in query_lower
    if asks_for_ritual:
        ritual_chunks = [
            chunk for chunk in _load_chunks()
            if re.match(r"^(Soften|Lather|Shave|Rinse|Finish)\b", chunk, flags=re.IGNORECASE)
        ]
        if len(ritual_chunks) >= 5:
            return "OFFICIAL GENTS FIVE-STEP SHAVING RITUAL:\n\n" + "\n\n".join(ritual_chunks[-5:])

    scored: list[tuple[float, int, str]] = []
    query_lower = query.lower()
    for index, chunk in enumerate(_load_chunks()):
        chunk_terms = _tokens(chunk)
        overlap = terms & chunk_terms
        if not overlap:
            continue
        # Prefer chunks that cover more of the actual query, while a modest
        # length penalty avoids returning huge, weakly-related paragraphs.
        base_terms = _tokens(query)
        coverage = len(base_terms & chunk_terms) / max(1, len(base_terms))
        score = len(overlap) + (coverage * 3.0)
        if query_lower in chunk.lower():
            score += 4.0
        scored.append((score, index, chunk))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results = [item[2] for item in scored[: max(1, min(limit, 6))]]
    if not results:
        return (
            "No relevant GENTS information was found in the supplied company documents. "
            "Do not guess; tell the customer the information is not confirmed and offer GENTS contact details."
        )

    output = "OFFICIAL GENTS COMPANY DOCUMENT EXCERPTS:\n\n" + "\n\n---\n\n".join(results)
    query_terms = _tokens(query)
    if query_terms & {"shipping", "ship", "delivery", "fee", "charge", "postage", "cost"}:
        output += ("\n\nSOURCE LIMITATION: The supplied company material confirms free shipping "
                   "on US orders over $20 but does not state the standard shipping fee "
                   "for orders below that threshold or a guaranteed delivery-time range. "
                   "Do not estimate either amount or timeline.")
    return output


@tool
def get_rag_context(query: str) -> str:
    """Search the official local GENTS company documents for supported facts.

    Use for brand history, shipping/tracking, return policy, shaving routine,
    rewards information, wholesale and contact information. Do not use for
    product prices (use product lookup) or arithmetic (use rewards calculator).
    """
    try:
        return retrieve_company_knowledge(query)
    except Exception as exc:  # return a controlled tool error to the agent
        return f"GENTS knowledge search is unavailable: {type(exc).__name__}. Do not invent an answer."
