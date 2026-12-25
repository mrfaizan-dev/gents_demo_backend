"""Deterministic GENTS product-catalogue search exposed as a LangChain tool."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

PRODUCTS_FILE = Path(__file__).resolve().parents[1] / "data" / "products.json"

_STOP_WORDS = {
    "a", "an", "and", "for", "from", "in", "it", "me", "men", "mens",
    "my", "of", "on", "or", "the", "to", "with", "show", "find",
    "recommend", "some", "good", "best", "please", "product", "products",
    "under", "below", "less", "than", "up", "max", "maximum", "within",
    "koi", "acha", "achay", "ache", "achi", "chahiye", "do", "de",
    "mujhe", "dikhao", "dijiye", "batao", "bhi", "jitne", "sakte", "ho",
}


def _normalize(text: str) -> str:
    value = str(text).lower().replace("&", " and ")
    value = re.sub(r"\bthree\s*[- ]?piece\b", "3 piece", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _terms(text: str) -> set[str]:
    result: set[str] = set()
    for word in _normalize(text).split():
        if word in _STOP_WORDS or len(word) <= 1:
            continue
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            word = word[:-1]
        result.add(word)
    return result


@lru_cache(maxsize=1)
def load_products() -> list[dict[str, Any]]:
    if not PRODUCTS_FILE.is_file():
        raise FileNotFoundError(f"Product catalogue missing: {PRODUCTS_FILE}")
    payload = json.loads(PRODUCTS_FILE.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("products"), list):
        raise ValueError("Product catalogue must contain a 'products' list.")
    return [item for item in payload["products"] if isinstance(item, dict)]


def _product_record(product: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(product.get("id", "")),
        "name": str(product.get("name", "")),
        "category": str(product.get("category", "")),
        "product_type": product.get("product_type"),
        "price_usd": float(product.get("price_usd", 0)),
        "regular_price_usd": product.get("regular_price_usd"),
        "description": str(product.get("description", "")),
        "includes": product.get("includes", []) if isinstance(product.get("includes", []), list) else [],
        "variants": product.get("variants", []) if isinstance(product.get("variants", []), list) else [],
        "tags": product.get("tags", []) if isinstance(product.get("tags", []), list) else [],
        "image_url": product.get("image_url"),
        "product_url": product.get("product_url"),
        "special_note": product.get("special_note", ""),
        "collection_badges": product.get("collection_badges", []) if isinstance(product.get("collection_badges", []), list) else [],
        "is_standalone_razor": bool(product.get("is_standalone_razor", False)),
        "on_sale": bool(product.get("on_sale", False)),
        "availability": product.get("availability", "not_live_synced"),
    }


def search_products_catalog(
    product_type: str,
    max_price_usd: float | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Pure local search function used by both deterministic routing and the LLM tool."""
    query = str(product_type or "").strip()
    if not query:
        return {"count": 0, "currency": "USD", "products": [], "error": "A product search term is required."}

    if max_price_usd is not None:
        try:
            budget = float(max_price_usd)
        except (TypeError, ValueError):
            return {"count": 0, "currency": "USD", "products": [], "error": "Invalid budget."}
        if budget < 0:
            return {"count": 0, "currency": "USD", "products": [], "error": "Budget cannot be negative."}
    else:
        budget = None

    try:
        result_limit = max(1, min(int(limit), 8))
    except (TypeError, ValueError):
        result_limit = 8

    normalized = _normalize(query)
    query_terms = _terms(query)
    has_razor = bool(re.search(r"\b(razor|razors|shavette)\b", normalized))
    has_kit = bool(re.search(r"\b(kit|kits|set|sets)\b", normalized))
    has_beard = "beard" in query_terms
    has_shaving = "shaving" in query_terms or "shave" in query_terms

    candidates: list[tuple[float, float, str, dict[str, Any]]] = []
    for product in load_products():
        try:
            price = float(product.get("price_usd"))
        except (TypeError, ValueError):
            continue
        if budget is not None and price > budget:
            continue

        category = str(product.get("category", "")).lower()
        standalone_razor = bool(product.get("is_standalone_razor", False))
        contains_razor = bool(product.get("contains_razor", False))

        # A request for a razor (without "kit/set") means a standalone razor,
        # not a bundle that merely happens to include one.
        if has_razor and not has_kit and not has_beard:
            if not standalone_razor:
                continue
            score = 20.0
        elif has_beard and has_kit:
            if category != "beard_kit":
                continue
            score = 20.0
        elif has_shaving and has_kit:
            if category not in {"shaving_kit", "travel_shaving_kit"}:
                continue
            score = 20.0
            if contains_razor and "razor" in normalized:
                score += 2.0
        else:
            tags = product.get("tags", [])
            search_terms = product.get("search_terms", [])
            variants = product.get("variants", [])
            text_parts = [
                product.get("name", ""), category.replace("_", " "),
                product.get("description", ""), product.get("product_type", ""),
            ]
            if isinstance(tags, list): text_parts.extend(str(item) for item in tags)
            if isinstance(search_terms, list): text_parts.extend(str(item) for item in search_terms)
            if isinstance(variants, list): text_parts.extend(str(item) for item in variants)
            searchable = _normalize(" ".join(str(item) for item in text_parts))
            product_terms = _terms(searchable)
            overlap = query_terms & product_terms
            coverage = len(overlap) / max(1, len(query_terms))
            if not overlap or coverage < 0.5:
                continue
            score = len(overlap) + coverage * 3.0
            if normalized and normalized in searchable:
                score += 8.0

        record = _product_record(product)
        candidates.append((score, price, str(product.get("name", "")).lower(), record))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    results = [item[3] for item in candidates[:result_limit]]
    return {"count": len(results), "currency": "USD", "products": results}


@tool
def search_gents_products(
    product_type: str,
    max_price_usd: float | None = None,
    limit: int = 8,
) -> str:
    """Search the supplied GENTS catalogue by name, category, tags and search terms.

    Use for recommendations, comparisons and product lookups. For a plain
    "razor" search, return standalone razors rather than shaving kits containing
    a razor. The maximum supported result count is eight. Respect any customer
    requested item count by passing it as limit; otherwise return up to eight.
    """
    return json.dumps(
        search_products_catalog(product_type, max_price_usd=max_price_usd, limit=limit),
        ensure_ascii=False,
    )
