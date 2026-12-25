"""Verified GENTS product catalogue search."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

PRODUCTS_FILE = Path(__file__).resolve().parents[1] / "data" / "products.json"

_STOP_WORDS = {
    "a", "an", "and", "for", "for", "from", "in", "it", "me", "men", "mens",
    "my", "of", "on", "or", "the", "to", "with", "show", "find", "recommend",
    "some", "good", "best", "please", "product", "products", "under", "below",
}
_SYNONYMS = {
    "three": {"3", "three"},
    "piece": {"pc", "pcs", "piece", "pieces"},
    "kit": {"set", "kit", "giftset", "gift"},
    "razor": {"razor", "shavette", "safety", "straight"},
    "safety": {"safety", "double", "de"},
    "brush": {"brush", "shavingbrush"},
    "beard": {"beard", "beardcare"},
}


def _normalize(text: str) -> str:
    value = text.lower().replace("&", " and ")
    value = re.sub(r"\bthree\s*[- ]?piece\b", "3 piece", value)
    value = re.sub(r"\bthree\s*[- ]?pc\b", "3 pc", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _terms(text: str) -> set[str]:
    terms: set[str] = set()
    for word in _normalize(text).split():
        if word in _STOP_WORDS or len(word) <= 1:
            continue
        # Small deterministic singularisation pass for common customer phrasing.
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith(("ches", "shes", "xes", "zes")) and len(word) > 4:
            word = word[:-2]
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            word = word[:-1]
        terms.add(word)
    return terms


@lru_cache(maxsize=1)
def load_products() -> list[dict[str, Any]]:
    if not PRODUCTS_FILE.is_file():
        raise FileNotFoundError(f"Product catalogue missing: {PRODUCTS_FILE}")
    payload = json.loads(PRODUCTS_FILE.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("products"), list):
        raise ValueError("Product catalogue must contain a 'products' list.")
    return [item for item in payload["products"] if isinstance(item, dict)]


@tool
def search_gents_products(
    product_type: str,
    max_price_usd: float | None = None,
    limit: int = 4,
) -> str:
    """Search the supplied GENTS catalogue by product name, type, tags and search terms.

    Use for requests to find, show, recommend or compare catalogue items.
    product_type should be a short category or search phrase, e.g. "shaving kit",
    "three piece ceramic set", "beard kit", "safety razor".
    max_price_usd is an optional maximum item price in USD. Never infer stock status.
    """
    query = (product_type or "").strip()
    if not query:
        return json.dumps({"count": 0, "currency": "USD", "products": [], "error": "A product search term is required."})

    if max_price_usd is not None:
        try:
            budget = float(max_price_usd)
        except (TypeError, ValueError):
            return json.dumps({"count": 0, "currency": "USD", "products": [], "error": "Invalid budget."})
        if budget < 0:
            return json.dumps({"count": 0, "currency": "USD", "products": [], "error": "Budget cannot be negative."})
    else:
        budget = None

    try:
        limit = max(1, min(int(limit), 8))
    except (TypeError, ValueError):
        limit = 4

    query_terms = _terms(query)
    query_normalized = _normalize(query)
    generic_terms = {"kit", "set", "piece", "pieces", "pc", "pcs", "gift", "gifts"}
    specific_terms = query_terms - generic_terms
    matches: list[tuple[float, float, dict[str, Any]]] = []

    for product in load_products():
        name = str(product.get("name", ""))
        category = str(product.get("category", ""))
        description = str(product.get("description", ""))
        tags = product.get("tags", [])
        search_terms = product.get("search_terms", [])
        variants = product.get("variants", [])

        text_parts = [name, category.replace("_", " "), description, str(product.get("product_type", ""))]
        if isinstance(tags, list):
            text_parts.extend(str(value) for value in tags)
        if isinstance(search_terms, list):
            text_parts.extend(str(value) for value in search_terms)
        if isinstance(variants, list):
            text_parts.extend(str(value) for value in variants)
        searchable = _normalize(" ".join(text_parts))
        product_terms = _terms(searchable)
        if specific_terms and not specific_terms.issubset(product_terms):
            continue

        price_raw = product.get("price_usd")
        try:
            price = float(price_raw)
        except (TypeError, ValueError):
            continue
        if budget is not None and price > budget:
            continue

        if query_normalized and query_normalized in searchable:
            score = 8.0
        else:
            overlap = query_terms & product_terms
            coverage = len(overlap) / max(1, len(query_terms))
            if not overlap or coverage < 0.65:
                # A single category word is allowed for broad searches,
                # but multi-word searches must match most meaningful terms.
                if len(query_terms) == 1 and "razor" in query_terms and product.get("contains_razor") is True:
                    score = 1.0
                elif len(query_terms) == 1 and "kit" in query_terms and "kit" in category:
                    score = 1.0
                else:
                    continue
            else:
                score = len(overlap) + coverage * 3.0
                if category.replace("_", " ") in query_normalized:
                    score += 1.5

        record = {
            "id": str(product.get("id", "")),
            "name": name,
            "category": category,
            "product_type": product.get("product_type"),
            "price_usd": price,
            "regular_price_usd": product.get("regular_price_usd"),
            "description": description,
            "includes": product.get("includes", []) if isinstance(product.get("includes", []), list) else [],
            "variants": variants if isinstance(variants, list) else [],
            "tags": tags if isinstance(tags, list) else [],
            "image_url": product.get("image_url"),
            "product_url": product.get("product_url"),
            "special_note": product.get("special_note", ""),
            "collection_badges": product.get("collection_badges", []) if isinstance(product.get("collection_badges", []), list) else [],
            "is_standalone_razor": bool(product.get("is_standalone_razor", False)),
            "on_sale": bool(product.get("on_sale", False)),
            "availability": product.get("availability", "not_live_synced"),
        }
        matches.append((score, price, record))

    matches.sort(key=lambda item: (-item[0], item[1], item[2]["name"].lower()))
    results = [item[2] for item in matches[:limit]]
    return json.dumps({"count": len(results), "currency": "USD", "products": results}, ensure_ascii=False)
