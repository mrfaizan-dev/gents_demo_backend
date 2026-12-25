"""Compatibility shim for older imports; retrieval now runs locally in tools.rag_tool."""

from tools.rag_tool import retrieve_company_knowledge


def fast_hybrid_search(query: str) -> str:
    return retrieve_company_knowledge(query)
