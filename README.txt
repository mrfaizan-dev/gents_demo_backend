# GENTS product search regression patch

This patch fixes two issues seen in the deployed chat tests:

1. The catalogue tool defaulted to four results, even when the customer asked for more. It now defaults to up to eight and honors explicit counts (capped at eight).
2. Product recommendations depended on a Groq/LangGraph tool-call round trip. Simple greeting and catalogue requests now use deterministic local code, so a temporary LLM/tool-call failure cannot block local catalogue results. A bounded per-thread cache also preserves the previous product category for follow-ups such as “show as many as you can”. Plain razor requests only show standalone razors, not complete kits that merely contain a razor.

## Apply

Copy these files into the existing backend repository, preserving paths:

- `backend/agent.py` -> backend `agent.py`
- `backend/main.py` -> backend `main.py`
- `backend/prompts.py` -> backend `prompts.py`
- `backend/tools/product_lookup_tool.py` -> backend `tools/product_lookup_tool.py`
- `backend/tests/test_direct_product_routing.py` -> backend `tests/test_direct_product_routing.py`

Keep the existing `backend/data/products.json`, `backend/data/company_docs.txt`, RAG tools and rewards tools unchanged. No frontend changes are required.

Run from the backend folder:

```bash
python -m unittest discover -s tests
python -m py_compile main.py agent.py prompts.py tools/product_lookup_tool.py
```

Commit/push the changes so Railway redeploys the backend. Vercel does not need a redeploy for this patch.
