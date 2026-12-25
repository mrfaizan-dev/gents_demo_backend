# GENTS AI Concierge Backend

FastAPI + LangGraph + Groq. The API uses one direct request/response contract:

- `GET /health`
- `POST /chat` with `{ "query": "hi", "thread_id": null }`
- Response: `{ "Answer": "...", "Thread_Id": "...", "Products": [] }`

There is no Celery worker, Redis service, `Task_ID`, or `/result/{id}` polling in this version.

## Railway deployment

1. Set the Railway service Root Directory to the folder containing this `main.py` and `agent.py` (the `backend` folder in the supplied project).
2. Set the Start Command:

   ```bash
   uvicorn main:app --host 0.0.0.0 --port $PORT
   ```

3. Add `GROQ_API_KEYS` (comma-separated key values) or `GROQ_API_KEY`, and optionally `GROQ_MODEL`.
4. Set `CORS_ORIGINS` to the exact Vercel frontend origin, e.g. `https://your-project.vercel.app`.
5. Do not run `celery_main.py`; Celery and Redis are not used.

## Local development

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env  # Windows; then edit .env
uvicorn main:app --reload --host 127.0.0.1 --port 8800
```

## Knowledge and catalogue

- `data/company_docs.txt` is the supplied company document and is searched locally at runtime. No Gemini embedding key or vector-index rebuild is required.
- `data/products.json` is the curated 23-product catalogue used by the product lookup tool.
- Product stock is not live-synced; the assistant is instructed not to claim live availability.

## Important operational limitation

Conversation checkpoints use LangGraph `MemorySaver`, which is process memory. They persist across messages while the same backend process remains alive, but are cleared on restart/redeploy and are not shared across multiple Railway replicas. Keep one backend replica for this demo; use a persistent LangGraph checkpointer (e.g. PostgreSQL) before scaling or requiring durable conversation history.
