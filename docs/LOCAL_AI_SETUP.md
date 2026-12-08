# Local AI setup

## Included
- Ollama client for a self-hosted open-weight model. No OpenAI or Gemini API calls.
- Retrieval against the existing data/knowledge.json structure.
- New routes under /api/assistant; existing /api/chat is unchanged.
- SQLAlchemy conversation/message persistence (SQLite by default; PostgreSQL via `DATABASE_URL`), with graceful fallback if the database is unavailable.
- Image diagnosis wired to vision_model.predict_plant_image and crop recommendation wired to tabular_models.recommend_crop.

## Windows setup
1. Install Python 3.11 or newer and Ollama. PostgreSQL is optional; SQLite is the default local database.
2. From the repository root, create and activate a virtual environment:
   `python -m venv .venv` then `.venv\\Scripts\\Activate.ps1`.
3. Install dependencies with `python -m pip install -r requirements.txt`.
4. Pull the configured model with `ollama pull llama3.2:3b` and keep Ollama running.
5. Optional: set `DATABASE_URL` to a PostgreSQL connection string in your private `.env` file. Do not commit `.env` or paste credentials into chat.
6. Start the backend with `python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000`.
7. Open `http://127.0.0.1:8000`, then visit `/docs`, check `GET /api/assistant/health`, and test `POST /api/assistant/chat`.

## GitHub and deployment
GitHub stores source code but does not run Ollama inference. Never add database passwords, API keys, or private endpoints to repository files.

- Local development defaults to `http://127.0.0.1:11434`; start Ollama and run `ollama pull llama3.2:3b`.
- Vercel does not run your PC's Ollama process. Its serverless functions cannot reach `127.0.0.1` on your computer.
- **Ollama Cloud:** set `OLLAMA_BASE_URL=https://ollama.com`, `OLLAMA_MODEL=gemma4:31b` (or a model enabled for your Ollama Cloud account), and `OLLAMA_API_KEY` in your hosting provider's environment settings. Create the key in your Ollama account settings. The backend sends it only as an Authorization Bearer header; never put it in browser code, GitHub, or chat.\n- **Self-hosted alternative:** deploy Ollama on a separate server with a private, authenticated network path reachable from the backend, then set `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, and `OLLAMA_TIMEOUT_SECONDS`. Do not expose an unauthenticated Ollama port to the public internet.
- If `OLLAMA_BASE_URL` is absent on Vercel, the health endpoint reports `ollama_configured: false` and chat returns a clear HTTP 503 instead of attempting localhost. Cloud health checks deliberately avoid sending a paid inference request; the first chat verifies model access.
- Configure `DATABASE_URL` separately if conversations must persist across serverless invocations. The default Vercel SQLite file in `/tmp` is ephemeral.
- GitHub Actions runs automated tests but does not validate live model inference unless the runner is provisioned with a reachable Ollama service and the configured model.

For a local PC, leave `OLLAMA_BASE_URL` unset; the default localhost address is correct there.

## Limitations
Keyword retrieval is not vector search. The LLM can still be wrong; its prompt requires cautious, evidence-grounded answers. The existing image model is experimental. SQLAlchemy create_all is a development bootstrap, not a production migration strategy; add Alembic before schema evolution. Existing model metrics do not prove real-world agricultural performance. Synthetic training examples are not expert-approved agronomic data.
