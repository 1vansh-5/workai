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
GitHub stores source code but does not run Ollama inference. Never add database passwords or private endpoints to repository files. Configure DATABASE_URL and OLLAMA_BASE_URL as environment variables on the backend host. Ollama must be reachable from that host. GitHub Actions runs tests but does not validate live model inference unless the runner is provisioned with Ollama and the model.

## Limitations
Keyword retrieval is not vector search. The LLM can still be wrong; its prompt requires cautious, evidence-grounded answers. The existing image model is experimental. SQLAlchemy create_all is a development bootstrap, not a production migration strategy; add Alembic before schema evolution. Existing model metrics do not prove real-world agricultural performance. Synthetic training examples are not expert-approved agronomic data.
