# Local AI setup

## Included
- Ollama client for a self-hosted open-weight model. No OpenAI or Gemini API calls.
- Retrieval against the existing data/knowledge.json structure.
- New routes under /api/assistant; existing /api/chat is unchanged.
- PostgreSQL conversation/message persistence, with graceful fallback if the database is unavailable.
- Image diagnosis wired to vision_model.predict_plant_image and crop recommendation wired to tabular_models.recommend_crop.

## Windows setup
1. Install Python 3.11, PostgreSQL and Ollama.
2. Copy .env.example to .env and set a strong password in DATABASE_URL.
3. Create a PostgreSQL user and database named agrivision_user and agrivision.
4. Run: python -m pip install -r requirements.txt
5. Run: ollama pull llama3.2:3b and ensure Ollama is running.
6. Run: uvicorn app:app --reload from repository root.
7. Visit /docs, check GET /api/assistant/health, and test POST /api/assistant/chat.

## GitHub and deployment
GitHub stores source code but does not run Ollama inference. Never add database passwords or private endpoints to repository files. Configure DATABASE_URL and OLLAMA_BASE_URL as environment variables on the backend host. Ollama must be reachable from that host. GitHub Actions runs tests but does not validate live model inference unless the runner is provisioned with Ollama and the model.

## Limitations
Keyword retrieval is not vector search. The LLM can still be wrong; its prompt requires cautious, evidence-grounded answers. The existing image model is experimental. SQLAlchemy create_all is a development bootstrap, not a production migration strategy; add Alembic before schema evolution. Existing model metrics do not prove real-world agricultural performance. Synthetic training examples are not expert-approved agronomic data.
