# AgriVision Local AI upgrade

## Integrated features

- Evidence-first agricultural answers using the local JSON knowledge library.
- Conservative draft validation for selected unsupported regional claims, chemical names,
  dosage patterns, and invented causes when source cause metadata is absent.
- Deterministic responses from retrieved notes when evidence is missing or a draft fails checks.
- SQLite-by-default or PostgreSQL-configurable conversation memory: recent saved turns are included in later prompts. Conversation IDs are not authentication; do not expose this prototype publicly without per-user access controls.
- English, Hindi (Devanagari), and common Hinglish detection and response prompting.
- Hindi and transliterated crop/disease term expansion for retrieval.
- Image-assisted chat through the existing PyTorch classifier:
  \`POST /api/assistant/chat-with-image\` accepts JPG, PNG, or WebP up to 8 MB.
- Browser ONNX predictions can be passed to the local assistant as experimental suggestions,
  with evidence retrieval and conversation continuity. Contextual filler words are filtered during
  retrieval so natural-language prompts do not drown out disease terms.
- Existing diagnose and crop-recommendation endpoints are retained.

## API

The application uses SQLite by default (`sqlite:///./data/agrivision_ai.db`). Set `DATABASE_URL` in a private server-side environment to use PostgreSQL. Ollama defaults to `http://127.0.0.1:11434` and model `llama3.2:3b`; configure `OLLAMA_BASE_URL` and `OLLAMA_MODEL` on the backend host when needed.

Text chat uses \`POST /api/assistant/chat\`. Pass \`message\`, optional \`crop\`, optional
\`region\`, \`language\` (\`auto\`, \`en\`, \`hi\`, \`hinglish\`), and a returned
\`conversation_id\` to continue a saved conversation.

Photo chat uses \`POST /api/assistant/chat-with-image\` as multipart form data:
\`file\`, \`message\`, \`crop\`, \`region\`, \`conversation_id\`, and \`language\`.

## Limitations

The response validator is heuristic, not a proof of correctness; it may miss unsupported
phrasing outside its checks. Retrieval is keyword-based rather than vector search and the local
knowledge file is limited; no-match results are deliberately cautious rather than invented. Hindi/Hinglish coverage is based on common wording, not every
dialect or spelling.

The plant image classifier has approximately 50.4% validation accuracy. Its score is not
a calibrated probability and a prediction is not a diagnosis. Image results are labelled
experimental and require confirmation by a local Krishi Vigyan Kendra (KVK) or qualified
agricultural expert. Crop recommendations are not guaranteed field outcomes.

No external LLM API is used; text generation continues through the configured local Ollama model.
