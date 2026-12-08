import json

from agrivision_m1.assistant import answer_is_grounded, detect_language, render_evidence_answer
from agrivision_m1.knowledge import KnowledgeSearch, tokens
from agrivision_m1.ollama import OllamaClient, build_messages


def test_tokens_remove_common_words():
    assert "rice" in tokens("Rice leaves show brown spots")
    assert "leaves" not in tokens("Rice leaves show brown spots")


def test_bacterial_blight_retrieval_is_specific(tmp_path):
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps([
        {"n": "Bacterial leaf blight", "c": ["rice", "paddy"],
         "k": ["bacterial", "blight", "blb"], "cure": ["Drain the field"], "prev": ["Clean seed"]},
        {"n": "Rice blast", "c": ["rice", "paddy"],
         "k": ["blast"], "cure": ["Remove badly infected plants"], "prev": ["Resistant varieties"]},
    ]), encoding="utf-8")
    results = KnowledgeSearch(str(path)).search(
        "How can I manage bacterial leaf blight in paddy?", crop="rice"
    )
    assert [item["title"] for item in results] == ["Bacterial leaf blight"]


def test_natural_rice_blast_question_retrieves_evidence(tmp_path):
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps([
        {"n": "Rice blast", "c": ["rice", "paddy"], "k": ["blast"],
         "cure": ["Remove badly infected plants"], "prev": ["Resistant varieties"]},
        {"n": "Bacterial leaf blight", "c": ["rice", "paddy"],
         "k": ["bacterial", "blight"], "cure": ["Drain the field"], "prev": ["Clean seed"]},
    ]), encoding="utf-8")
    results = KnowledgeSearch(str(path)).search(
        "I am asking about rice blast disease. What did we discuss earlier?",
        crop="rice",
    )
    assert results
    assert results[0]["title"] == "Rice blast"


def test_image_assistant_prompt_retrieves_disease_evidence(tmp_path):
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps([
        {"n": "Rice blast", "c": ["rice", "paddy"], "k": ["blast"],
         "cure": ["Remove badly infected plants"], "prev": ["Resistant varieties"]},
    ]), encoding="utf-8")
    results = KnowledgeSearch(str(path)).search(
        "Please explain this experimental image-model suggestion and relevant local guidance for rice. rice blast",
        crop="rice",
    )
    assert results and results[0]["title"] == "Rice blast"


def test_hindi_query_expands_to_english_disease_terms(tmp_path):
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps([{
        "n": "Bacterial leaf blight", "c": ["rice", "paddy"],
        "k": ["bacterial", "blight"], "cure": ["Drain the field"], "prev": ["Clean seed"],
    }]), encoding="utf-8")
    results = KnowledgeSearch(str(path)).search("धान में जीवाणु झुलसा कैसे रोकें?", crop="rice")
    assert results and results[0]["title"] == "Bacterial leaf blight"


def test_language_detection_supports_hindi_hinglish_and_english():
    assert detect_language("धान में झुलसा कैसे रोकें?") == "hi"
    assert detect_language("Dhaan mein jhulsa kaise rokein?") == "hinglish"
    assert detect_language("How do I manage rice blast?") == "en"


def test_validator_rejects_unsupported_region_and_chemical():
    evidence = [{"title": "Rice blast", "cause": None,
                 "treatment": ["Remove badly infected plants"], "prevention": ["Resistant varieties"]}]
    assert not answer_is_grounded(
        "Rice blast is a significant concern in Bihar.", evidence,
        "How do I treat rice blast?", region="Bihar",
    )
    assert not answer_is_grounded("Spray mancozeb at 2 ml/l.", evidence, "How do I treat rice blast?")


def test_validator_rejects_invented_cause():
    evidence = [{"title": "Rice blast", "cause": None, "treatment": [], "prevention": []}]
    assert not answer_is_grounded(
        "Rice blast is caused by a fungus.", evidence, "What causes rice blast?"
    )


def test_missing_evidence_answer_is_cautious():
    answer = render_evidence_answer([], "en")
    assert "no reliable matching record" in answer
    assert "KVK" in answer


def test_null_cause_is_explicit_in_deterministic_answer():
    answer = render_evidence_answer([{
        "title": "Rice blast", "cause": None,
        "treatment": ["Remove badly infected plants"],
        "prevention": ["Resistant varieties"], "quality": [], "source": "Local library",
    }])
    assert "not documented" in answer
    assert "Remove badly infected plants" in answer


def test_ollama_messages_include_bounded_history():
    history = [
        {"role": "user", "content": "Rice blast?"},
        {"role": "assistant", "content": "What stage is the crop?"},
    ]
    messages = build_messages("system", "follow-up", history)
    assert [item["role"] for item in messages] == ["system", "user", "assistant", "user"]
    assert messages[-1]["content"] == "follow-up"


def test_universal_notes_are_kept_when_crop_is_selected(tmp_path):
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps([
        {"n": "Nitrogen deficiency", "c": ["any"], "k": ["nitrogen", "yellowing"],
         "cure": ["Use a soil test"], "prev": ["Balanced nutrition"]},
        {"n": "Rice blast", "c": ["rice"], "k": ["blast"],
         "cure": ["Remove badly infected plants"], "prev": ["Resistant varieties"]},
    ]), encoding="utf-8")
    results = KnowledgeSearch(str(path)).search(
        "Rice leaves are yellowing", crop="rice"
    )
    assert results
    assert results[0]["title"] == "Nitrogen deficiency"


def test_no_evidence_is_not_reported_as_grounded():
    from agrivision_m1.assistant import Assistant

    # A no-evidence response is a safe fallback, not an evidence-backed answer.
    result = render_evidence_answer([], "en")
    assert "no reliable matching record" in result
    assert answer_is_grounded(result, [], "What is this disease?") is False


def test_ollama_cloud_detection_and_bearer_header(monkeypatch):
    from agrivision_m1.config import settings

    monkeypatch.setattr(settings, "ollama_api_key", "test-secret")
    assert OllamaClient._is_cloud("https://ollama.com") is True
    assert OllamaClient._is_cloud("http://ollama.com") is False
    assert OllamaClient._is_cloud("http://127.0.0.1:11434") is False
    assert OllamaClient._headers() == {"Authorization": "Bearer test-secret"}


def test_ollama_cloud_chat_url_variants():
    assert OllamaClient._chat_url("https://ollama.com") == "https://ollama.com/api/chat"
    assert OllamaClient._chat_url("https://ollama.com/api") == "https://ollama.com/api/chat"


def test_ollama_cloud_health_does_not_send_inference(monkeypatch):
    import asyncio
    from agrivision_m1.config import settings

    monkeypatch.setattr(settings, "ollama_base_url", "https://ollama.com")
    assert asyncio.run(OllamaClient().health()) is None


def test_ollama_cloud_missing_key_fails_before_network(monkeypatch):
    import asyncio
    import pytest
    from agrivision_m1.config import settings
    from agrivision_m1.ollama import LocalModelUnavailable

    monkeypatch.setattr(settings, "ollama_base_url", "https://ollama.com")
    monkeypatch.setattr(settings, "ollama_api_key", "")
    with pytest.raises(LocalModelUnavailable, match="OLLAMA_API_KEY is required"):
        asyncio.run(OllamaClient().chat("system", "hello"))
