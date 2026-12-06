"""База знань і search_knowledge."""

import json
import re

import pytest
from pydantic import ValidationError

import config
import knowledge
from knowledge import SearchKnowledgeInput, search_knowledge


def test_knowledge_base_has_at_least_8_meaningful_documents():
    docs = knowledge.load_documents()
    assert len(docs) >= 8
    assert len({d["id"] for d in docs}) == len(docs)
    for doc in docs:
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", doc["text"]) if s]
        assert 2 <= len(sentences) <= 5, f"{doc['id']}: {len(sentences)} речень"
        assert doc["title"] and doc["category"]


def test_search_knowledge_has_rag_oriented_docstring():
    # саме з опису LLM вирішує, коли звертатися до бази знань
    description = search_knowledge.description
    assert "ПРАВИЛА компанії" in description and "НЕ використовуйте" in description
    for name, field in SearchKnowledgeInput.model_fields.items():
        assert field.description, f"{name} без description"


@pytest.mark.parametrize("kwargs", [{"query": "ок"}, {"query": "вікно", "top_k": 0}])
def test_search_knowledge_rejects_invalid_input(kwargs):
    with pytest.raises(ValidationError):
        SearchKnowledgeInput(**kwargs)


@pytest.mark.parametrize(
    ("query", "expected_id"),
    [
        ("вікно обслуговування ЦОД", "kb-01"),
        ("затверджені моделі на заміну FortiGate-60E", "kb-06"),
    ],
)
def test_search_returns_most_similar_document_first(fake_knowledge, query, expected_id):
    assert knowledge.search(query)[0]["id"] == expected_id


def test_search_knowledge_tool_returns_top3_json(fake_knowledge):
    data = json.loads(search_knowledge.invoke({"query": "мораторій на планові зміни"}))
    assert 1 <= len(data["results"]) <= 3
    assert data["results"][0]["id"] == "kb-02"
    assert "22 грудня до 9 січня" in data["results"][0]["text"]
    relevances = [doc["relevance"] for doc in data["results"]]
    assert relevances == sorted(relevances, reverse=True)
    assert min(relevances) >= config.RAG_MIN_RELEVANCE


def test_irrelevant_query_returns_note_instead_of_documents(fake_knowledge):
    data = json.loads(search_knowledge.invoke({"query": "Рецепт українського борщу"}))
    assert data["results"] == []
    assert "немає документів" in data["note"]


def test_collection_is_persisted_and_rebuilt_when_knowledge_changes(fake_knowledge, monkeypatch):
    collection = knowledge.get_collection()
    assert collection.count() == len(knowledge.load_documents())
    assert (config.CHROMA_PATH / "chroma.sqlite3").exists()

    # зміна бази знань → інший хеш → колекцію перебудовано
    trimmed = knowledge.load_documents()[:8]
    monkeypatch.setattr(knowledge, "load_documents", lambda: trimmed)
    knowledge.get_collection.cache_clear()
    assert knowledge.get_collection().count() == 8
