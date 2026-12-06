"""База знань NetCorp у ChromaDB та RAG-інструмент search_knowledge.

Документи (внутрішні регламенти мережевого відділу) лежать у data/knowledge_base.json.
Embeddings рахує NVIDIAEmbeddings (langchain_nvidia_ai_endpoints), а ChromaDB
зберігає їх на диску (chromadb.PersistentClient), тож документи індексуються один раз.
Якщо файл бази знань або embedding-модель змінились — колекцію буде перебудовано.

    python knowledge.py                     # проіндексувати й показати кілька пошуків
    python knowledge.py "мораторій на зміни" # довільний запит
"""

import hashlib
import json
import sys
import warnings
from functools import lru_cache

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from langchain_core.tools import tool
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from pydantic import Field, field_validator

import config
from tools import ToolInput, _dump

# пакет ще не знає тип нових embed-моделей nemotron-3.5
warnings.filterwarnings("ignore", message=r"Found nvidia/nemotron-3\.5-embed.*type is unknown")


def load_documents() -> list[dict]:
    with config.KNOWLEDGE_PATH.open(encoding="utf-8") as f:
        return json.load(f)["documents"]


def _document_text(doc: dict) -> str:
    # назва документа теж несе зміст, тому індексуємо її разом з текстом
    return f"{doc['title']}\n{doc['text']}"


def _knowledge_hash(docs: list[dict]) -> str:
    """Відбиток бази знань і embedding-моделі: якщо зміниться хоч щось — переіндексуємо."""
    payload = json.dumps([docs, config.EMBEDDING_MODEL], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@lru_cache(maxsize=1)
def get_embeddings() -> NVIDIAEmbeddings:
    # embed_documents і embed_query передають моделі різний input_type (passage / query),
    # тож запит і документ кодуються кожен у своєму режимі
    return NVIDIAEmbeddings(model=config.EMBEDDING_MODEL, truncate="END")


@lru_cache(maxsize=1)
def get_collection() -> chromadb.Collection:
    """Відкрити колекцію з диска, а якщо її немає чи вона застаріла — створити й заповнити."""
    client = chromadb.PersistentClient(path=str(config.CHROMA_PATH), settings=Settings(anonymized_telemetry=False))
    docs = load_documents()
    kb_hash = _knowledge_hash(docs)

    try:
        # embedding_function=None: вектори рахуємо самі через NVIDIAEmbeddings
        collection = client.get_collection(config.CHROMA_COLLECTION, embedding_function=None)
        if (collection.metadata or {}).get("kb_hash") == kb_hash and collection.count() == len(docs):
            return collection
        client.delete_collection(config.CHROMA_COLLECTION)
    except NotFoundError:
        pass

    collection = client.create_collection(
        config.CHROMA_COLLECTION,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"kb_hash": kb_hash, "embedding_model": config.EMBEDDING_MODEL},
    )
    texts = [_document_text(doc) for doc in docs]
    collection.add(
        ids=[doc["id"] for doc in docs],
        documents=texts,
        embeddings=get_embeddings().embed_documents(texts),
        metadatas=[{"title": doc["title"], "category": doc["category"]} for doc in docs],
    )
    return collection


def search(query: str, top_k: int = config.RAG_TOP_K) -> list[dict]:
    """Семантичний пошук: топ-k документів з оцінкою релевантності (косинусна схожість)."""
    collection = get_collection()
    found = collection.query(
        query_embeddings=[get_embeddings().embed_query(query)],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for doc_id, text, meta, distance in zip(
        found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0]
    ):
        results.append({
            "id": doc_id,
            "title": meta["title"],
            "category": meta["category"],
            "relevance": round(1 - distance, 3),
            # назва вже є окремим полем, у тексті лишаємо лише зміст
            "text": text.split("\n", 1)[1] if "\n" in text else text,
        })
    return results


class SearchKnowledgeInput(ToolInput):
    """Параметри пошуку в базі знань."""

    query: str = Field(
        description="Пошуковий запит природною мовою про правила компанії, напр. 'вікно обслуговування офіс Одеса'",
    )
    top_k: int = Field(default=config.RAG_TOP_K, description="Скільки документів повернути (1–5)")

    @field_validator("query")
    @classmethod
    def check_query(cls, v: str) -> str:
        if not 3 <= len(v) <= 300:
            raise ValueError(f"Запит має містити 3–300 символів, отримано {len(v)}")
        return v

    @field_validator("top_k")
    @classmethod
    def check_top_k(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError(f"top_k має бути від 1 до 5, отримано {v}")
        return v


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str, top_k: int = config.RAG_TOP_K) -> str:
    """Пошук у базі знань NetCorp: внутрішні регламенти та політики мережевого відділу.

    Використовуйте, коли потрібні ПРАВИЛА компанії, а не дані про конкретні пристрої:
      - вікна обслуговування і мораторій на зміни (коли можна виконувати роботи);
      - процедура оновлення прошивки, класифікація й погодження змін (CAB, RFC);
      - резервовані пари пристроїв і що не можна оновлювати одночасно;
      - політика заміни обладнання та затверджені моделі на заміну;
      - стандарти IP-адресації (які діапазони під які пристрої) та імен пристроїв;
      - резервне копіювання, безпека, Wi-Fi, ескалація інцидентів.
    Цих правил немає в інвентаризації, і їх не можна вгадати із загальних знань.
    НЕ використовуйте для фактів про пристрої (IP, прошивка, гарантія, вільні адреси) —
    для цього є search_devices, get_device_details, get_subnet_usage, check_lifecycle.
    Повертає до top_k документів з назвою, id (kb-NN) і релевантністю від 0 до 1.

    Приклади:
      - «Коли вікно обслуговування в офісі Одеса?» → query="вікно обслуговування офіс Одеса"
      - «На що замінити FortiGate-60E?» → query="затверджена модель на заміну FortiGate-60E"
    """
    found = search(query, top_k)
    relevant = [doc for doc in found if doc["relevance"] >= config.RAG_MIN_RELEVANCE]
    result: dict = {"query": query, "results": relevant}
    if not relevant:
        best = found[0] if found else None
        result["note"] = (
            "У базі знань немає документів, релевантних запиту"
            + (f" (найближчий: {best['id']} «{best['title']}», релевантність {best['relevance']})" if best else "")
            + ". Не вигадуйте правило — повідомте, що його немає в регламентах."
        )
    return _dump(result)


if __name__ == "__main__":
    collection = get_collection()
    print(f"Колекція '{collection.name}': {collection.count()} документів, embeddings: {config.EMBEDDING_MODEL}\n")
    queries = sys.argv[1:] or [
        "Коли можна оновлювати прошивку в офісі Одеса?",
        "На що замінити FortiGate-60E?",
        "Яку IP-адресу дати новій точці доступу?",
        "Чи можна оновити обидва core-комутатори Києва за одну ніч?",
        "Рецепт борщу",
    ]
    for q in queries:
        print(f"Запит: {q}")
        for doc in search(q):
            print(f"  {doc['relevance']:.3f}  {doc['id']}  {doc['title']}")
        print()
