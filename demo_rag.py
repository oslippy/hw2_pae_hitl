"""Завдання 3. Agentic RAG: якість пошуку в ChromaDB і рішення агента «база знань чи інший tool».

    python demo_rag.py              # обидві частини
    python demo_rag.py retrieval    # лише якість пошуку (без LLM, ~1 хв)
    python demo_rag.py agent        # лише рішення агента
    python demo_rag.py agent RAG-3  # один запит

Частина 1 рахує hit@1, hit@3 і MRR на 14 контрольних запитах для двох embedding-моделей
NVIDIA і типової моделі ChromaDB all-MiniLM-L6-v2, а також релевантність сторонніх запитів,
з якої обрано поріг RAG_MIN_RELEVANCE. Частина 2 дає агенту запити, де потрібна лише база
знань, лише інвентаризація або обидва джерела, і фіксує, які tools він обрав сам.
"""

import json
import sys

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

import config
import knowledge
from plan_execute import build_app, open_checkpointer, run_agent

# контрольні запити: запит → документ, який має знайтися першим
RETRIEVAL_EVAL = [
    ("Коли можна оновлювати прошивку в офісі Одеса?", "kb-01"),
    ("У які дні вікно обслуговування в ЦОД?", "kb-01"),
    ("Чи можна оновлювати мережу в новорічні свята?", "kb-02"),
    ("Що треба зробити перед оновленням прошивки і як відкотитися?", "kb-03"),
    ("Чи можна оновити обидва core-комутатори Києва за одну ніч?", "kb-04"),
    ("Хто погоджує оновлення прошивки на фаєрволі і за скільки днів подавати заявку?", "kb-05"),
    ("На що замінити FortiGate-60E?", "kb-06"),
    ("Які моделі затверджені на заміну застарілих комутаторів?", "kb-06"),
    ("Яку IP-адресу дати новій точці доступу в Одесі?", "kb-07"),
    ("Як назвати новий комутатор доступу у Львові?", "kb-08"),
    ("Де зберігаються резервні копії конфігурацій?", "kb-09"),
    ("Чи можна використовувати Telnet для керування комутатором?", "kb-10"),
    ("Точка доступу періодично втрачає зв'язок, що перевірити?", "kb-11"),
    ("Кому дзвонити, якщо впав увесь ЦОД?", "kb-12"),
]

# запити, на які в базі знань відповіді немає: їх релевантність має бути нижчою за поріг
OFF_TOPIC = [
    "Рецепт українського борщу",
    "Яка погода в Києві завтра?",
    "Скільки коштує квиток на потяг до Львова?",
    "Як налаштувати BGP на MikroTik?",
]

# кандидати на робочу embedding-модель (живі в API NVIDIA на грудень 2026)
EMBEDDING_CANDIDATES = ["nvidia/nemotron-3.5-embed-1b", "nvidia/nemotron-3.5-embed-8b"]

AGENT_CASES = [
    {
        "id": "RAG-1",
        "kind": "лише база знань",
        "query": "Хто погоджує оновлення прошивки на core-комутаторі і за скільки днів до робіт треба подати заявку?",
        "expect_rag": True,
        "expected_facts": ["CAB", "3 робочі"],
    },
    {
        "id": "RAG-2",
        "kind": "лише інвентаризація",
        "query": "Скільки вільних IP-адрес у мережі керування офісу Одеса і які перші три з них?",
        "expect_rag": False,
        "expected_facts": ["10.30.0.8", "10.30.0.9", "10.30.0.10"],
    },
    {
        "id": "RAG-3",
        "kind": "інвентаризація + база знань",
        "query": "Яку IP-адресу в мережі керування призначити новій точці доступу в офісі Одеса згідно зі стандартом компанії?",
        "expect_rag": True,
        # .8 і .9 вільні, але за стандартом kb-07 точкам доступу відведено .10–.19:
        # правильна будь-яка вільна адреса з цього діапазону
        "expected_facts": [],
        "expected_any": ["10.30.0.10", *(f"10.30.0.{i}" for i in range(14, 20))],
    },
    {
        "id": "RAG-4",
        "kind": "інвентаризація + база знань",
        "query": "Які пристрої офісу Одеса вже зняті з підтримки вендора і на які моделі їх замінити за політикою компанії?",
        "expect_rag": True,
        "expected_facts": ["odesa-fw01", "FortiGate-60F"],
    },
]


def evaluate_retrieval(key: str, name: str, embed_documents, embed_query) -> dict:
    """Проіндексувати документи в тимчасову колекцію ChromaDB і порахувати метрики."""
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    collection_name = f"eval_{key}"  # ChromaDB дозволяє в назві лише латиницю, цифри, '.', '_' і '-'
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(collection_name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})
    docs = knowledge.load_documents()
    texts = [knowledge._document_text(d) for d in docs]
    collection.add(ids=[d["id"] for d in docs], documents=texts, embeddings=embed_documents(texts))

    hits1 = hits3 = 0
    reciprocal = 0.0
    misses, relevant_scores = [], []
    for query, expected in RETRIEVAL_EVAL:
        found = collection.query(query_embeddings=[embed_query(query)], n_results=len(docs))
        ids = found["ids"][0]
        rank = ids.index(expected) + 1
        relevant_scores.append(1 - found["distances"][0][rank - 1])
        hits1 += rank == 1
        hits3 += rank <= 3
        reciprocal += 1 / rank
        if rank > 1:
            misses.append({"query": query, "expected": expected, "rank": rank, "top3": ids[:3]})
    off_topic = [
        1 - collection.query(query_embeddings=[embed_query(q)], n_results=1)["distances"][0][0] for q in OFF_TOPIC
    ]
    n = len(RETRIEVAL_EVAL)
    return {
        "config": name, "hit@1": f"{hits1}/{n}", "hit@3": f"{hits3}/{n}", "mrr": round(reciprocal / n, 3),
        # релевантність правильного документа і найкращого документа для стороннього запиту
        "relevant_min": round(min(relevant_scores), 3), "off_topic_max": round(max(off_topic), 3),
        "misses": misses,
    }


def run_retrieval() -> list[dict]:
    print(f"Частина 1. Якість пошуку: {len(RETRIEVAL_EVAL)} контрольних запитів, {len(knowledge.load_documents())} документів\n")
    rows = []
    for model in EMBEDDING_CANDIDATES:
        emb = NVIDIAEmbeddings(model=model, truncate="END")
        label = model + (" (робоча)" if model == config.EMBEDDING_MODEL else "")
        rows.append(evaluate_retrieval(model.split("/")[-1].replace(".", "_"), label, emb.embed_documents, emb.embed_query))
    minilm = DefaultEmbeddingFunction()
    rows.append(evaluate_retrieval("minilm", "all-MiniLM-L6-v2 (типова ChromaDB)",
                                   lambda texts: minilm(texts), lambda q: minilm([q])[0]))
    for row in rows:
        print(f"{row['config']:42s} hit@1 {row['hit@1']:6s} hit@3 {row['hit@3']:6s} MRR {row['mrr']:<6} "
              f"правильний док. ≥ {row['relevant_min']}, сторонні запити ≤ {row['off_topic_max']}")
        for miss in row["misses"]:
            print(f"    {miss['query']} → {miss['top3']} (очікувався {miss['expected']}, позиція {miss['rank']})")
    return rows


def run_agent_cases(ids: list[str]) -> list[dict]:
    print("\nЧастина 2. Чи вирішує агент сам, коли звертатися до бази знань\n")
    app = build_app(open_checkpointer())
    rows = []
    for case in [c for c in AGENT_CASES if c["id"] in ids] or AGENT_CASES:
        thread_id = f"demo-{case['id'].lower()}"
        app.checkpointer.delete_thread(thread_id)
        print(f"\n{'=' * 80}\n{case['id']} ({case['kind']}) | thread_id={thread_id}\nЗапит: {case['query']}")
        summary = run_agent(app, case["query"], thread_id, decide=lambda r: {"decision": "reject", "reason": "демо RAG"})
        planned_tools = [step.rsplit("[", 1)[-1].rstrip("]") for step in summary["initial_plan"]]
        used_rag = "search_knowledge" in summary["tools_used"]
        answer = (summary["final_answer"] or "").lower()
        missing = [f for f in case["expected_facts"] if f.lower() not in answer]
        if case.get("expected_any") and not any(f.lower() in answer for f in case["expected_any"]):
            missing.append("одне з: " + ", ".join(case["expected_any"]))
        rag_queries = [
            {"query": c["args"].get("query"), "found": c.get("found")}
            for e in summary["events"] if e["node"] == "executor" for c in e["tool_calls"] if c["tool"] == "search_knowledge"
        ]
        row = {
            "id": case["id"],
            "kind": case["kind"],
            "planned_tools": planned_tools,
            "tools_used": summary["tools_used"],
            "used_rag": used_rag,
            "rag_decision_correct": used_rag == case["expect_rag"],
            "rag_queries": rag_queries,
            "missing_facts": missing,
            "duration_s": summary["duration_s"],
        }
        rows.append(row)
        (config.RESULTS_DIR / f"rag_{case['id']}.json").write_text(
            json.dumps({**case, **summary, "check": row}, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        print(f"\nRAG використано: {used_rag} (очікувалось {case['expect_rag']}); "
              f"факти: {'усі на місці' if not missing else 'бракує ' + ', '.join(missing)}")

    print(f"\n{'=' * 80}\nЗведення")
    for r in rows:
        print(f"{r['id']} {r['kind']:28s} план {r['planned_tools']} → фактично {r['tools_used']}; "
              f"RAG {'✓' if r['rag_decision_correct'] else '✗'}; {r['duration_s']} с")
    return rows


def main() -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "retrieval"):
        rows = run_retrieval()
        (config.RESULTS_DIR / "rag_retrieval.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if mode in ("all", "agent"):
        rows = run_agent_cases(sys.argv[2:])
        path = config.RESULTS_DIR / "rag_agent_summary.json"
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        merged = {r["id"]: r for r in existing} | {r["id"]: r for r in rows}
        path.write_text(json.dumps(sorted(merged.values(), key=lambda r: r["id"]), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
