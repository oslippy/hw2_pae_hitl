"""Налаштування агента: модель, шляхи до файлів і ліміти."""

from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# NVIDIA_API_KEY читається з оточення або з файлу .env (він у .gitignore)
load_dotenv(BASE_DIR / ".env")

# ── LLM: NVIDIA AI Endpoints (build.nvidia.com) ──────────────────
# Каталог моделей швидко змінюється, багато моделей з таблиці пакета вже виведено
# з експлуатації (410 Gone). На грудень 2026 tool calling і structured output на наших
# промптах працюють у nemotron-3.5-super-vl-120b-a12b і nemotron-3-ultra-550b-a55b (повільніша).
LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
LLM_TEMPERATURE = 0.2
LLM_SEED = 42
# модель спершу міркує, і міркування входять у ліміт: типових 1024 токенів
# не вистачає на план чи фінальний звіт (пакет сам ставить їй 8192)
LLM_MAX_TOKENS = 8192
# скільки разів повторити запит, якщо structured output не розібрався або API дав збій
LLM_ATTEMPTS = 3

# ── Persistence ──────────────────────────────────────────────────
# файл, а не :memory:, щоб стан переживав перезапуск процесу
STATE_DB_PATH = BASE_DIR / "agent_state.db"

# ── База знань (ChromaDB) ────────────────────────────────────────
KNOWLEDGE_PATH = BASE_DIR / "data" / "knowledge_base.json"
CHROMA_PATH = BASE_DIR / "chroma_db"
CHROMA_COLLECTION = "netcorp_knowledge"
# all-MiniLM-L6-v2 (типова модель ChromaDB) навчена лише на англійській,
# тому для українських документів беремо багатомовну модель NVIDIA (вибір — у demo_rag.py)
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
RAG_TOP_K = 3
# нижче цієї косинусної схожості документ вважається нерелевантним. Правильні документи
# мають ≥ 0.20, а сторонні запити — до 0.31, тож поріг відсікає лише зовсім сторонні
# (див. demo_rag.py retrieval); рішення в сірій зоні лишається за LLM
RAG_MIN_RELEVANCE = 0.15

# ── Журнал ризикових дій ─────────────────────────────────────────
CHANGE_REQUESTS_PATH = BASE_DIR / "data" / "change_requests.json"

# ── Ліміти Plan-and-Execute ──────────────────────────────────────
MAX_PLAN_STEPS = 6  # скільки кроків може містити план
MAX_EXECUTED_STEPS = 8  # скільки кроків агент виконає загалом (з урахуванням перепланувань)
MAX_REPLANS = 3  # скільки разів replanner може змінити план
MAX_TOOL_ROUNDS = 3  # скільки раундів викликів tools дозволено в межах одного кроку
GRAPH_RECURSION_LIMIT = 60

RESULTS_DIR = BASE_DIR / "results"
