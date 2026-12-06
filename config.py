"""Налаштування агента: модель, шляхи до файлів і ліміти."""

from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
LLM_TEMPERATURE = 0.2
LLM_SEED = 42
# модель міркує перед відповіддю, і міркування входять у ліміт токенів
LLM_MAX_TOKENS = 8192
LLM_ATTEMPTS = 3

STATE_DB_PATH = BASE_DIR / "agent_state.db"

KNOWLEDGE_PATH = BASE_DIR / "data" / "knowledge_base.json"
CHROMA_PATH = BASE_DIR / "chroma_db"
CHROMA_COLLECTION = "netcorp_knowledge"
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
RAG_TOP_K = 3
RAG_MIN_RELEVANCE = 0.15

CHANGE_REQUESTS_PATH = BASE_DIR / "data" / "change_requests.json"

MAX_PLAN_STEPS = 6
MAX_EXECUTED_STEPS = 8  # з урахуванням перепланувань
MAX_REPLANS = 3
MAX_TOOL_ROUNDS = 3  # раундів викликів tools у межах одного кроку
GRAPH_RECURSION_LIMIT = 60

RESULTS_DIR = BASE_DIR / "results"
