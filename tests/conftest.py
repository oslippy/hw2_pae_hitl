"""Спільні фікстури: скриптована LLM, фейкові embeddings, тимчасові файли, фіксований час."""

import re
import socket
import zlib
from datetime import datetime

import pytest
from langchain_core.messages import AIMessage

import config
import knowledge
import plan_execute
import tools
from plan_execute import Plan, PlanStep, ReplanDecision, build_app, open_checkpointer

FIXED_NOW = datetime(2026, 12, 1, 12, 0)
WINDOW = "2026-12-05 22:00"  # субота, вікно офісу Одеса


class FakeEmbeddings:
    """Детермінований замінник NVIDIAEmbeddings: «мішок слів», захешований у вектор."""

    dim = 1024

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(token.encode("utf-8")) % self.dim] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class ScriptedLLM:
    """Фейкова LLM: повертає заздалегідь задані відповіді по черзі.

    plans / decisions — відповіді with_structured_output(Plan / ReplanDecision),
    messages — відповіді executor (AIMessage з tool_calls або з текстом підсумку).
    Усі вхідні повідомлення зберігаються в inputs, щоб перевіряти, що бачила модель.
    """

    def __init__(self, plans=(), decisions=(), messages=()):
        self.queues = {"Plan": list(plans), "ReplanDecision": list(decisions), "chat": list(messages)}
        self.inputs: list[tuple[str, list]] = []

    def _next(self, kind: str, messages):
        self.inputs.append((kind, messages))
        if not self.queues[kind]:
            raise AssertionError(f"Скриптована LLM: закінчились відповіді типу {kind}")
        return self.queues[kind].pop(0)

    def with_structured_output(self, schema, **kwargs):
        llm = self

        class Structured:
            def invoke(self, messages):
                return llm._next(schema.__name__, messages)

        return Structured()

    def bind_tools(self, tools_, **kwargs):
        return self

    def invoke(self, messages):
        return self._next("chat", messages)

    def inputs_of(self, kind: str) -> list[list]:
        return [messages for k, messages in self.inputs if k == kind]


def make_plan(*steps: tuple[str, str]) -> Plan:
    return Plan(goal="Тестова ціль", steps=[PlanStep(description=d, tool=t) for d, t in steps])


def make_decision(action: str, **kwargs) -> ReplanDecision:
    return ReplanDecision(reasoning=f"тест: {action}", action=action, **kwargs)


def tool_call(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def upgrade_call(**overrides) -> AIMessage:
    args = {"hostname": "odesa-core-sw01", "target_version": "17.12.4", "window_start": WINDOW, "reason": "Застаріла прошивка"}
    return tool_call("schedule_firmware_upgrade", {**args, **overrides}, call_id="call-upgrade")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("Тести не мають звертатися до мережі")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


@pytest.fixture
def fake_knowledge(tmp_path, monkeypatch):
    """База знань у тимчасовій ChromaDB з фейковими embeddings."""
    monkeypatch.setattr(config, "CHROMA_PATH", tmp_path / "chroma_db")
    monkeypatch.setattr(knowledge, "get_embeddings", FakeEmbeddings)
    knowledge.get_collection.cache_clear()
    yield
    knowledge.get_collection.cache_clear()


@pytest.fixture(autouse=True)
def fixed_now(monkeypatch):
    monkeypatch.setattr(tools, "now", lambda: FIXED_NOW)


@pytest.fixture
def change_log(tmp_path, monkeypatch):
    path = tmp_path / "change_requests.json"
    monkeypatch.setattr(config, "CHANGE_REQUESTS_PATH", path)
    return path


@pytest.fixture
def scripted_llm():
    def install(**kwargs) -> ScriptedLLM:
        llm = ScriptedLLM(**kwargs)
        plan_execute.set_llm(llm)
        return llm

    yield install
    plan_execute.set_llm(None)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "agent_state.db"


@pytest.fixture
def app(db_path):
    saver = open_checkpointer(db_path)
    yield build_app(saver)
    saver.conn.close()
