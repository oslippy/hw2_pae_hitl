"""SqliteSaver: стан у файлі, відновлення після «падіння» процесу, незалежність thread_id."""

import sqlite3

import pytest
from langchain_core.messages import AIMessage

from conftest import make_decision, make_plan
from plan_execute import build_app, make_config, open_checkpointer, run_agent, stream_run


class SimulatedCrash(Exception):
    pass


def three_step_script(scripted_llm):
    return scripted_llm(
        plans=[make_plan(("Крок A", "none"), ("Крок B", "none"), ("Крок C", "none"))],
        messages=[AIMessage("результат A"), AIMessage("результат B"), AIMessage("результат C")],
        decisions=[make_decision("continue"), make_decision("continue"), make_decision("finish", final_answer="Усе виконано")],
    )


def crash_after_executor_steps(n: int):
    seen = []

    def on_node(node, data):
        if node == "executor":
            seen.append(node)
            if len(seen) == n:
                raise SimulatedCrash

    return on_node


def test_state_is_restored_after_crash(db_path, scripted_llm):
    llm = three_step_script(scripted_llm)
    cfg = make_config("session-crash")

    first = open_checkpointer(db_path)
    app = build_app(first)
    with pytest.raises(SimulatedCrash):
        stream_run(app, {"messages": [("user", "Зроби три кроки")]}, cfg, verbose=False, on_node=crash_after_executor_steps(2))
    first.conn.close()

    # «перезапуск»: нове з'єднання, новий скомпільований граф
    second = open_checkpointer(db_path)
    app = build_app(second)
    snapshot = app.get_state(cfg)
    assert snapshot.next == ("replanner",)
    assert snapshot.values["current_step"] == 2
    assert snapshot.values["results"] == ["Крок 1 (Крок A [none]): результат A", "Крок 2 (Крок B [none]): результат B"]

    app.invoke(None, cfg)  # продовжити з checkpoint
    values = app.get_state(cfg).values
    assert values["completed"] and values["final_answer"] == "Усе виконано"
    assert values["current_step"] == 3
    # planner не запускався вдруге, а виконані кроки не повторювались
    assert len(llm.inputs_of("Plan")) == 1
    assert len(llm.inputs_of("chat")) == 3
    second.conn.close()


def test_threads_are_independent(app, scripted_llm):
    scripted_llm(
        plans=[make_plan(("Київ", "none")), make_plan(("Одеса", "none"), ("Одеса 2", "none"))],
        messages=[AIMessage("київ ok"), AIMessage("одеса ok")],
        decisions=[make_decision("finish", final_answer="Київ"), make_decision("continue")],
    )
    run_agent(app, "Питання про Київ", "session-kyiv", decide=None, verbose=False)
    # другий thread зупиняємо після першого кроку
    with pytest.raises(SimulatedCrash):
        stream_run(app, {"messages": [("user", "Питання про Одесу")]}, make_config("session-odesa"),
                   verbose=False, on_node=crash_after_executor_steps(1))

    kyiv = app.get_state(make_config("session-kyiv")).values
    odesa = app.get_state(make_config("session-odesa")).values
    assert kyiv["plan"] == ["Київ [none]"] and kyiv["completed"]
    assert odesa["plan"] == ["Одеса [none]", "Одеса 2 [none]"] and not odesa["completed"]
    assert [m.content for m in kyiv["messages"] if m.type == "human"] == ["Питання про Київ"]
    assert app.get_state(make_config("session-unknown")).values == {}


def test_checkpoints_are_written_to_sqlite_file(app, scripted_llm, db_path):
    scripted_llm(
        plans=[make_plan(("Крок", "none"))],
        messages=[AIMessage("ok")],
        decisions=[make_decision("finish", final_answer="ok")],
    )
    run_agent(app, "q", "session-file", decide=None, verbose=False)

    assert db_path.exists() and db_path.stat().st_size > 0
    with sqlite3.connect(db_path) as conn:
        threads = {row[0] for row in conn.execute("SELECT DISTINCT thread_id FROM checkpoints")}
        count = conn.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = 'session-file'").fetchone()[0]
    assert "session-file" in threads
    # checkpoint після кожного вузла: вхід, planner, executor, replanner
    assert count >= 4
