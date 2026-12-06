"""Human-in-the-Loop: interrupt() перед ризиковою дією та сценарії approve / reject / edit."""

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

import inventory as inv
from conftest import WINDOW, make_decision, make_plan, upgrade_call
from hitl import normalize_decision
from plan_execute import build_app, make_config, open_checkpointer, run_agent

QUERY = "Заплануй оновлення прошивки odesa-core-sw01"


def install_upgrade_script(scripted_llm, final_answer: str = "Готово", **message_overrides):
    """План з одного кроку: executor пропонує ризикову дію, replanner завершує."""
    return scripted_llm(
        plans=[make_plan(("Запланувати оновлення odesa-core-sw01", "schedule_firmware_upgrade"))],
        messages=[upgrade_call(**message_overrides)],
        decisions=[make_decision("finish", final_answer=final_answer)],
    )


def test_interrupt_stops_graph_before_risky_action(app, scripted_llm, change_log):
    install_upgrade_script(scripted_llm)
    summary = run_agent(app, QUERY, "t-stop", decide=None, verbose=False)

    snapshot = app.get_state(make_config("t-stop"))
    assert summary["interrupted"] and not summary["completed"]
    assert snapshot.next == ("human_approval",)
    # дію ще не виконано: журнал заявок порожній, крок не зараховано
    assert inv.load_change_requests() == []
    assert snapshot.values["current_step"] == 0
    assert snapshot.values["pending_action"]["tool"] == "schedule_firmware_upgrade"

    request = snapshot.interrupts[0].value
    assert request["type"] == "approval_request"
    assert request["args"] == {"hostname": "odesa-core-sw01", "target_version": "17.12.4", "window_start": WINDOW, "reason": "Застаріла прошивка"}
    details = request["details"]
    assert (details["current_version"], details["target_version"], details["weekday"]) == ("17.9.4a", "17.12.4", "субота")
    assert details["impacted_neighbors"] == ["odesa-fw01", "odesa-acc-sw01"]
    assert details["risk"] == "високий"
    assert "ПОТРІБНЕ ПІДТВЕРДЖЕННЯ" in request["message"] and "17.9.4a → 17.12.4" in request["message"]


def test_approve_executes_tool(app, scripted_llm, change_log):
    llm = install_upgrade_script(scripted_llm, final_answer="Оновлення заплановано")
    summary = run_agent(app, QUERY, "t-approve", decide=lambda request: {"decision": "approve"}, verbose=False)

    records = inv.load_change_requests()
    assert len(records) == 1
    assert records[0]["id"].startswith("CHG-") and records[0]["window_start"] == WINDOW
    assert records[0]["from_version"] == "17.9.4a" and records[0]["to_version"] == "17.12.4"
    assert summary["completed"] and summary["current_step"] == 1
    approval = next(e for e in summary["events"] if e["node"] == "human_approval")
    assert approval["status"] == "executed"
    assert records[0]["id"] in summary["results"][0]
    # replanner отримав результат виконання
    assert records[0]["id"] in llm.inputs_of("ReplanDecision")[0][1].content


def test_reject_does_not_execute_and_agent_handles_refusal(app, scripted_llm, change_log):
    llm = install_upgrade_script(scripted_llm, final_answer="Оновлення не заплановано: оператор відхилив дію")
    reason = "Офіс працює в суботу"
    summary = run_agent(app, QUERY, "t-reject", decide=lambda request: {"decision": "reject", "reason": reason}, verbose=False)

    assert inv.load_change_requests() == []
    approval = next(e for e in summary["events"] if e["node"] == "human_approval")
    assert approval["status"] == "rejected" and approval["executed_args"] is None
    assert "ВІДХИЛИВ" in summary["results"][0] and reason in summary["results"][0]
    # агент не зупиняється, а передає відмову в replanner, який формує відповідь
    replanner_input = llm.inputs_of("ReplanDecision")[0][1].content
    assert "ВІДХИЛИВ" in replanner_input and "Дію НЕ виконано" in replanner_input
    assert summary["completed"] and "відхилив" in summary["final_answer"]


def test_edit_executes_with_changed_args(app, scripted_llm, change_log):
    install_upgrade_script(scripted_llm)
    edited_window = "2026-12-12 22:00"
    summary = run_agent(
        app, QUERY, "t-edit",
        decide=lambda request: {"decision": "edit", "args": {"window_start": edited_window}},
        verbose=False,
    )

    records = inv.load_change_requests()
    assert len(records) == 1 and records[0]["window_start"] == edited_window
    approval = next(e for e in summary["events"] if e["node"] == "human_approval")
    assert approval["status"] == "executed_with_edits"
    assert approval["proposed_args"]["window_start"] == WINDOW
    assert approval["executed_args"]["window_start"] == edited_window


def test_edit_with_invalid_args_is_not_executed(app, scripted_llm, change_log):
    install_upgrade_script(scripted_llm)
    summary = run_agent(
        app, QUERY, "t-edit-bad",
        decide=lambda request: {"decision": "edit", "args": {"target_version": "99.1"}},
        verbose=False,
    )

    assert inv.load_change_requests() == []
    approval = next(e for e in summary["events"] if e["node"] == "human_approval")
    assert approval["status"] == "edit_rejected"
    assert "не затверджена" in approval["result"]


def test_invalid_risky_call_is_not_sent_to_human(app, scripted_llm, change_log):
    llm = scripted_llm(
        plans=[make_plan(("Запланувати оновлення odesa-core-sw01", "schedule_firmware_upgrade"))],
        messages=[upgrade_call(target_version="17.15.1"), AIMessage("Версія 17.15.1 не затверджена, оновлення не заплановано")],
        decisions=[make_decision("finish", final_answer="Не заплановано")],
    )
    asked = []
    summary = run_agent(app, QUERY, "t-invalid-risky", decide=lambda r: asked.append(r) or {"decision": "approve"}, verbose=False)

    assert asked == [] and not summary["interrupted"]
    assert inv.load_change_requests() == []
    error = next(m for m in llm.inputs_of("chat")[1] if isinstance(m, ToolMessage))
    assert "не затверджена" in json.loads(error.content)["error"]


def test_risky_call_outside_its_step_is_blocked(app, scripted_llm, change_log):
    # модель «забігає наперед» і пробує запланувати оновлення на кроці перевірки
    scripted_llm(
        plans=[make_plan(("Перевірити життєвий цикл odesa-core-sw01", "check_lifecycle"))],
        messages=[upgrade_call(), AIMessage("Прошивка застаріла, оновлення буде окремим кроком")],
        decisions=[make_decision("finish", final_answer="ok")],
    )
    asked = []
    summary = run_agent(app, QUERY, "t-blocked", decide=lambda r: asked.append(r) or {"decision": "approve"}, verbose=False)

    assert asked == [] and inv.load_change_requests() == []
    assert summary["events"][1]["tool_calls"][0]["status"] == "blocked_by_plan"


def test_interrupt_survives_process_restart(db_path, scripted_llm, change_log):
    llm = install_upgrade_script(scripted_llm)
    first = open_checkpointer(db_path)
    run_agent(build_app(first), QUERY, "t-restart", decide=None, verbose=False)
    first.conn.close()  # «процес завершився»

    # новий процес: нове з'єднання з тим самим файлом
    second = open_checkpointer(db_path)
    app = build_app(second)
    snapshot = app.get_state(make_config("t-restart"))
    assert snapshot.next == ("human_approval",)
    assert snapshot.interrupts[0].value["args"]["hostname"] == "odesa-core-sw01"

    app.invoke(Command(resume={"decision": "approve"}), make_config("t-restart"))
    assert len(inv.load_change_requests()) == 1
    assert app.get_state(make_config("t-restart")).values["completed"]
    # LLM executor викликали один раз: після resume вузол human_approval не повторює виклик моделі
    assert len(llm.inputs_of("chat")) == 1
    second.conn.close()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"approved": True}, "approve"),  # формат із прикладу в завданні
        ({"approved": False, "reason": "дорого"}, "reject"),
        ({"decision": "edit"}, "reject"),  # edit без параметрів — нічого не виконуємо
        ({"decision": "maybe"}, "reject"),
    ],
)
def test_normalize_decision(raw, expected):
    assert normalize_decision(raw)["decision"] == expected
