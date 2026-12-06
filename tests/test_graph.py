"""Логіка Plan-and-Execute графа на скриптованій LLM (без звернень до API)."""

from langchain_core.messages import AIMessage, ToolMessage

import config
from conftest import make_decision, make_plan, tool_call
from plan_execute import Plan, ReplanDecision, build_graph, run_agent


def test_graph_has_planner_executor_replanner_and_approval_nodes():
    nodes = set(build_graph().nodes)
    assert {"planner", "executor", "replanner", "human_approval"} <= nodes


def test_structured_output_models_have_field_descriptions():
    # with_structured_output передає моделі JSON-схему, опис кожного поля — частина промпту
    for model in (Plan, ReplanDecision):
        for name, field in model.model_fields.items():
            assert field.description, f"{model.__name__}.{name} без description"
    assert set(ReplanDecision.model_fields["action"].annotation.__args__) == {"continue", "replan", "finish"}


def test_steps_are_executed_in_order_with_tools(app, scripted_llm):
    llm = scripted_llm(
        plans=[make_plan(("Картка kyiv-fw01", "get_device_details"), ("Життєвий цикл kyiv-fw01", "check_lifecycle"))],
        messages=[
            tool_call("get_device_details", {"hostname": "kyiv-fw01"}),
            AIMessage("IP керування kyiv-fw01 — 10.10.0.13"),
            tool_call("check_lifecycle", {"hostnames": ["kyiv-fw01"]}),
            AIMessage("Прошивка 7.4.5 актуальна"),
        ],
        decisions=[make_decision("continue"), make_decision("finish", final_answer="IP 10.10.0.13, прошивка 7.4.5")],
    )
    summary = run_agent(app, "Яка IP і прошивка у kyiv-fw01?", "t-order", decide=None, verbose=False)

    assert summary["completed"]
    assert summary["final_answer"] == "IP 10.10.0.13, прошивка 7.4.5"
    assert summary["current_step"] == 2
    assert summary["tools_used"] == ["get_device_details", "check_lifecycle"]
    assert [e["node"] for e in summary["events"]] == ["planner", "executor", "replanner", "executor", "replanner"]
    assert summary["results"][0].startswith("Крок 1 (Картка kyiv-fw01 [get_device_details]): IP керування")

    # executor передав моделі справжній результат tool
    second_call = llm.inputs_of("chat")[1]
    tool_message = next(m for m in second_call if isinstance(m, ToolMessage))
    assert '"mgmt_ip": "10.10.0.13"' in tool_message.content
    # executor другого кроку бачить результат першого
    assert "10.10.0.13" in llm.inputs_of("chat")[2][1].content


def test_replan_keeps_done_steps_and_replaces_the_rest(app, scripted_llm):
    scripted_llm(
        plans=[make_plan(("Картка kyiv-core-sw03", "get_device_details"), ("Перевірити прошивку kyiv-core-sw03", "check_lifecycle"))],
        messages=[
            tool_call("get_device_details", {"hostname": "kyiv-core-sw03"}),
            AIMessage("kyiv-core-sw03 не знайдено, схожі: kyiv-core-sw01, kyiv-core-sw02"),
            AIMessage("Обидва core-комутатори перевірено"),
        ],
        decisions=[
            make_decision("replan", updated_steps=[make_plan(("Перевірити kyiv-core-sw01 і sw02", "check_lifecycle")).steps[0]]),
            make_decision("finish", final_answer="kyiv-core-sw03 не існує"),
        ],
    )
    summary = run_agent(app, "Перевір прошивку kyiv-core-sw03", "t-replan", decide=None, verbose=False)

    assert summary["replans"] == 1
    assert summary["final_plan"] == [
        "Картка kyiv-core-sw03 [get_device_details]",
        "Перевірити kyiv-core-sw01 і sw02 [check_lifecycle]",
    ]
    assert summary["initial_plan"][1] == "Перевірити прошивку kyiv-core-sw03 [check_lifecycle]"
    assert summary["current_step"] == 2
    replan_event = next(e for e in summary["events"] if e["node"] == "replanner" and e["action"] == "replan")
    assert replan_event["new_steps"] == ["Перевірити kyiv-core-sw01 і sw02 [check_lifecycle]"]


def test_continue_after_last_step_is_turned_into_finish(app, scripted_llm):
    llm = scripted_llm(
        plans=[make_plan(("Відповісти", "none"))],
        messages=[AIMessage("Готово")],
        # модель помилково каже continue, хоча кроків не лишилось, і не дає відповіді
        decisions=[make_decision("continue"), make_decision("finish", final_answer="Підсумок")],
    )
    summary = run_agent(app, "q", "t-guard", decide=None, verbose=False)

    assert summary["completed"] and summary["final_answer"] == "Підсумок"
    event = summary["events"][-1]
    assert event["llm_action"] == "continue" and event["action"] == "finish"
    assert "кроків не залишилось" in event["guard"]
    # повторний запит до replanner містить вимогу дати final_answer
    assert "final_answer" in llm.inputs_of("ReplanDecision")[1][1].content


def test_step_limit_forces_finish(app, scripted_llm, monkeypatch):
    monkeypatch.setattr(config, "MAX_EXECUTED_STEPS", 1)
    scripted_llm(
        plans=[make_plan(("Крок 1", "none"), ("Крок 2", "none"), ("Крок 3", "none"))],
        messages=[AIMessage("Результат 1")],
        decisions=[make_decision("continue", final_answer="Часткова відповідь")],
    )
    summary = run_agent(app, "q", "t-limit", decide=None, verbose=False)

    assert summary["completed"] and summary["current_step"] == 1
    assert "ліміт кроків" in summary["events"][-1]["guard"]


def test_replan_limit_falls_back_to_continue(app, scripted_llm, monkeypatch):
    monkeypatch.setattr(config, "MAX_REPLANS", 0)
    scripted_llm(
        plans=[make_plan(("Крок 1", "none"), ("Крок 2", "none"))],
        messages=[AIMessage("Результат 1"), AIMessage("Результат 2")],
        decisions=[
            make_decision("replan", updated_steps=make_plan(("Інший крок", "none")).steps),
            make_decision("finish", final_answer="Готово"),
        ],
    )
    summary = run_agent(app, "q", "t-replan-limit", decide=None, verbose=False)

    assert summary["final_plan"] == ["Крок 1 [none]", "Крок 2 [none]"]
    assert summary["events"][2]["action"] == "continue"


def test_invalid_tool_args_are_returned_to_llm(app, scripted_llm):
    llm = scripted_llm(
        plans=[make_plan(("Картка пристрою 10.10.0.21", "get_device_details"))],
        messages=[
            tool_call("get_device_details", {"hostname": "10.10.0.21"}),
            tool_call("search_devices", {"site": "KYIV-DC1", "role": "core"}, call_id="call-2"),
            AIMessage("10.10.0.21 — це kyiv-core-sw01"),
        ],
        decisions=[make_decision("finish", final_answer="kyiv-core-sw01")],
    )
    summary = run_agent(app, "Що за пристрій 10.10.0.21?", "t-invalid", decide=None, verbose=False)

    calls = summary["events"][1]["tool_calls"]
    assert [c["status"] for c in calls] == ["invalid_args", "ok"]
    error_message = next(m for m in llm.inputs_of("chat")[1] if isinstance(m, ToolMessage))
    assert "це IP-адреса, а не hostname" in error_message.content


def test_tool_round_limit_requests_summary_without_tools(app, scripted_llm, monkeypatch):
    monkeypatch.setattr(config, "MAX_TOOL_ROUNDS", 1)
    llm = scripted_llm(
        plans=[make_plan(("Картка kyiv-fw01", "get_device_details"))],
        messages=[tool_call("get_device_details", {"hostname": "kyiv-fw01"}), AIMessage("Підсумок без tools")],
        decisions=[make_decision("finish", final_answer="ok")],
    )
    summary = run_agent(app, "q", "t-rounds", decide=None, verbose=False)

    assert summary["results"][0].endswith("Підсумок без tools")
    assert "Ліміт викликів інструментів" in llm.inputs_of("chat")[1][-1].content


def test_follow_up_question_in_same_thread_gets_new_plan(app, scripted_llm):
    scripted_llm(
        plans=[make_plan(("Перше", "none")), make_plan(("Друге", "none"))],
        messages=[AIMessage("r1"), AIMessage("r2")],
        decisions=[make_decision("finish", final_answer="a1"), make_decision("finish", final_answer="a2")],
    )
    run_agent(app, "Перше питання", "t-follow", decide=None, verbose=False)
    summary = run_agent(app, "Друге питання", "t-follow", decide=None, verbose=False)

    assert summary["request"] == "Друге питання"
    assert summary["final_plan"] == ["Друге [none]"]
    assert summary["results"] == ["Крок 1 (Друге [none]): r2"]
    assert summary["final_answer"] == "a2"
    # історія повідомлень попереднього запиту збереглася в thread
    messages = app.get_state({"configurable": {"thread_id": "t-follow"}}).values["messages"]
    assert [m.content for m in messages if m.type == "human"] == ["Перше питання", "Друге питання"]
