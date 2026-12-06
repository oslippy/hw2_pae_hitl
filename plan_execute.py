"""Plan-and-Execute агент на LangGraph: planner → executor → replanner.

    START → planner → executor ─┬─────────────────→ replanner ─┬→ executor (continue / replan)
                                └→ human_approval ─┘            └→ END (finish)

- planner складає план (Plan) через with_structured_output;
- executor виконує ОДИН крок плану за ітерацію, сам обираючи tools;
- replanner після кожного кроку повертає ReplanDecision: continue / replan / finish;
- human_approval (hitl.py) зупиняє граф через interrupt() перед ризиковою дією.

Стан зберігається в SqliteSaver (agent_state.db) після кожного вузла.

    python plan_execute.py "Які комутатори у Львові мають застарілу прошивку?"
    python plan_execute.py --thread my-session "Заплануй оновлення odesa-core-sw01"
    python plan_execute.py --thread my-session --resume     # продовжити перерваний запуск
"""

import argparse
import json
import operator
import sqlite3
import time
import uuid
from collections.abc import Callable
from datetime import date, timedelta
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

import config
import inventory as inv
from hitl import ask_human, human_approval_node, is_risky, prepare_risky_call
from knowledge import search_knowledge
from tools import DATA_TOOLS, WEEKDAYS_UK, _dump, schedule_firmware_upgrade

ALL_TOOLS = [*DATA_TOOLS, search_knowledge, schedule_firmware_upgrade]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}

ToolName = Literal[
    "search_devices",
    "get_device_details",
    "get_subnet_usage",
    "check_lifecycle",
    "search_knowledge",
    "schedule_firmware_upgrade",
    "none",
]


# ── Structured outputs ───────────────────────────────────────────

class PlanStep(BaseModel):
    """Один крок плану."""

    description: str = Field(description="Що зробити на цьому кроці, з уже відомими параметрами (hostname, код майданчика, CIDR)")
    tool: ToolName = Field(description="Інструмент, яким найімовірніше виконується крок; 'none' — якщо інструмент не потрібен")


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі одним реченням")
    steps: list[PlanStep] = Field(description=f"Послідовні кроки для досягнення цілі (1–{config.MAX_PLAN_STEPS})")


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    reasoning: str = Field(description="Коротке пояснення рішення на основі результатів виконаних кроків")
    action: Literal["continue", "replan", "finish"] = Field(
        description="continue — виконати наступний крок плану; replan — замінити невиконані кроки; finish — завершити й відповісти",
    )
    updated_steps: list[PlanStep] | None = Field(
        default=None,
        description="Лише для replan: новий список НЕВИКОНАНИХ кроків (виконані не повторювати)",
    )
    final_answer: str | None = Field(
        default=None,
        description="Лише для finish: повна відповідь користувачу українською з конкретними фактами з результатів",
    )


# ── State ────────────────────────────────────────────────────────

class PlanExecuteState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # діалог: запит, план, підсумки кроків, відповідь
    goal: str
    plan: list[str]  # кроки плану; виконані лишаються на початку списку
    current_step: int  # індекс наступного кроку (0-indexed) = скільки кроків виконано
    results: list[str]  # підсумки виконаних кроків
    completed: bool
    final_answer: str | None
    pending_action: dict | None  # ризиковий виклик, що чекає рішення людини
    replans: int  # скільки разів план змінювали
    events: Annotated[list[dict], operator.add]  # журнал вузлів для аналізу (план, tools, рішення)


# ── LLM ──────────────────────────────────────────────────────────

_llm: BaseChatModel | None = None


def create_llm() -> ChatNVIDIA:
    # ключ ChatNVIDIA бере зі змінної оточення NVIDIA_API_KEY (config.py завантажує .env)
    return ChatNVIDIA(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        seed=config.LLM_SEED,
        max_tokens=config.LLM_MAX_TOKENS,
    )


def get_llm() -> BaseChatModel:
    global _llm
    if _llm is None:
        _llm = create_llm()
    return _llm


def set_llm(llm: BaseChatModel | None) -> None:
    """Підмінити модель (тести використовують скриптовану фейкову LLM)."""
    global _llm
    _llm = llm


def invoke_llm(runnable, messages: list[AnyMessage]):
    """Виклик LLM з повтором: віддалений API інколи відповідає 429/5xx."""
    for attempt in range(1, config.LLM_ATTEMPTS + 1):
        try:
            return runnable.invoke(messages)
        except Exception:
            if attempt == config.LLM_ATTEMPTS:
                raise
            time.sleep(2 * attempt)


def invoke_structured(schema: type[BaseModel], messages: list[AnyMessage]) -> BaseModel | None:
    """Structured output через with_structured_output.

    ChatNVIDIA повертає None, якщо відповідь моделі не вдалося розібрати за схемою,
    тож пробуємо кілька разів; None означає, що вузол має використати запасний варіант.
    """
    runnable = get_llm().with_structured_output(schema)
    for _ in range(config.LLM_ATTEMPTS):
        result = invoke_llm(runnable, messages)
        if result is not None:
            return result
    return None


# ── Промпти ──────────────────────────────────────────────────────

def _sites_text() -> str:
    return "\n".join(f"  - {code} — {site['name']}" for code, site in inv.get_sites().items())


def _calendar_text(today: date, days: int = 21) -> str:
    """Календар на найближчі тижні: LLM погано рахує дні тижня, тож даємо їх явно."""
    return ", ".join(
        f"{d.isoformat()} {WEEKDAYS_UK[d.weekday()][:3]}" for d in (today + timedelta(days=i) for i in range(days))
    )


def _tool_catalog() -> str:
    return "\n".join(f"  - {t.name}: {t.description.splitlines()[0]}" for t in ALL_TOOLS)


def _plan_text(steps: list[str], done: int = 0) -> str:
    lines = []
    for i, step in enumerate(steps):
        mark = "✔" if i < done else ("→" if i == done else "·")
        lines.append(f"  {mark} {i + 1}. {step}")
    return "\n".join(lines)


def _format_step(step: PlanStep) -> str:
    return f"{step.description.strip()} [{step.tool}]"


def planner_prompt(today: date) -> str:
    return f"""Ти — планувальник агента мережевого інженера компанії NetCorp.
Сьогодні: {today.isoformat()} ({WEEKDAYS_UK[today.weekday()]}).
Майданчики:
{_sites_text()}

Інструменти, якими виконавець виконуватиме кроки:
{_tool_catalog()}

Склади план виконання запиту користувача.
Правила:
1. 1–{config.MAX_PLAN_STEPS} кроків. Простий запит — 1–2 кроки, не роздувай план.
2. Кожен крок — одна конкретна дія з одним інструментом. Вказуй відомі параметри (hostname, код майданчика, CIDR).
3. Факти про пристрої, IP-адреси, прошивки, гарантію беруться з інвентаризації: search_devices,
   get_device_details, get_subnet_usage, check_lifecycle.
4. Правила компанії (вікна обслуговування, мораторій, процедури, погодження змін, резервовані пари,
   політика заміни обладнання, стандарти IP-адрес та імен) є ЛИШЕ в базі знань — для них потрібен крок
   з search_knowledge. Якщо запит не стосується правил компанії, search_knowledge не додавай.
5. schedule_firmware_upgrade — ризикова дія, її підтверджує людина. Додавай її лише тоді, коли користувач
   прямо просить запланувати оновлення, і лише після кроків, що визначають цільову версію та вікно.
6. Не додавай крок «сформувати відповідь»: підсумок напише агент після виконання плану."""


def executor_prompt(today: date) -> str:
    return f"""Ти — виконавець кроків плану агента мережевого інженера компанії NetCorp.
Сьогодні: {today.isoformat()} ({WEEKDAYS_UK[today.weekday()]}).
Календар: {_calendar_text(today)}.
Майданчики:
{_sites_text()}

Виконай ЛИШЕ поточний крок плану. Інструмент обирай сам, підказка в дужках — лише орієнтир.
Наступні кроки система виконає окремо, тож не викликай інструменти для них, навіть якщо бачиш, що вони знадобляться.
Правила:
1. Факти (hostname, IP-адреси, версії, дати, правила компанії) бери тільки з результатів інструментів
   і попередніх кроків. Нічого не вигадуй.
2. Якщо потрібні дані вже є в результатах попередніх кроків, не викликай інструмент повторно.
3. Правила компанії шукай через search_knowledge, дані про обладнання — інструментами інвентаризації.
4. schedule_firmware_upgrade викликай, лише якщо поточний крок позначено [schedule_firmware_upgrade].
   target_version — рекомендована версія з check_lifecycle, window_start — початок найближчого вікна
   обслуговування за регламентом (дату бери з календаря), reason — коротке обґрунтування.
5. Коли крок виконано, відповідай БЕЗ виклику інструментів: 2–6 речень українською з усіма важливими
   фактами (hostname, версії, дати, IP, id документів kb-NN). Якщо даних немає — так і напиши."""


def replanner_prompt(today: date) -> str:
    return f"""Ти — контролер виконання плану (replanner) агента мережевого інженера компанії NetCorp.
Сьогодні: {today.isoformat()} ({WEEKDAYS_UK[today.weekday()]}).
Після кожного кроку ти оцінюєш результати й вирішуєш, що робити далі:
- continue — результати узгоджуються з планом, і наступний крок ще потрібен;
- replan — результат показав, що невиконані кроки хибні, зайві або чогось бракує (пристрій не знайдено,
  з'явилися нові hostname, крок завершився помилкою). Тоді updated_steps — НОВИЙ список лише невиконаних кроків;
- finish — зібраних результатів достатньо для повної відповіді або решта кроків уже не має сенсу.
  Тоді final_answer — повна відповідь користувачу українською.
Правила:
1. Не завершуй, доки не виконано кроки, без яких відповідь неповна. Якщо користувач просив запланувати оновлення,
   крок зі schedule_firmware_upgrade ТРЕБА виконати (continue): перед виконанням система сама зупиниться і попросить
   людину підтвердити дію. Те, що крок «потребує підтвердження», — не причина завершувати план.
   Пропустити ризиковий крок можна лише тоді, коли результати показують, що він не потрібен або неможливий
   (прошивка вже актуальна, пристрій не знайдено тощо).
2. Не повторюй кроки, які вже виконано успішно.
3. Якщо оператор ВІДХИЛИВ ризикову дію — не пропонуй її знову. Обери finish і поясни, що дію не виконано,
   з якої причини і що можна зробити далі.
4. У final_answer наводь лише факти з результатів кроків (hostname, версії, дати, IP, id документів kb-NN),
   нічого не вигадуй. Якщо чогось з'ясувати не вдалося — прямо напиши про це."""


def _last_user_request(state: PlanExecuteState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


# ── Вузли ────────────────────────────────────────────────────────

def planner_node(state: PlanExecuteState) -> dict:
    """Скласти план для останнього запиту користувача."""
    started = time.monotonic()
    request = _last_user_request(state)
    plan = invoke_structured(Plan, [
        SystemMessage(planner_prompt(date.today())),
        HumanMessage(f"Запит користувача: {request}"),
    ])
    if plan is None:
        # модель так і не повернула план: виконуємо запит одним кроком
        plan = Plan(goal=request, steps=[])
    steps = [_format_step(s) for s in plan.steps[: config.MAX_PLAN_STEPS]]
    if not steps:
        steps = [f"Відповісти на запит, використавши потрібні інструменти: {request} [none]"]

    return {
        "goal": plan.goal,
        "plan": steps,
        "current_step": 0,
        "results": [],
        "completed": False,
        "final_answer": None,
        "pending_action": None,
        "replans": 0,
        "messages": [AIMessage(content=f"Ціль: {plan.goal}\nПлан:\n{_plan_text(steps)}", name="planner")],
        "events": [{
            "node": "planner",
            "request": request,
            "goal": plan.goal,
            "plan": steps,
            "duration_s": round(time.monotonic() - started, 2),
        }],
    }


def _run_tool(tool_call: dict) -> tuple[str, str]:
    """Виконати безпечний tool. Повертає (вміст для LLM, статус ok / error / invalid_args)."""
    tool = TOOLS_BY_NAME.get(tool_call["name"])
    if tool is None:
        return _dump({"error": f"Невідомий інструмент '{tool_call['name']}'", "available": list(TOOLS_BY_NAME)}), "error"
    try:
        output = tool.invoke(tool_call["args"])
    except ValidationError as e:
        messages = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
        return _dump({"error": f"Некоректні параметри: {messages}", "hint": "Виправте параметри й повторіть виклик"}), "invalid_args"
    try:
        data = json.loads(output)
    except (TypeError, ValueError):
        return str(output), "ok"
    return output, "error" if isinstance(data, dict) and "error" in data else "ok"


def _step_allows(step: str, tool_name: str) -> bool:
    """Чи призначено крок плану саме для цього інструмента (підказка в кінці: '[tool]')."""
    return step.rstrip().endswith(f"[{tool_name}]")


def _tool_record(tool_call: dict, output: str, status: str) -> dict:
    record = {"tool": tool_call["name"], "args": tool_call["args"], "status": status, "output": output[:400]}
    if tool_call["name"] == "search_knowledge" and status == "ok":
        # для аналізу RAG зберігаємо, які документи знайшлися
        found = json.loads(output)
        record["found"] = [f"{doc['id']} ({doc['relevance']})" for doc in found["results"]]
    return record


def executor_node(state: PlanExecuteState) -> dict:
    """Виконати поточний крок плану: LLM сама обирає tools (до MAX_TOOL_ROUNDS раундів)."""
    started = time.monotonic()
    step_idx = state["current_step"]
    plan = state["plan"]
    if step_idx >= len(plan):
        return {}

    step = plan[step_idx]
    previous = "\n".join(state.get("results", [])) or "немає"
    messages: list[AnyMessage] = [
        SystemMessage(executor_prompt(date.today())),
        HumanMessage(
            f"Запит користувача: {_last_user_request(state)}\n"
            f"Ціль: {state.get('goal', '')}\n"
            f"План (✔ виконано, → поточний, · виконає система пізніше):\n{_plan_text(plan, step_idx)}\n\n"
            f"Результати попередніх кроків:\n{previous}\n\n"
            f"Поточний крок {step_idx + 1}: {step}"
        ),
    ]
    llm_with_tools = get_llm().bind_tools(ALL_TOOLS)
    records: list[dict] = []
    response: AIMessage | None = None

    for _ in range(config.MAX_TOOL_ROUNDS):
        response = invoke_llm(llm_with_tools, messages)
        messages.append(response)
        if not response.tool_calls:
            break
        for tool_call in response.tool_calls:
            if is_risky(tool_call["name"]) and not _step_allows(step, tool_call["name"]):
                # ризикова дія можлива лише як окремий запланований крок, а не «заодно» з іншим
                output = _dump({
                    "error": f"{tool_call['name']} можна викликати лише на кроці плану з позначкою [{tool_call['name']}]",
                    "note": "Заверши поточний крок без цієї дії: її виконає окремий крок плану.",
                })
                status = "blocked_by_plan"
            elif is_risky(tool_call["name"]):
                check = prepare_risky_call(tool_call["name"], tool_call["args"])
                if check["ok"]:
                    # ризикову дію не виконуємо, а передаємо на підтвердження людині
                    pending = {
                        "tool": tool_call["name"],
                        "args": check["args"],
                        "details": check["details"],
                        "tool_call_id": tool_call["id"],
                    }
                    return {
                        "pending_action": pending,
                        "messages": [AIMessage(
                            content=f"Крок {step_idx + 1}: потрібне підтвердження дії {tool_call['name']}({check['args']})",
                            name="executor",
                        )],
                        "events": [{
                            "node": "executor",
                            "step": step_idx + 1,
                            "description": step,
                            "tool_calls": [*records, {"tool": tool_call["name"], "args": check["args"], "status": "awaiting_approval"}],
                            "result": "очікує підтвердження людини",
                            "duration_s": round(time.monotonic() - started, 2),
                        }],
                    }
                # некоректну ризикову дію людині не показуємо — повертаємо помилку моделі
                output = _dump({"error": check["error"], "note": "Дію не передано на підтвердження. Виправте параметри."})
                status = "invalid_args"
            else:
                output, status = _run_tool(tool_call)
            records.append(_tool_record(tool_call, output, status))
            messages.append(ToolMessage(content=output, tool_call_id=tool_call["id"], name=tool_call["name"]))

    if response is None or response.tool_calls:
        # ліміт раундів вичерпано: просимо підсумок без інструментів
        messages.append(HumanMessage("Ліміт викликів інструментів для кроку вичерпано. Підсумуй результат кроку без інструментів."))
        response = invoke_llm(get_llm(), messages)

    summary = (response.text if hasattr(response, "text") else str(response.content)).strip() or "Модель не повернула підсумку"
    return {
        "current_step": step_idx + 1,
        "results": [*state.get("results", []), f"Крок {step_idx + 1} ({step}): {summary}"],
        "messages": [AIMessage(content=f"Крок {step_idx + 1}: {summary}", name="executor")],
        "events": [{
            "node": "executor",
            "step": step_idx + 1,
            "description": step,
            "tool_calls": records,
            "result": summary,
            "duration_s": round(time.monotonic() - started, 2),
        }],
    }


def _decide(state: PlanExecuteState, force_finish: str | None = None) -> ReplanDecision | None:
    plan, step_idx = state["plan"], state["current_step"]
    remaining = len(plan) - step_idx
    status = (
        f"Виконано кроків: {step_idx} з {len(plan)}. "
        + ("Усі кроки плану виконано: обери finish або replan, якщо для відповіді бракує даних." if remaining <= 0 else f"Залишилось: {remaining}.")
    )
    if force_finish:
        status += f"\nОБМЕЖЕННЯ: {force_finish} Обери finish і дай найкращу відповідь з наявних результатів."
    return invoke_structured(ReplanDecision, [
        SystemMessage(replanner_prompt(date.today())),
        HumanMessage(
            f"Запит користувача: {_last_user_request(state)}\n"
            f"Ціль: {state.get('goal', '')}\n"
            f"План (✔ виконано, → наступний, · очікує):\n{_plan_text(plan, step_idx)}\n\n"
            f"Результати виконаних кроків:\n" + "\n".join(state.get("results", [])) + f"\n\n{status}"
        ),
    ])


def replanner_node(state: PlanExecuteState) -> dict:
    """Після кожного кроку вирішити: continue / replan / finish."""
    started = time.monotonic()
    plan, step_idx = state["plan"], state["current_step"]
    replans = state.get("replans", 0)

    limit = None
    if step_idx >= config.MAX_EXECUTED_STEPS:
        limit = f"виконано максимальну кількість кроків ({config.MAX_EXECUTED_STEPS})."
    decision = _decide(state, force_finish=limit)
    if decision is None:
        # рішення не розібралось: продовжуємо план, а якщо кроків нема — завершуємо
        action = "continue" if step_idx < len(plan) else "finish"
        decision = ReplanDecision(reasoning="модель не повернула рішення у форматі схеми", action=action)
    raw_action = decision.action

    # ── Захисні правила поверх рішення LLM ──
    note = None
    if limit and decision.action != "finish":
        note = f"ліміт кроків ({config.MAX_EXECUTED_STEPS})"
        decision.action = "finish"
    if decision.action == "replan" and (not decision.updated_steps or replans >= config.MAX_REPLANS):
        note = "replan без нових кроків" if not decision.updated_steps else f"ліміт перепланувань ({config.MAX_REPLANS})"
        decision.action = "continue"
    if decision.action == "continue" and step_idx >= len(plan):
        note = (note + "; " if note else "") + "кроків не залишилось"
        decision.action = "finish"
    if decision.action == "finish" and not (decision.final_answer or "").strip():
        # модель обрала finish без відповіді — просимо ще раз з явною вимогою
        decision = _decide(state, force_finish="потрібна фінальна відповідь (final_answer).") or decision
        decision.action = "finish"
        if not (decision.final_answer or "").strip():
            decision.final_answer = "Не вдалося сформувати відповідь. Результати кроків:\n" + "\n".join(state.get("results", []))

    event = {
        "node": "replanner",
        "after_step": step_idx,
        "action": decision.action,
        "llm_action": raw_action,
        "reasoning": decision.reasoning,
        "duration_s": round(time.monotonic() - started, 2),
    }
    if note:
        event["guard"] = note

    if decision.action == "finish":
        event["final_answer"] = decision.final_answer
        return {
            "completed": True,
            "final_answer": decision.final_answer,
            "messages": [AIMessage(content=decision.final_answer, name="replanner")],
            "events": [event],
        }
    if decision.action == "replan":
        new_steps = [_format_step(s) for s in decision.updated_steps[: config.MAX_PLAN_STEPS]]
        new_plan = plan[:step_idx] + new_steps
        event["new_steps"] = new_steps
        return {
            "plan": new_plan,
            "replans": replans + 1,
            "messages": [AIMessage(content=f"План змінено ({decision.reasoning}):\n{_plan_text(new_plan, step_idx)}", name="replanner")],
            "events": [event],
        }
    return {"events": [event]}


# ── Маршрутизація ────────────────────────────────────────────────

def route_after_executor(state: PlanExecuteState) -> Literal["human_approval", "replanner"]:
    return "human_approval" if state.get("pending_action") else "replanner"


def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    return END if state.get("completed") else "executor"


# ── Граф ─────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("human_approval", human_approval_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges("executor", route_after_executor)
    graph.add_edge("human_approval", "replanner")
    graph.add_conditional_edges("replanner", route_after_replanner)
    return graph


def open_checkpointer(path=config.STATE_DB_PATH) -> SqliteSaver:
    """SqliteSaver на файлі. check_same_thread=False — LangGraph може писати з інших потоків."""
    conn = sqlite3.connect(str(path), check_same_thread=False)
    return SqliteSaver(conn)


def build_app(checkpointer: SqliteSaver | None = None) -> CompiledStateGraph:
    # без checkpointer interrupt() не працює і стан не переживає перезапуск
    return build_graph().compile(checkpointer=checkpointer if checkpointer is not None else open_checkpointer())


def make_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": config.GRAPH_RECURSION_LIMIT}


# ── Запуск і вивід прогресу ──────────────────────────────────────

def _short(value: Any, limit: int = 220) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def print_event(event: dict) -> None:
    node = event["node"]
    if node == "planner":
        print(f"\n[planner] {event['duration_s']} с\n  Ціль: {event['goal']}")
        for i, step in enumerate(event["plan"], 1):
            print(f"  {i}. {step}")
    elif node == "executor":
        print(f"\n[executor] Крок {event['step']}: {_short(event['description'], 160)} ({event['duration_s']} с)")
        for call in event["tool_calls"]:
            found = f" → {', '.join(call['found']) or 'нічого'}" if "found" in call else ""
            print(f"  → {call['tool']}({_short(call['args'], 140)}) [{call['status']}]{found}")
        if not event["tool_calls"]:
            print("  → без інструментів")
        print(f"  Результат: {_short(event['result'], 400)}")
    elif node == "human_approval":
        print(f"\n[human_approval] рішення: {event['decision']['decision']} → {event['status']}")
        print(f"  {_short(event['result'], 400)}")
    elif node == "replanner":
        guard = f" (LLM: {event['llm_action']}, guard: {event['guard']})" if event.get("guard") else ""
        print(f"\n[replanner] {event['action']}{guard} ({event['duration_s']} с): {_short(event['reasoning'], 300)}")
        for i, step in enumerate(event.get("new_steps", []), event["after_step"] + 1):
            print(f"  новий {i}. {step}")


def stream_run(app: CompiledStateGraph, payload: Any, cfg: dict, verbose: bool = True,
               on_node: Callable[[str, dict], None] | None = None) -> list[dict]:
    """Прогнати граф до завершення або до interrupt(). Повертає список запитів на підтвердження.

    durability="sync": checkpoint записується до переходу на наступний вузол,
    тож навіть раптове падіння процесу не втратить уже виконані кроки.
    """
    for update in app.stream(payload, cfg, stream_mode="updates", durability="sync"):
        for node, data in update.items():
            if node == "__interrupt__" or not data:
                continue
            if verbose:
                for event in data.get("events", []):
                    print_event(event)
            if on_node:
                on_node(node, data)
    return [item.value for item in app.get_state(cfg).interrupts]


def run_agent(app: CompiledStateGraph, query: str | None, thread_id: str,
              decide: Callable[[dict], Any] | None = ask_human, verbose: bool = True) -> dict:
    """Виконати запит. На кожному interrupt() питає рішення в decide(); decide=None — зупинитися на interrupt."""
    cfg = make_config(thread_id)
    payload: Any = {"messages": [HumanMessage(content=query)]} if query is not None else None
    started = time.monotonic()
    while True:
        requests = stream_run(app, payload, cfg, verbose=verbose)
        if not requests or decide is None:
            break
        if verbose:
            snapshot = app.get_state(cfg)
            print(f"\n[interrupt] граф зупинено перед вузлом {snapshot.next[0]}, стан збережено (thread_id={thread_id})")
            print(requests[0]["message"])
        decision = decide(requests[0])
        if verbose:
            print(f"  Рішення людини: {json.dumps(decision, ensure_ascii=False)}")
        payload = Command(resume=decision)
    summary = export_run(app, thread_id)
    summary["duration_s"] = round(time.monotonic() - started, 1)
    if verbose:
        if summary["completed"]:
            print(f"\n=== Відповідь ({summary['duration_s']} с) ===\n{summary['final_answer']}")
        elif summary["interrupted"]:
            print(f"\n=== Граф зупинено на interrupt(), thread_id={thread_id} ===")
    return summary


def export_run(app: CompiledStateGraph, thread_id: str) -> dict:
    """Зібрати підсумок запуску з checkpoint (працює і після перезапуску процесу)."""
    snapshot = app.get_state(make_config(thread_id))
    values = snapshot.values
    events = values.get("events", [])
    # беремо події лише останнього запиту в цьому thread
    last_planner = max((i for i, e in enumerate(events) if e["node"] == "planner"), default=0)
    events = events[last_planner:]
    tools_used = [c["tool"] for e in events if e["node"] == "executor" for c in e["tool_calls"]]
    return {
        "thread_id": thread_id,
        "request": _last_user_request(values),
        "goal": values.get("goal"),
        "initial_plan": events[0]["plan"] if events and events[0]["node"] == "planner" else [],
        "final_plan": values.get("plan", []),
        "current_step": values.get("current_step", 0),
        "replans": values.get("replans", 0),
        "results": values.get("results", []),
        "completed": bool(values.get("completed")),
        "interrupted": bool(snapshot.interrupts),
        "next": list(snapshot.next),
        "final_answer": values.get("final_answer"),
        "tools_used": tools_used,
        "events": events,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan-and-Execute агент мережевого інженера NetCorp")
    parser.add_argument("query", nargs="?", help="запит українською")
    parser.add_argument("--thread", default=None, help="thread_id сесії (за замовчуванням новий)")
    parser.add_argument("--resume", action="store_true", help="продовжити перерваний запуск цього thread")
    args = parser.parse_args()

    thread_id = args.thread or f"cli-{uuid.uuid4().hex[:8]}"
    app = build_app()
    if args.resume:
        snapshot = app.get_state(make_config(thread_id))
        if not snapshot.next:
            print(f"У thread '{thread_id}' немає перерваного запуску")
            return
        print(f"Продовжуємо thread '{thread_id}' з вузла {snapshot.next}")
        run_agent(app, None, thread_id)
        return
    query = args.query or "Які комутатори у Львові мають застарілу прошивку або прострочену гарантію?"
    print(f"thread_id: {thread_id}\nЗапит: {query}")
    run_agent(app, query, thread_id)


if __name__ == "__main__":
    main()
