"""Human-in-the-Loop: підтвердження ризикових дій через interrupt().

Executor не виконує ризиковий tool сам. Він перевіряє параметри (preview) і кладе
виклик у state["pending_action"], після чого граф переходить у вузол human_approval.
Цей вузол одразу викликає interrupt(): граф зупиняється, стан зберігається
в checkpointer (SqliteSaver), а людина бачить картку з деталями дії.
Після Command(resume=рішення) вузол виконується знову, і interrupt() повертає рішення:

    {"decision": "approve"}                               — виконати як є
    {"decision": "reject", "reason": "..."}               — не виконувати
    {"decision": "edit", "args": {"window_start": "..."}} — змінити параметри й виконати

Для сумісності з прикладом із завдання приймається також {"approved": True/False, "reason": ...}.

Чому interrupt() у окремому вузлі, а не в executor: після resume LangGraph перезапускає
вузол з початку. Якби перед interrupt() був виклик LLM, на resume він повторився б
і модель могла б запропонувати вже інший виклик. У human_approval до interrupt()
немає жодних побічних дій, тому повторний запуск детермінований.
"""

import json
import time
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.types import interrupt

from tools import preview_firmware_upgrade, schedule_firmware_upgrade

# ризикові інструменти та функції, що перевіряють їх параметри без виконання
RISKY_TOOLS: dict[str, BaseTool] = {"schedule_firmware_upgrade": schedule_firmware_upgrade}
RISKY_PREVIEWS = {"schedule_firmware_upgrade": preview_firmware_upgrade}

DECISIONS = ("approve", "reject", "edit")


def is_risky(tool_name: str) -> bool:
    return tool_name in RISKY_TOOLS


def prepare_risky_call(tool_name: str, args: dict) -> dict:
    """Перевірити параметри ризикового виклику до того, як питати людину."""
    return RISKY_PREVIEWS[tool_name](args)


def format_request(action: dict) -> str:
    """Картка підтвердження, яку бачить людина."""
    d = action["details"]
    neighbors = ", ".join(d["impacted_neighbors"]) or "немає"
    return "\n".join([
        f"ПОТРІБНЕ ПІДТВЕРДЖЕННЯ: {action['tool']}",
        f"  Пристрій:  {d['hostname']} ({d['vendor']} {d['model']}, роль {d['role']}, {d['site_name']}, IP {d['mgmt_ip']})",
        f"  Прошивка:  {d['current_version']} → {d['target_version']}",
        f"  Початок:   {d['window_start']} ({d['weekday']}), вікно майданчика {d['maintenance_window']}",
        f"  Простій:   ~{d['expected_downtime']}, пристрій буде перезавантажено",
        f"  Вплив:     пряме підключення {neighbors}",
        f"  Ризик:     {d['risk']}",
        f"  Причина:   {d['reason']}",
        "  Рішення:   approve / reject / edit",
    ])


def normalize_decision(raw: Any) -> dict:
    """Звести відповідь людини до {"decision": ..., "reason": ..., "args": {...}}."""
    if isinstance(raw, str):
        raw = {"decision": raw}
    if not isinstance(raw, dict):
        return {"decision": "reject", "reason": f"Некоректна відповідь оператора: {raw!r}", "args": {}}
    if "decision" not in raw and "approved" in raw:
        # формат із прикладу в завданні: {'approved': True} / {'approved': False, 'reason': ...}
        decision = "approve" if raw["approved"] else "reject"
        if raw["approved"] and raw.get("args"):
            decision = "edit"
    else:
        decision = str(raw.get("decision", "")).strip().lower()
    if decision not in DECISIONS:
        return {"decision": "reject", "reason": f"Невідоме рішення '{decision}', дію не виконано", "args": {}}
    args = raw.get("args") or {}
    if decision == "edit" and not args:
        return {"decision": "reject", "reason": "Для edit не передано змінених параметрів, дію не виконано", "args": {}}
    return {"decision": decision, "reason": str(raw.get("reason") or "").strip(), "args": args}


def _execute(tool_name: str, args: dict) -> tuple[str, dict]:
    output = RISKY_TOOLS[tool_name].invoke(args)
    try:
        data = json.loads(output)
    except ValueError:
        data = {"raw": output}
    return output, data


def human_approval_node(state: dict) -> dict:
    """Зупинити граф перед ризиковою дією, отримати рішення людини і виконати або відхилити дію."""
    action = state.get("pending_action")
    if not action:
        return {}
    step_idx = state["current_step"]
    step_description = state["plan"][step_idx]

    # ── INTERRUPT: граф зупиняється тут, стан зберігається в checkpointer ──
    raw_decision = interrupt({
        "type": "approval_request",
        "tool": action["tool"],
        "args": action["args"],
        "details": action["details"],
        "step": step_idx + 1,
        "step_description": step_description,
        "message": format_request(action),
        "options": list(DECISIONS),
    })

    # ── Сюди потрапляємо лише після Command(resume=...) ──
    started = time.monotonic()
    decision = normalize_decision(raw_decision)
    tool_name, args = action["tool"], action["args"]
    executed_args = None

    if decision["decision"] == "approve":
        executed_args = args
    elif decision["decision"] == "edit":
        edited = {**args, **decision["args"]}
        check = prepare_risky_call(tool_name, edited)
        if check["ok"]:
            executed_args = check["args"]
        else:
            status = "edit_rejected"
            summary = (
                f"Оператор змінив параметри {decision['args']}, але вони не пройшли перевірку: {check['error']}. "
                f"Дію {tool_name} НЕ виконано."
            )

    if executed_args is not None:
        output, data = _execute(tool_name, executed_args)
        if data.get("status") == "scheduled":
            status = "executed" if decision["decision"] == "approve" else "executed_with_edits"
            prefix = "Оператор підтвердив дію" if status == "executed" else f"Оператор змінив параметри {decision['args']} і підтвердив дію"
            summary = f"{prefix}. {tool_name} виконано: {data['message']}."
        else:
            status = "failed"
            summary = f"Оператор підтвердив дію, але {tool_name} завершився помилкою: {data.get('error', output)}"
    elif decision["decision"] == "reject":
        status = "rejected"
        reason = decision["reason"] or "причину не вказано"
        summary = (
            f"Оператор ВІДХИЛИВ дію {tool_name} ({args['hostname']}, {args['target_version']}, {args['window_start']}). "
            f"Причина: {reason}. Дію НЕ виконано."
        )

    return {
        "pending_action": None,
        "current_step": step_idx + 1,
        "results": [*state.get("results", []), f"Крок {step_idx + 1} ({step_description}): {summary}"],
        "messages": [AIMessage(content=f"Крок {step_idx + 1}: {summary}", name="human_approval")],
        "events": [{
            "node": "human_approval",
            "step": step_idx + 1,
            "tool": tool_name,
            "proposed_args": args,
            "decision": decision,
            "executed_args": executed_args,
            "status": status,
            "result": summary,
            "duration_s": round(time.monotonic() - started, 2),
        }],
    }


def ask_human(request: dict) -> dict:
    """Запитати рішення в консолі (інтерактивний режим)."""
    print("\n" + request["message"])
    while True:
        answer = input("Ваше рішення [approve/reject/edit]: ").strip().lower()
        if answer in ("a", "approve", "так", "y", "yes"):
            return {"decision": "approve"}
        if answer in ("r", "reject", "ні", "n", "no"):
            return {"decision": "reject", "reason": input("Причина відмови: ").strip()}
        if answer in ("e", "edit"):
            print(f"Поточні параметри: {json.dumps(request['args'], ensure_ascii=False)}")
            raw = input("Нові значення у форматі ключ=значення через ';' (напр. window_start=2026-12-12 22:00): ")
            args = dict(part.split("=", 1) for part in raw.split(";") if "=" in part)
            return {"decision": "edit", "args": {k.strip(): v.strip() for k, v in args.items()}}
        print("Введіть approve, reject або edit")
