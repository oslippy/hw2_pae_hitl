"""Завдання 4. Human-in-the-Loop: approve / reject / edit для ризикового tool.

    python demo_hitl.py                     # усі три сценарії з автоматичними рішеннями «людини»
    python demo_hitl.py approve             # один сценарій: approve | reject | edit
    python demo_hitl.py approve --interactive   # рішення вводите ви в консолі

Зупинка й відновлення в різних процесах (interrupt переживає перезапуск):

    python demo_hitl.py start  --thread hitl-manual "Заплануй оновлення прошивки odesa-core-sw01"
    python demo_hitl.py resume --thread hitl-manual --decision approve
    python demo_hitl.py resume --thread hitl-manual --decision reject --reason "Не зараз"
    python demo_hitl.py resume --thread hitl-manual --decision edit --set "window_start=2026-12-12 22:00"
"""

import argparse
import json
from datetime import timedelta

from langgraph.types import Command

import config
import inventory as inv
from hitl import ask_human
from plan_execute import build_app, make_config, open_checkpointer, run_agent, stream_run
from tools import WINDOW_FORMAT, parse_window

SCENARIOS = {
    "approve": {
        "thread_id": "hitl-approve",
        "query": "Заплануй оновлення прошивки odesa-core-sw01 до рекомендованої версії в найближче вікно обслуговування.",
    },
    "reject": {
        "thread_id": "hitl-reject",
        "query": "Заплануй оновлення прошивки lviv-core-sw01 до рекомендованої версії в найближче вікно обслуговування.",
        "reason": "lviv-core-sw01 — єдиний core-комутатор ЦОД Львів, спершу потрібне погодження CAB і повідомлення власників сервісів",
    },
    "edit": {
        "thread_id": "hitl-edit",
        "query": "Заплануй оновлення прошивки kyiv-core-sw01 до рекомендованої версії в найближче вікно обслуговування.",
    },
}


def scripted_decision(scenario: str):
    """Рішення «людини» для автоматичного демо."""
    def decide(request: dict) -> dict:
        if scenario == "approve":
            return {"decision": "approve"}
        if scenario == "reject":
            return {"decision": "reject", "reason": SCENARIOS["reject"]["reason"]}
        # edit: RFC на звичайну зміну подають за 3 робочі дні, тож переносимо роботи на тиждень
        proposed = parse_window(request["args"]["window_start"])
        return {"decision": "edit", "args": {"window_start": (proposed + timedelta(days=7)).strftime(WINDOW_FORMAT)}}
    return decide


def run_scenario(app, scenario: str, interactive: bool = False) -> dict:
    spec = SCENARIOS[scenario]
    thread_id = spec["thread_id"]
    # чистий thread для відтворюваного демо
    app.checkpointer.delete_thread(thread_id)
    before = {r["id"] for r in inv.load_change_requests()}

    print(f"\n{'=' * 80}\nСценарій {scenario.upper()} | thread_id={thread_id}\nЗапит: {spec['query']}")
    requests: list[dict] = []

    def decide(request: dict) -> dict:
        requests.append(request)
        return ask_human(request) if interactive else scripted_decision(scenario)(request)

    summary = run_agent(app, spec["query"], thread_id, decide=decide)
    created = [r for r in inv.load_change_requests() if r["id"] not in before]
    print(f"\nНові заявки в {config.CHANGE_REQUESTS_PATH.name}: " + (json.dumps(created, ensure_ascii=False, indent=2) if created else "немає (ризиковий tool не виконувався)"))

    summary.update({"scenario": scenario, "approval_requests": requests, "change_requests_created": created})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Демо HITL: approve / reject / edit")
    parser.add_argument("command", nargs="?", default="all", choices=["all", *SCENARIOS, "start", "resume"])
    parser.add_argument("query", nargs="?", help="запит для start")
    parser.add_argument("--thread", default="hitl-manual")
    parser.add_argument("--interactive", action="store_true", help="рішення вводить людина в консолі")
    parser.add_argument("--decision", choices=["approve", "reject", "edit"])
    parser.add_argument("--reason", default="")
    parser.add_argument("--set", action="append", default=[], help="для edit: ключ=значення")
    args = parser.parse_args()

    app = build_app(open_checkpointer())

    if args.command == "start":
        # запустити й зупинитися на interrupt(); процес завершується, стан лишається в agent_state.db
        app.checkpointer.delete_thread(args.thread)
        query = args.query or SCENARIOS["approve"]["query"]
        print(f"thread_id={args.thread}\nЗапит: {query}")
        summary = run_agent(app, query, args.thread, decide=None)
        if summary["interrupted"]:
            request = app.get_state(make_config(args.thread)).interrupts[0].value
            print("\n" + request["message"])
            print(f"\nПроцес завершується. Продовжити: python demo_hitl.py resume --thread {args.thread} --decision approve")
        return

    if args.command == "resume":
        snapshot = app.get_state(make_config(args.thread))
        if not snapshot.interrupts:
            print(f"Thread '{args.thread}' не чекає на підтвердження (next={snapshot.next})")
            return
        print(f"Відновлено з agent_state.db: thread_id={args.thread}, наступний вузол {snapshot.next}")
        print(snapshot.interrupts[0].value["message"])
        if args.decision is None:
            decision = ask_human(snapshot.interrupts[0].value)
        else:
            decision = {"decision": args.decision}
            if args.decision == "reject":
                decision["reason"] = args.reason
            if args.decision == "edit":
                decision["args"] = dict(item.split("=", 1) for item in args.set)
        print(f"Рішення: {json.dumps(decision, ensure_ascii=False)}")
        requests = stream_run(app, Command(resume=decision), make_config(args.thread))
        values = app.get_state(make_config(args.thread)).values
        if values.get("completed"):
            print(f"\n=== Відповідь ===\n{values['final_answer']}")
        elif requests:
            print("\nГраф знову зупинився на interrupt()")
        return

    scenarios = list(SCENARIOS) if args.command == "all" else [args.command]
    if args.command == "all":
        inv.reset_change_requests()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    for scenario in scenarios:
        summary = run_scenario(app, scenario, interactive=args.interactive)
        path = config.RESULTS_DIR / f"hitl_{scenario}.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"\nТраєкторію збережено: {path.relative_to(config.BASE_DIR)}")


if __name__ == "__main__":
    main()
