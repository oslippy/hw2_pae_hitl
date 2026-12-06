"""Завдання 2. SqliteSaver: відновлення після «падіння» процесу та незалежність thread_id.

    python demo_persistence.py                  # повна демонстрація (кілька окремих процесів)

Окремі команди (кожна — новий процес Python, спільний лише файл agent_state.db):

    python demo_persistence.py start   --thread persist-lviv --crash-after 2 "запит"
    python demo_persistence.py inspect --thread persist-lviv
    python demo_persistence.py resume  --thread persist-lviv
    python demo_persistence.py threads

start з --crash-after N завершує процес через os._exit() одразу після N-го кроку executor,
без жодного очищення — так само, як kill -9 або падіння сервера. Якщо план коротший,
процес «падає» після передостаннього кроку, щоб зупинка була саме посередині плану.
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys

import config
from plan_execute import build_app, export_run, make_config, open_checkpointer, stream_run

QUERIES = {
    "persist-lviv": (
        "Підготуй звіт по ЦОД Львів: які пристрої потребують оновлення прошивки або заміни, на яку модель "
        "замінити ті, що зняті з продажу, і коли за регламентом найближче можна оновити core-комутатор."
    ),
    "persist-odesa": "Яку IP-адресу в мережі керування призначити новій точці доступу в офісі Одеса згідно зі стандартом компанії?",
}


def cmd_start(thread_id: str, query: str, crash_after: int | None) -> None:
    app = build_app(open_checkpointer())
    app.checkpointer.delete_thread(thread_id)
    print(f"[PID {os.getpid()}] Старт thread_id={thread_id}\nЗапит: {query}")
    executed = 0
    plan_length = 0

    def on_node(node: str, data: dict) -> None:
        nonlocal executed, plan_length
        if "plan" in data:
            plan_length = len(data["plan"])
        if node == "executor" and "current_step" in data:
            executed += 1
            if crash_after is not None and executed >= min(crash_after, max(plan_length - 1, 1)):
                print(f"\n[PID {os.getpid()}] !!! Імітуємо падіння процесу після кроку {executed} (os._exit, без очищення)")
                sys.stdout.flush()
                os._exit(137)

    stream_run(app, {"messages": [("user", query)]}, make_config(thread_id), on_node=on_node)
    print(f"\n[PID {os.getpid()}] Запуск завершився без падіння")


def describe(thread_id: str) -> dict:
    app = build_app(open_checkpointer())
    snapshot = app.get_state(make_config(thread_id))
    if not snapshot.values:
        return {"thread_id": thread_id, "exists": False}
    values = snapshot.values
    history = list(app.get_state_history(make_config(thread_id)))
    return {
        "thread_id": thread_id,
        "exists": True,
        "next": list(snapshot.next),
        "current_step": values.get("current_step"),
        "plan": values.get("plan"),
        "results": values.get("results"),
        "completed": values.get("completed"),
        "checkpoints": len(history),
        "checkpoint_id": snapshot.config["configurable"]["checkpoint_id"],
        "saved_at": snapshot.created_at,
    }


def cmd_inspect(thread_id: str) -> None:
    info = describe(thread_id)
    print(f"[PID {os.getpid()}] Стан thread_id={thread_id} з {config.STATE_DB_PATH.name}:")
    if not info["exists"]:
        print("  thread не знайдено — чистий стан")
        return
    print(f"  checkpoint: {info['checkpoint_id']} ({info['saved_at']}), усього checkpoints: {info['checkpoints']}")
    print(f"  наступний вузол: {info['next'] or 'немає (завершено)'}; completed={info['completed']}")
    print(f"  виконано кроків: {info['current_step']} з {len(info['plan'])}")
    for i, step in enumerate(info["plan"]):
        mark = "✔" if i < info["current_step"] else "·"
        print(f"   {mark} {i + 1}. {step}")
    for result in info["results"]:
        print(f"  {result[:300]}{'…' if len(result) > 300 else ''}")


def cmd_resume(thread_id: str) -> None:
    app = build_app(open_checkpointer())
    cfg = make_config(thread_id)
    snapshot = app.get_state(cfg)
    if not snapshot.next:
        print(f"Thread {thread_id} не має незавершеного запуску")
        return
    print(f"[PID {os.getpid()}] Відновлюємо thread_id={thread_id}: крок {snapshot.values['current_step']} "
          f"з {len(snapshot.values['plan'])}, наступний вузол {snapshot.next}")
    # None як вхід = продовжити з останнього checkpoint, нічого не починаючи заново
    stream_run(app, None, cfg)
    summary = export_run(app, thread_id)
    planner_runs = sum(1 for e in summary["events"] if e["node"] == "planner")
    print(f"\n=== Відповідь ===\n{summary['final_answer']}")
    print(f"\nPlanner запускався {planner_runs} раз(и); кроків виконано {summary['current_step']}; completed={summary['completed']}")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / f"persistence_{thread_id}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def cmd_threads() -> None:
    with sqlite3.connect(config.STATE_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT thread_id, COUNT(*) FROM checkpoints WHERE checkpoint_ns = '' GROUP BY thread_id ORDER BY thread_id"
        ).fetchall()
    print(f"Threads у {config.STATE_DB_PATH.name} ({config.STATE_DB_PATH.stat().st_size // 1024} КБ):")
    for thread_id, count in rows:
        info = describe(thread_id)
        status = "завершено" if info["completed"] else f"зупинено перед {info['next']}"
        first_step = (info["plan"] or ["—"])[0]
        print(f"  {thread_id:22s} checkpoints {count:3d}  кроків {info['current_step']}/{len(info['plan'])}  {status}  | план: {first_step[:70]}")


def run_child(*args: str) -> int:
    """Запустити окремий процес Python — справжній «перезапуск» програми."""
    print(f"\n$ python demo_persistence.py {' '.join(args)}")
    sys.stdout.flush()
    return subprocess.run([sys.executable, "-u", __file__, *args], check=False).returncode


def cmd_all() -> None:
    config.RESULTS_DIR.mkdir(exist_ok=True)
    print("=" * 80 + "\n1. Запускаємо агента і «вбиваємо» процес після 2-го кроку")
    code = run_child("start", "--thread", "persist-lviv", "--crash-after", "2", QUERIES["persist-lviv"])
    print(f"Процес завершився з кодом {code}")

    print("\n" + "=" * 80 + "\n2. Новий процес бачить збережений стан")
    run_child("inspect", "--thread", "persist-lviv")

    print("\n" + "=" * 80 + "\n3. Інша сесія (інший thread_id) працює незалежно; її теж зупиняємо після 1-го кроку")
    code = run_child("start", "--thread", "persist-odesa", "--crash-after", "1", QUERIES["persist-odesa"])
    print(f"Процес завершився з кодом {code}")
    run_child("inspect", "--thread", "persist-new-session")
    run_child("threads")

    print("\n" + "=" * 80 + "\n4. Продовжуємо persist-lviv з того самого місця")
    run_child("resume", "--thread", "persist-lviv")

    print("\n" + "=" * 80 + "\n5. persist-odesa не змінився, продовжуємо його окремо")
    run_child("inspect", "--thread", "persist-odesa")
    run_child("resume", "--thread", "persist-odesa")
    run_child("threads")


def main() -> None:
    parser = argparse.ArgumentParser(description="Демо persistence на SqliteSaver")
    parser.add_argument("command", nargs="?", default="all", choices=["all", "start", "inspect", "resume", "threads"])
    parser.add_argument("query", nargs="?")
    parser.add_argument("--thread", default="persist-lviv")
    parser.add_argument("--crash-after", type=int, default=None)
    args = parser.parse_args()

    if args.command == "start":
        cmd_start(args.thread, args.query or QUERIES.get(args.thread, QUERIES["persist-lviv"]), args.crash_after)
    elif args.command == "inspect":
        cmd_inspect(args.thread)
    elif args.command == "resume":
        cmd_resume(args.thread)
    elif args.command == "threads":
        cmd_threads()
    else:
        cmd_all()


if __name__ == "__main__":
    main()
