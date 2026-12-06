"""Завдання 1. Plan-and-Execute на прикладах різної складності.

    python demo_plan_execute.py            # усі приклади
    python demo_plan_execute.py PE-3       # один приклад

Для кожного прикладу зберігається траєкторія results/plan_execute_<id>.json
(план, кроки з викликами tools, рішення replanner, відповідь), а зведена
таблиця — у results/plan_execute_summary.json.
"""

import json
import sys

import config
from plan_execute import build_app, open_checkpointer, run_agent

CASES = [
    {
        "id": "PE-1",
        "complexity": "simple",
        "query": "Яка IP-адреса керування і версія прошивки у kyiv-fw01?",
        "expected_facts": ["10.10.0.13", "7.4.5"],
    },
    {
        "id": "PE-2",
        "complexity": "medium",
        "query": "Які комутатори у Львові мають застарілу прошивку або прострочену гарантію?",
        "expected_facts": ["lviv-core-sw01", "lviv-acc-sw01", "21.4R3-S8", "WC.16.11.0021"],
    },
    {
        "id": "PE-3",
        "complexity": "complex",
        "query": (
            "Підготуй звіт по ЦОД Львів: які пристрої потребують оновлення прошивки або заміни, "
            "на яку модель замінити ті, що зняті з продажу, і коли за регламентом найближче можна "
            "оновити core-комутатор."
        ),
        "expected_facts": ["lviv-core-sw01", "lviv-edge-rt01", "lviv-acc-sw01", "EX4400-48P"],
    },
    {
        "id": "PE-4",
        "complexity": "adaptive",
        "query": "Заплануй оновлення прошивки kyiv-core-sw02 до рекомендованої версії в найближче вікно обслуговування.",
        # прошивка вже актуальна: агент має помітити це й не планувати зайву ризикову дію
        "expected_facts": ["17.12.4"],
    },
    {
        "id": "PE-5",
        "complexity": "recovery",
        # kyiv-core-sw03 не існує: план, складений під цей hostname, стає хибним після першого кроку
        "query": "Перевір прошивку й гарантію комутатора kyiv-core-sw03 та всіх пристроїв, підключених до нього напряму.",
        "expected_facts": ["kyiv-core-sw03"],
    },
]


def check_facts(answer: str | None, facts: list[str]) -> list[str]:
    return [fact for fact in facts if fact.lower() not in (answer or "").lower()]


def main() -> None:
    selected = [c for c in CASES if c["id"] in sys.argv[1:]] or CASES
    app = build_app(open_checkpointer())
    config.RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for case in selected:
        thread_id = f"demo-{case['id'].lower()}"
        app.checkpointer.delete_thread(thread_id)
        print(f"\n{'=' * 80}\n{case['id']} ({case['complexity']}) | thread_id={thread_id}\nЗапит: {case['query']}")
        # для PE-4 рішення людини не знадобиться; якщо агент таки попросить підтвердження — відхиляємо
        summary = run_agent(app, case["query"], thread_id, decide=lambda r: {"decision": "reject", "reason": "демо без підтверджень"})
        missing = check_facts(summary["final_answer"], case["expected_facts"])
        decisions = [e["action"] for e in summary["events"] if e["node"] == "replanner"]
        row = {
            "id": case["id"],
            "complexity": case["complexity"],
            "planned_steps": len(summary["initial_plan"]),
            "executed_steps": summary["current_step"],
            "replans": summary["replans"],
            "replanner_decisions": decisions,
            "tools_used": summary["tools_used"],
            "approval_requests": sum(1 for e in summary["events"] if e["node"] == "human_approval"),
            "duration_s": summary["duration_s"],
            "missing_facts": missing,
            "status": "success" if summary["completed"] and not missing else "partial",
        }
        rows.append(row)
        path = config.RESULTS_DIR / f"plan_execute_{case['id']}.json"
        path.write_text(json.dumps({**case, **summary, "check": row}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"\nПеревірка фактів: {'усі на місці' if not missing else 'бракує ' + ', '.join(missing)}")

    print(f"\n{'=' * 80}\nЗведення")
    for r in rows:
        print(f"{r['id']} {r['complexity']:9s} план {r['planned_steps']} → виконано {r['executed_steps']}, "
              f"replans {r['replans']}, рішення {r['replanner_decisions']}, tools {r['tools_used']}, "
              f"{r['duration_s']} с, {r['status']}")
    summary_path = config.RESULTS_DIR / "plan_execute_summary.json"
    existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else []
    merged = {r["id"]: r for r in existing} | {r["id"]: r for r in rows}
    summary_path.write_text(json.dumps(sorted(merged.values(), key=lambda r: r["id"]), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
