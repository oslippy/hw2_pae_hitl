#!/usr/bin/env bash
# Прогнати всі демонстрації послідовно (потрібен NVIDIA_API_KEY у .env або в оточенні).
# Вивід кожної зберігається в results/<назва>.log.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-.venv/bin/python}
mkdir -p results
run() {
    local log=$1; shift
    echo "=== $* ($(date +%H:%M:%S)) ==="
    "$PY" -u "$@" > "results/$log.log" 2>&1
    echo "=== $log exit=$? ($(date +%H:%M:%S)) ==="
}
run demo_hitl              demo_hitl.py
run demo_plan_execute      demo_plan_execute.py PE-1 PE-2 PE-3 PE-4
run demo_plan_execute_pe5  demo_plan_execute.py PE-5
run demo_rag_retrieval     demo_rag.py retrieval
run demo_rag_agent         demo_rag.py agent
run demo_persistence       demo_persistence.py
