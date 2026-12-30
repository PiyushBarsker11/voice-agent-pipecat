#!/usr/bin/env bash
# usage: bench/run.sh <name> [ENDPOINT_SILENCE]
set -e
ENDPOINT_SILENCE=${2:-0.6} LOG_FILE=/tmp/bench_$1.jsonl uvicorn app.server:app --port 8000 --log-level warning &
P=$!; trap "kill -9 $P; wait $P 2>/dev/null || true" EXIT
until curl -s -o /dev/null http://127.0.0.1:8000/; do sleep 1; done
python -m bench.voice results/voice_$1.json
