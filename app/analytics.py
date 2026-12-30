"""Summarise conversation logs: containment, fallbacks, drop-offs, latency."""
import json, sys
from collections import Counter, defaultdict
from .logs import LOG

def summarise(rows):
    sessions = defaultdict(list)
    for r in rows:
        sessions[r["sid"]].append(r)
    if not sessions:
        return {"sessions": 0}
    n = len(sessions)
    escalated = sum(any(r["escalate"] for r in s) for s in sessions.values())
    dropped = sum(s[-1]["intent"] not in ("goodbye",) and not s[-1]["escalate"] for s in sessions.values())
    return {"sessions": n, "turns": len(rows),
            "containment_pct": round(100 * (n - escalated) / n, 1),
            "fallback_turn_pct": round(100 * sum(r["intent"] == "fallback" for r in rows) / len(rows), 1),
            "ended_without_goodbye_pct": round(100 * dropped / n, 1),
            "top_intents": Counter(r["intent"] for r in rows).most_common(5),
            "unhandled_utterances": [r["user"] for r in rows if r["intent"] == "fallback"][:20]}

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else LOG
    print(json.dumps(summarise([json.loads(l) for l in open(path)]), indent=2))
