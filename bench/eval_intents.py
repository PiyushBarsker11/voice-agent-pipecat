import json, time
from app.engine import load_bots
import sys, importlib
T = importlib.import_module("bench." + (sys.argv[1] if len(sys.argv) > 1 else "testset_final")).T

bots, rows, times = load_bots(), [], []
for tenant, cases in T.items():
    for gold, utterances in cases.items():
        for u in utterances:
            t0 = time.perf_counter(); pred, p = bots[tenant].classify(u); times.append((time.perf_counter()-t0)*1000)
            rows.append((tenant, u, gold, pred, round(p, 3)))
ok = sum(g == p for *_, g, p, _ in rows)
oos = [r for r in rows if r[2] == "fallback"]
res = {"test_utterances": len(rows), "accuracy_pct": round(100*ok/len(rows), 1),
       "out_of_scope_rejected": f"{sum(r[3]=='fallback' for r in oos)}/{len(oos)}",
       "classify_ms_p50": round(sorted(times)[len(times)//2], 2),
       "errors": [r for r in rows if r[2] != r[3]]}
print(json.dumps(res, indent=1)); json.dump(res, open("results/intents.json", "w"), indent=1)
