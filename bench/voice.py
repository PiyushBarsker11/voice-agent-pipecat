"""Stream synthetic caller audio in real time to /ws/voice and time the replies.
Usage: start the server, then  python -m bench.voice"""
import asyncio, json, re, sys, time
import numpy as np, websockets
from app.engine import load_bots
from app.speech import Speech
from bench.testset_final import T

URL = "ws://127.0.0.1:8000/ws/voice/securelife"
FRAME = 3200  # 100 ms of 16 kHz PCM16

def clip(speech, text):
    pcm, rate = speech.synth(text)
    assert rate == 16000
    a = np.frombuffer(pcm, np.int16)
    loud = np.nonzero(np.abs(a) > 500)[0]
    return a[loud[0]:loud[-1] + 1].tobytes()

async def stream(ws, audio, marks):
    """Send speech then silence at real-time pace until cancelled."""
    start = time.perf_counter()
    marks["speech_start"] = start
    frames = [audio[i:i + FRAME].ljust(FRAME, b"\0") for i in range(0, len(audio), FRAME)]
    n = 0
    while True:
        await ws.send(frames[n] if n < len(frames) else b"\0" * FRAME)
        n += 1
        if n == len(frames):
            marks["speech_end"] = time.perf_counter() + 0.1
        await asyncio.sleep(max(0, start + n * 0.1 - time.perf_counter()))

async def call(audio):
    marks, out = {}, {}
    async with websockets.connect(URL) as ws:
        sender = asyncio.create_task(stream(ws, audio, marks))
        try:
            async with asyncio.timeout(20):
                while True:
                    m = await ws.recv()
                    now = time.perf_counter()
                    if isinstance(m, bytes):
                        out["first_audio_ms"] = (now - marks["speech_end"]) * 1000
                        break
                    m = json.loads(m)
                    if m["type"] == "transcript":
                        out["heard"] = m["text"]
                        out["transcript_ms"] = (now - marks["speech_end"]) * 1000
                    if m["type"] == "reply":
                        out["intent"] = m["intent"]
        except TimeoutError:
            pass
        sender.cancel()
    return out

async def barge(question, interrupt):
    marks = {}
    async with websockets.connect(URL) as ws:
        sender = asyncio.create_task(stream(ws, question, marks))
        async with asyncio.timeout(20):
            while not isinstance(await ws.recv(), bytes):
                pass
            sender.cancel()                      # the bot is now "playing"
            sender = asyncio.create_task(stream(ws, interrupt, marks))
            while True:
                m = await ws.recv()
                if isinstance(m, str) and json.loads(m)["type"] == "clear":
                    break
        sender.cancel()
    return (time.perf_counter() - marks["speech_start"]) * 1000

def pct(v, q): return round(float(np.percentile(v, q))) if v else None

def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j-1] + 1, prev + (rw != hw))
    return d[-1], len(r)

async def main():
    speech, bot = Speech(), load_bots()["securelife"]
    cases = [(g, u) for g, us in T["securelife"].items() for u in us]
    audio = [clip(speech, u) for _, u in cases]
    runs, errs, words, ok = [], 0, 0, 0
    for (gold, ref), a in zip(cases, audio):
        r = await call(a)
        e, n = wer(ref, r.get("heard", "")); errs += e; words += n
        ok += r.get("intent") == gold
        runs.append({"ref": ref, "gold": gold, **r})
    done = [r for r in runs if "first_audio_ms" in r]
    res = {"calls": len(runs), "answered": len(done), "wer_pct": round(100 * errs / words, 1),
           "voice_intent_accuracy_pct": round(100 * ok / len(runs), 1)}
    for k in ("transcript_ms", "first_audio_ms"):
        res[k] = {"p50": pct([r[k] for r in done if k in r], 50), "p95": pct([r[k] for r in done if k in r], 95)}
    q, i = clip(speech, "how do i file a claim"), clip(speech, "wait i want to talk to a human")
    b = [await barge(q, i) for _ in range(10)]
    res["barge_in_ms"] = {"n": len(b), "p50": pct(b, 50), "max": round(max(b))}
    res["concurrency"] = {}
    for c in (1, 3, 5, 8):
        got = await asyncio.gather(*(call(audio[k % len(audio)]) for k in range(c)))
        v = [r["first_audio_ms"] for r in got if "first_audio_ms" in r]
        res["concurrency"][c] = {"answered": len(v), "p50_ms": pct(v, 50), "p95_ms": pct(v, 95)}
    print(json.dumps(res, indent=1))
    json.dump({**res, "runs": runs}, open(sys.argv[1] if len(sys.argv) > 1 else "results/voice.json", "w"), indent=1)

if __name__ == "__main__":
    asyncio.run(main())
