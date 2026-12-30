# VoxGraph: voice bot and chatbot built on LangGraph

Customer support bot for two demo clients (health insurance, online grocery), configured by JSON.

    mic → WebSocket → speech-to-text → LangGraph → text-to-speech → speaker
    chat widget → WebSocket → LangGraph → text

- **LangGraph** runs the conversation, with per-call memory (`app/graph.py`)
- **sherpa-onnx** does speech-to-text (Zipformer) and text-to-speech (Piper) on CPU (`app/speech.py`)
- **FastAPI** handles WebSockets, barge-in and the embeddable widget with CSP (`app/server.py`)
- **LangChain + Groq** optionally answers off-topic questions (`app/llm.py`)

```mermaid
graph TD
  start --> understand
  understand -.-> control & repeat & ask_slot & lookup & answer & fallback
  control & repeat & ask_slot & lookup & answer & fallback --> remember --> done
```

## Run
    pip install -r requirements.txt
    ./download_models.sh
    uvicorn app.server:app --port 8000      # http://localhost:8000
    python -m pytest -q
    export GROQ_API_KEY=...                  # optional

Demo data: claim 1234, policy 5678, order 4321.

## Measured
One run on 2 CPU cores, server and load client on the same machine, 400 ms endpointing, no LLM.
Caller audio is synthetic (the bot's own voice) and test phrases were written by the author.

| Metric | Result |
|---|---|
| End of speech to first audio, p50 / p95 (28 calls) | 1150 / 1480 ms |
| Intent accuracy, text (53 phrases written after tuning) | 88.7% |
| Intent accuracy through voice (28 insurance calls) | 89.3% |
| Off-topic phrases rejected | 9 of 12 |
| Word error rate | 16.3% |
| Interrupt stop time, p50 (10 trials) | 1131 ms |
| 8 concurrent calls, p95 first audio | 1494 ms |

Reproduce with `python -m bench.eval_intents` and `bench/run.sh name 0.4`.

## Limits
The LLM path is tested with a fake model only, never against Groq. No telephony, no real client data,
mock business API with no caller authentication, microphone page not tested in a real browser.
Conversation memory is in-process, so it is lost on restart and not shared between servers.
