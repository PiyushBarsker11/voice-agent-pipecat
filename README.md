# SecureLife voice assistant (demo)

A support chatbot you can talk to. Demo company, demo data.

    your voice → Groq Whisper (speech to text) → LangGraph → reply → Piper (text to speech) → speaker

## Run it
Needs Python 3.11 to 3.13 (3.12 recommended).

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Mac or Linux
    pip install -r requirements.txt
    streamlit run app.py

1. Get a free key at https://console.groq.com/keys
2. Copy `.env.example` to `.env` and paste the key there. Never commit `.env`.

The first reply downloads the voice (about 60 MB) once.

## Cost
Groq's free plan needs no card. Do not add a payment method and you cannot be billed; when you hit a
limit, requests fail until it resets. Check your limits in the Groq console. The voice runs on your computer.

## Try saying
- "What is my claim status?" then "one two three four"
- "When is my premium due for policy 5678?"
- "How do I file a claim?"
- "Say that again" · "Cancel" · "Connect me to a human"

## Files
| File | What it does |
|---|---|
| `bot.py` | LangGraph conversation: routing, lookups, LLM answer, number check |
| `speech.py` | Speech to text and text to speech |
| `app.py` | Streamlit page |
| `test_bot.py` | Tests (`pytest`), no key needed |

## How to explain it
1. **Flow:** `route` reads the sentence and picks one node. `pending` remembers that we asked for a number.
2. **Memory:** the checkpointer keeps one memory per browser session, so users do not mix.
3. **No made-up figures:** amounts and dates come from data, and an LLM reply with an unknown number is replaced.
4. **Unclear audio:** Whisper's confidence scores are checked, and the bot asks again instead of guessing.
5. **Failures:** automatic retries, then a backup model, then a polite message.

## Limits
Press-to-talk, not a live phone call: no interrupting the bot. Routing uses keywords, so unusual wording
goes to the LLM. English only. No caller verification, so never connect it to real customer data.
