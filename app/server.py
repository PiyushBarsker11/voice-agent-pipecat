import asyncio, re, time, uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from .engine import load_bots
from .graph import Session
from .llm import make_llm
from .logs import log

WEB = Path(__file__).resolve().parent.parent / "web"
state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    from .speech import Speech, STT_DIR
    state["bots"] = load_bots()
    state["llm"] = make_llm()
    state["speech"] = Speech() if STT_DIR.exists() else None
    state["tts_pool"] = ThreadPoolExecutor(max_workers=2)
    # In-process mock CRM; a real client integration replaces the base URL.
    state["crm"] = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://crm", timeout=3.0)
    yield
    await state["crm"].aclose()

app = FastAPI(title="VoxGraph", lifespan=lifespan)

async def crm(path):
    try:
        r = await state["crm"].get(path)
        return r.json() if r.status_code == 200 else None
    except httpx.HTTPError:
        return None

MOCK = {"claims": {"1234": {"status": "under review", "eta": "5 working days"}},
        "premiums": {"5678": {"amount": "12,400", "due": "15 January"}},
        "orders": {"4321": {"status": "out for delivery", "eta": "within 30 minutes"}}}

@app.get("/mock/{kind}/{key}")
def mock(kind: str, key: str):
    if key not in MOCK.get(kind, {}):
        raise HTTPException(404)
    return MOCK[kind][key]

def get_bot(tenant):
    if tenant not in state["bots"]:
        raise HTTPException(404, "unknown tenant")
    return state["bots"][tenant]

@app.get("/widget/{tenant}", response_class=HTMLResponse)
def widget(tenant: str, mode: str = "chat"):
    cfg = get_bot(tenant).cfg
    page = "voice.html" if mode == "voice" else "widget.html"
    csp = ("default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
           f"frame-ancestors 'self' {' '.join(cfg['allowed_origins'])}; base-uri 'none'")
    return HTMLResponse((WEB / page).read_text(), headers={"Content-Security-Policy": csp,
                        "X-Content-Type-Options": "nosniff"})

@app.get("/static/{name}")
def static(name: str):
    path = WEB / Path(name).name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)

@app.get("/")
def demo():
    return FileResponse(WEB / "demo.html")

async def accept(ws: WebSocket, tenant: str):
    bot = state["bots"].get(tenant)
    origin = ws.headers.get("origin")
    same = origin and origin.split("//")[-1] == ws.headers.get("host")
    if not bot or (origin and not same and origin not in bot.cfg["allowed_origins"]):
        await ws.close(code=1008)
        return None
    await ws.accept()
    return Session(bot, crm, state["llm"])

@app.websocket("/ws/chat/{tenant}")
async def chat(ws: WebSocket, tenant: str):
    session = await accept(ws, tenant)
    if not session:
        return
    sid = uuid.uuid4().hex[:8]
    try:
        while True:
            text = (await ws.receive_text())[:500]
            t0 = time.perf_counter()
            turn = await session.handle(text)
            ms = (time.perf_counter() - t0) * 1000
            await ws.send_json({"reply": turn.text, "intent": turn.intent, "escalate": turn.escalate, "end": turn.end})
            log(sid=sid, tenant=tenant, channel="chat", user=text, bot=turn.text, intent=turn.intent,
                confidence=round(turn.confidence, 3), escalate=turn.escalate, ms=round(ms, 2))
            if turn.end or turn.escalate:
                await ws.close()
                return
    except WebSocketDisconnect:
        pass
    finally:
        session.close()

@app.websocket("/ws/voice/{tenant}")
async def voice(ws: WebSocket, tenant: str):
    """Client sends 16 kHz mono PCM16 frames; server sends JSON events and PCM16 audio."""
    session = await accept(ws, tenant)
    if not session:
        return
    speech = state["speech"]
    if not speech:
        await ws.close(code=1011)
        return
    sid = uuid.uuid4().hex[:8]
    stream, loop = speech.stream(), asyncio.get_running_loop()
    speaking: asyncio.Task | None = None

    async def speak(text, final_at):
        t0 = time.perf_counter()
        turn = await session.handle(text)
        logic_ms = (time.perf_counter() - t0) * 1000
        await ws.send_json({"type": "reply", "text": turn.text, "intent": turn.intent, "escalate": turn.escalate})
        first_ms = None
        try:
            # sentence-level synthesis: the caller hears sentence 1 while the rest is generated
            for sentence in filter(None, re.split(r"(?<=[.!?])\s+", turn.text)):
                pcm, rate = await loop.run_in_executor(state["tts_pool"], speech.synth, sentence)
                if first_ms is None:
                    first_ms = (time.perf_counter() - final_at) * 1000
                    await ws.send_json({"type": "audio_start", "rate": rate})
                for i in range(0, len(pcm), 6400):
                    await ws.send_bytes(pcm[i:i + 6400])
            await ws.send_json({"type": "audio_end"})
        finally:
            log(sid=sid, tenant=tenant, channel="voice", user=text, bot=turn.text, intent=turn.intent,
                confidence=round(turn.confidence, 3), escalate=turn.escalate,
                logic_ms=round(logic_ms, 2), first_audio_ms=round(first_ms or 0, 1))

    playing = False   # true until the client reports that playback finished
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text") == "playback_done":
                playing = False
                continue
            if not msg.get("bytes"):
                continue
            text, end = speech.feed(stream, msg["bytes"])
            # barge-in: two or more words from the caller while the bot is talking
            busy = playing or (speaking and not speaking.done())
            if busy and len(text.split()) >= 2:
                if speaking:
                    speaking.cancel()
                playing = False
                await ws.send_json({"type": "clear", "heard": text})
            if end and text:
                if speaking and not speaking.done():
                    speaking.cancel()
                await ws.send_json({"type": "transcript", "text": text})
                speaking, playing = asyncio.create_task(speak(text, time.perf_counter())), True
    except WebSocketDisconnect:
        pass
    finally:
        if speaking:
            speaking.cancel()
        session.close()
