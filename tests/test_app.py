import asyncio, os, tempfile
os.environ["LOG_FILE"] = os.path.join(tempfile.mkdtemp(), "t.jsonl")
import httpx, pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from langchain_core.language_models import FakeListChatModel
from app.engine import extract_digits, load_bots
from app.graph import GRAPH, Session
from app.llm import make_llm
from app.logs import mask
from app.server import app
from app.analytics import summarise

BOTS = load_bots()
DATA = {"/mock/claims/1234": {"status": "under review", "eta": "5 days"}}
async def api(path): return DATA.get(path)
def run(*texts, **kw):
    s = Session(BOTS["securelife"], api, **kw)
    async def go(): return [await s.handle(t) for t in texts]
    return asyncio.run(go())

def test_digits():
    assert extract_digits("one two three four", 4) == "1234"
    assert extract_digits("12", 4) is None

def test_slot_filling_calls_api():
    a, b = run("track my claim", "one two three four")
    assert "claim number" in a.text and "under review" in b.text

def test_unknown_record_escalates():
    assert run("track my claim", "9999")[-1].escalate

def test_interrupting_slot_with_human_request():
    assert run("track my claim", "talk to a human")[-1].escalate

def test_cancel_clears_pending():
    assert run("track my claim", "never mind", "1234")[-1].intent != "claim_status"

def test_repeat():
    a, b = run("how do i file a claim", "say that again")
    assert a.text == b.text

def test_repeated_fallback_escalates():
    turns = run("sing a song", "set an alarm", "put on the radio")
    assert turns[-1].intent == "auto_escalation" and turns[-1].escalate

def test_llm_only_for_out_of_scope():
    async def llm(persona, text): return "From the LLM."
    assert run("sing a song", llm=llm)[0].intent == "llm_answer"
    assert run("how do i file a claim", llm=llm)[0].intent == "file_claim"

def test_llm_chain_with_fake_model():
    ask = make_llm(FakeListChatModel(responses=[" ok "]))
    assert asyncio.run(ask("p", "q")) == "ok"

def test_llm_failure_returns_none():
    ask = make_llm(FakeListChatModel(responses=[]))     # raises inside the model
    assert asyncio.run(ask("p", "q")) is None

def test_llm_invented_number_is_blocked():
    async def llm(persona, text): return "Your refund is 5000 rupees."
    assert run("sing a song", llm=llm)[0].intent == "fallback"

def test_graph_keeps_sessions_apart():
    async def go():
        a, b = Session(BOTS["securelife"], api), Session(BOTS["securelife"], api)
        await a.handle("track my claim")
        return await b.handle("1234")
    assert asyncio.run(go()).intent != "claim_status"

def test_graph_has_expected_nodes():
    assert {"understand", "control", "lookup", "answer", "fallback"} <= set(GRAPH.get_graph().nodes)

def test_masking():
    assert "1234" not in mask("claim 1234") and "three" not in mask("one two three four")

def test_csp_and_websocket_origin():
    with TestClient(app) as c:
        assert "frame-ancestors" in c.get("/widget/securelife").headers["content-security-policy"]
        with c.websocket_connect("/ws/chat/securelife") as ws:
            ws.send_text("track my claim"); ws.receive_json()
            ws.send_text("1234")
            assert "under review" in ws.receive_json()["reply"]
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/ws/chat/securelife", headers={"origin": "https://evil.example"}) as ws:
                ws.receive_text()

def test_summary():
    rows = [{"sid": "a", "intent": "goodbye", "escalate": False},
            {"sid": "b", "intent": "fallback", "escalate": True, "user": "x"}]
    assert summarise(rows)["containment_pct"] == 50.0
