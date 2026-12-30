"""Run with:  pytest      No API key or internet needed: a fake Groq server runs locally."""
import io, json, threading, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from langchain_core.language_models import FakeListChatModel
from streamlit.testing.v1 import AppTest
import bot, speech

def test_claim_flow():
    b = bot.Chatbot()
    assert "claim number" in b.reply("what is my claim status")
    assert "under review" in b.reply("one, two, three, four")

def test_premium_in_one_sentence():
    assert "12,400" in bot.Chatbot().reply("premium for policy 5678")

def test_wrong_number_can_be_retried():
    b = bot.Chatbot()
    b.reply("track my claim")
    assert "could not find" in b.reply("9999")
    assert "approved" in b.reply("2468")

def test_cancel_repeat_and_handoff():
    b = bot.Chatbot()
    first = b.reply("when is my premium due")
    assert b.reply("say that again") == first
    assert "cancelled" in b.reply("never mind")
    assert "human agent" in b.reply("connect me to a human")

def test_users_do_not_share_memory():
    a, b = bot.Chatbot(), bot.Chatbot()
    a.reply("track my claim")
    assert "under review" not in b.reply("1234")

def test_llm_answer_is_used():
    llm = FakeListChatModel(responses=["Upload your bills in the app within 30 days."])
    assert "30 days" in bot.Chatbot(llm).reply("how do I file a claim")

def test_invented_number_is_blocked():
    llm = FakeListChatModel(responses=["You will get 50000 rupees."])
    assert bot.Chatbot(llm).reply("what is my cover") == bot.UNSURE

def test_llm_failure_is_handled():
    assert "trouble" in bot.Chatbot(FakeListChatModel(responses=[])).reply("hello")

def test_text_to_speech_makes_wav():
    with wave.open(io.BytesIO(speech.text_to_speech("Hello there."))) as w:
        assert w.getnframes() > 1000

@pytest.fixture
def fake_groq(monkeypatch):
    """Imitates Groq's two endpoints so the real SDK code runs."""
    seen = {"paths": [], "fail_model": None, "logprob": -0.2}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen["paths"].append(self.path)
            status = 200
            if "transcriptions" in self.path:
                data = {"text": "what is my claim status",
                        "segments": [{"no_speech_prob": 0.01, "avg_logprob": seen["logprob"]}]}
            else:
                request = json.loads(body)
                seen["request"] = request
                if request["model"] == seen["fail_model"]:
                    status, data = 400, {"error": {"message": "unavailable"}}
                else:
                    data = {"id": "1", "object": "chat.completion", "created": 0, "model": request["model"],
                            "choices": [{"index": 0, "finish_reason": "stop", "message":
                                         {"role": "assistant", "content": "Search hospitals in the app."}}]}
            out = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers(); self.wfile.write(out)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setenv("GROQ_BASE_URL", url)
    monkeypatch.setenv("GROQ_API_BASE", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield seen
    server.shutdown()

def test_speech_to_text_request(fake_groq):
    assert speech.speech_to_text(b"audio") == ("what is my claim status", True)
    fake_groq["logprob"] = -2.0
    assert speech.speech_to_text(b"audio")[1] is False

def test_groq_llm_and_backup_model(fake_groq):
    fake_groq["fail_model"] = "openai/gpt-oss-20b"
    assert bot.Chatbot(bot.make_llm()).reply("which hospitals are cashless") == "Search hospitals in the app."
    assert fake_groq["request"]["model"] == "openai/gpt-oss-120b"
    assert fake_groq["request"]["reasoning_effort"] == "low"

def test_streamlit_typed_chat(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.chat_input[0].set_value("track my claim").run()
    app.chat_input[0].set_value("1234").run()
    assert not app.exception
    assert "under review" in app.session_state["messages"][-1][1]
    assert app.session_state["audio"][:4] == b"RIFF"
