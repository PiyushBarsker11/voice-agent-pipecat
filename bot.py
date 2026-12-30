"""The conversation logic, as a small LangGraph graph.

    route -> lookup | ask_number | handoff | cancel | repeat | answer
"""
import logging, os, re, uuid
from typing import TypedDict
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

# Demo data. A real project would call the company's API here.
CLAIMS = {"1234": "Claim 1234 is under review. You should hear back in 5 working days.",
          "2468": "Claim 2468 is approved. The money should arrive in 3 working days."}
PREMIUMS = {"5678": "Policy 5678 has a premium of 12,400 rupees, due on 15 January."}
RECORDS = {"claim": CLAIMS, "policy": PREMIUMS}

FAQ = """To file a claim, upload the discharge summary, bills and ID proof in the app within 30 days of discharge.
Cashless network hospitals can be searched by pin code in the app under Hospitals.
Customers can ask for a human agent at any time."""

SYSTEM = f"""You are Asha, a voice support agent for SecureLife health insurance (a demo company).
Your words are spoken aloud: use at most two short sentences, with no lists, markdown, symbols or emojis.
Answer ONLY from the facts below. If the answer is not there, say you do not know and offer a human agent.
Facts:
{FAQ}"""

UNSURE = "I am not sure about that. I can connect you to a human agent."
WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine".split())}

class State(TypedDict, total=False):
    text: str            # what the user just said
    route: str           # which node handles it
    pending: str         # "claim" or "policy" while we wait for a number
    number: str
    reply: str
    last_reply: str
    history: list        # recent (role, text) pairs for the LLM

def find_number(text):
    """'one two three four', '1 2 3 4' and '1234' all give '1234'."""
    tokens = re.findall(r"\d|[a-z]+", text.lower())
    digits = "".join(t if t.isdigit() else WORDS.get(t, "") for t in tokens)
    return digits if len(digits) == 4 else None

def route(state: State):
    text = state["text"].lower()
    number, pending = find_number(text), state.get("pending", "")
    if re.search(r"\b(human|agent|representative|real person)\b", text):
        return {"route": "handoff"}
    if re.search(r"\b(cancel|never mind|forget it)\b", text):
        return {"route": "cancel"}
    if re.search(r"\b(repeat|say (that|it) again|pardon)\b", text):
        return {"route": "repeat"}
    if re.search(r"claim.*\b(status|approved|update)\b|\b(status|track|check)\b.*claim", text):
        kind = "claim"
    elif re.search(r"\b(premium|renewal|renew)\b", text):
        kind = "policy"
    elif pending and re.search(r"\d|\b(" + "|".join(WORDS) + r")\b", text):
        kind = pending
    else:
        return {"route": "answer"}
    return {"route": "lookup" if number else "ask_number", "pending": kind, "number": number or ""}

def ask_number(state: State):
    return {"reply": f"Please tell me your four digit {state['pending']} number."}

def lookup(state: State):
    """Amounts and dates come straight from the data, never from the LLM."""
    record = RECORDS[state["pending"]].get(state["number"])
    if record:
        return {"reply": record, "pending": ""}
    return {"reply": f"I could not find that {state['pending']} number. Please say it again."}

def handoff(state: State):
    return {"reply": "Sure, I am transferring you to a human agent now.", "pending": ""}

def cancel(state: State):
    return {"reply": "Okay, I have cancelled that. What else can I do for you?", "pending": ""}

def repeat(state: State):
    return {"reply": state.get("last_reply") or "I have not said anything yet."}

def make_llm():
    if not os.getenv("GROQ_API_KEY"):
        return None
    def model(name):
        return ChatGroq(model=name, temperature=0.2, max_tokens=500, timeout=10, max_retries=2,
                        reasoning_effort="low")
    # if the first model fails or is rate limited, try the second
    return model(os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")).with_fallbacks(
        [model(os.getenv("GROQ_BACKUP_MODEL", "openai/gpt-oss-120b"))])

def invented_numbers(reply, question):
    """Numbers in the reply that appear in neither our facts nor the question."""
    known = set(re.findall(r"\d+", FAQ + " " + question))
    return [n for n in re.findall(r"\d+", reply) if n not in known]

def build_graph(llm=None):
    def answer(state: State):
        if llm is None:
            return {"reply": "I can help with claim status and premiums. Add a Groq key for other questions."}
        messages = [("system", SYSTEM), *state.get("history", []), ("human", state["text"])]
        try:
            reply = llm.invoke(messages).content.strip()
        except Exception:
            logging.getLogger(__name__).warning("LLM call failed", exc_info=True)
            return {"reply": "I am having trouble right now. Please try again in a minute."}
        if not reply or invented_numbers(reply, state["text"]):
            return {"reply": UNSURE}
        return {"reply": reply}

    def remember(state: State):
        history = state.get("history", []) + [("human", state["text"]), ("ai", state["reply"])]
        update = {"history": history[-6:]}          # keep only the last 3 exchanges
        if state["route"] != "repeat":
            update["last_reply"] = state["reply"]
        return update

    nodes = {"ask_number": ask_number, "lookup": lookup, "handoff": handoff,
             "cancel": cancel, "repeat": repeat, "answer": answer}
    graph = StateGraph(State)
    graph.add_node("route", route)
    graph.add_node("remember", remember)
    for name, node in nodes.items():
        graph.add_node(name, node)
        graph.add_edge(name, "remember")
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", lambda s: s["route"], list(nodes))
    graph.add_edge("remember", END)
    return graph.compile(checkpointer=InMemorySaver())

class Chatbot:
    """One per browser session, so two users never share memory."""
    def __init__(self, llm=None):
        self.graph = build_graph(llm)
        self.config = {"configurable": {"thread_id": uuid.uuid4().hex}}

    def reply(self, text: str) -> str:
        return self.graph.invoke({"text": text}, self.config)["reply"]
