"""The conversation as a LangGraph state graph, used by both chat and voice.

    understand -> control | repeat | lookup | ask_slot | answer | fallback -> END
"""
import re, uuid
from dataclasses import dataclass
from typing import TypedDict
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from .engine import Bot, Turn, extract_digits

class State(TypedDict, total=False):
    # input
    text: str
    # set by `understand`
    intent: str
    confidence: float
    value: str | None          # digits for a lookup
    route: str
    # memory that survives between turns
    pending: str | None        # intent waiting for a number
    misses: int
    last_reply: str
    # output
    reply: str
    escalate: bool
    end: bool

@dataclass
class Deps:                    # things that are not conversation state
    bot: Bot
    api: object
    llm: object = None

def out(reply, escalate=False, end=False, **updates):
    return {"reply": reply, "escalate": escalate, "end": end, **updates}

def understand(state: State, runtime: Runtime[Deps]):
    """Decide which node handles this turn."""
    bot, text, pending = runtime.context.bot, state["text"], state.get("pending")
    if pending:
        value = extract_digits(text, bot.intents[pending]["slot"]["digits"])
        if value:
            return {"route": "lookup", "intent": pending, "value": value, "confidence": 1.0}
    intent, confidence = bot.classify(text)
    spec = bot.intents.get(intent, {})
    base = {"intent": intent, "confidence": confidence, "value": None}
    if spec.get("action") == "repeat":
        return {**base, "route": "repeat"}
    if spec.get("escalate") or spec.get("end") or spec.get("action") == "cancel":
        return {**base, "route": "control"}
    if pending and (intent in ("fallback", pending) or re.search(r"\d", text)):
        return {**base, "route": "fallback"}
    if intent == "fallback":
        return {**base, "route": "fallback"}
    if "slot" in spec:
        value = extract_digits(text, spec["slot"]["digits"])
        return {**base, "route": "lookup" if value else "ask_slot", "value": value}
    return {**base, "route": "answer"}

def control(state: State, runtime: Runtime[Deps]):
    """Human handoff, goodbye and cancel."""
    spec = runtime.context.bot.intents[state["intent"]]
    return out(spec["reply"], spec.get("escalate", False), spec.get("end", False), pending=None, misses=0)

def repeat(state: State):
    return out(state.get("last_reply") or "I have not said anything yet.")

def ask_slot(state: State, runtime: Runtime[Deps]):
    spec = runtime.context.bot.intents[state["intent"]]
    return out(spec["slot"]["prompt"], pending=state["intent"], misses=0)

async def lookup(state: State, runtime: Runtime[Deps]):
    """Call the business API. The reply is a template, so no model writes amounts or dates."""
    spec = runtime.context.bot.intents[state["intent"]]
    slot, value = spec["slot"]["name"], state["value"]
    data = await runtime.context.api(spec["api"].format(**{slot: value}))
    if data is None:
        return out(f"I could not find {value}. Let me connect you to an agent.", True, pending=None, misses=0)
    return out(spec["reply"].format(**{slot: value}, **data), pending=None, misses=0)

def answer(state: State, runtime: Runtime[Deps]):
    return out(runtime.context.bot.intents[state["intent"]]["reply"], pending=None, misses=0)

async def fallback(state: State, runtime: Runtime[Deps]):
    """Try the LLM for off-topic questions, otherwise re-prompt, then hand off."""
    deps, pending = runtime.context, state.get("pending")
    if not pending and deps.llm:
        reply = await deps.llm(deps.bot.cfg["persona"], state["text"])
        known = deps.bot.cfg["persona"] + " " + state["text"]
        invented = reply and any(n not in known for n in re.findall(r"\d+", reply))
        if reply and not invented:
            return out(reply, intent="llm_answer", misses=0)
    misses = state.get("misses", 0) + 1
    if misses > deps.bot.cfg["max_fallbacks"]:
        return out("Let me connect you to a human agent who can help.", True,
                   intent="auto_escalation", pending=None, misses=0)
    if pending:
        return out(deps.bot.intents[pending]["slot"]["prompt"], intent=pending, misses=misses)
    return out("Sorry, I did not get that. Could you rephrase?", intent="fallback", misses=misses)

def remember(state: State):
    return {} if state["route"] == "repeat" else {"last_reply": state["reply"]}

def build_graph():
    g = StateGraph(State, context_schema=Deps)
    handlers = {"control": control, "repeat": repeat, "ask_slot": ask_slot, "lookup": lookup,
                "answer": answer, "fallback": fallback}
    g.add_node("understand", understand)
    g.add_node("remember", remember)
    for name, node in handlers.items():
        g.add_node(name, node)
        g.add_edge(name, "remember")
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", lambda s: s["route"], list(handlers))
    g.add_edge("remember", END)
    return g.compile(checkpointer=InMemorySaver())      # memory per thread_id (one per call)

GRAPH = build_graph()

class Session:
    """One conversation. Its memory lives in the graph checkpointer under its own thread_id."""
    def __init__(self, bot: Bot, api, llm=None):
        self.deps = Deps(bot, api, llm)
        self.config = {"configurable": {"thread_id": uuid.uuid4().hex}}

    async def handle(self, text: str) -> Turn:
        s = await GRAPH.ainvoke({"text": text}, self.config, context=self.deps)
        return Turn(s["reply"], s["intent"], s["confidence"], s["escalate"], s["end"])

    def close(self):
        GRAPH.checkpointer.delete_thread(self.config["configurable"]["thread_id"])
