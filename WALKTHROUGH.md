# How it works, in plain words

## 1. The idea
Every caller sentence goes through a small flowchart. That flowchart is the LangGraph graph.

## 2. State
`State` is the notebook for one call. `pending` means "I asked for a number and am waiting".
`misses` counts how often the bot failed to understand. `last_reply` is used for "say that again".
The checkpointer keeps a separate notebook for each `thread_id`, so two callers never mix.

## 3. Nodes (each is one Python function)
| Node | When it runs |
|---|---|
| `understand` | Every turn. Picks the intent and writes `route` |
| `control` | Human agent, goodbye, cancel |
| `repeat` | "Say that again" |
| `ask_slot` | A number is needed, so ask for it |
| `lookup` | Number received, call the API, fill a template |
| `answer` | Fixed answer from the config |
| `fallback` | Not understood: LLM, re-prompt, or hand off after too many misses |
| `remember` | Saves the reply |

## 4. The key lines
    g.add_conditional_edges("understand", lambda s: s["route"], list(handlers))
After `understand`, go to whichever node `route` names.

    g.compile(checkpointer=InMemorySaver())
Keep state between turns.

    await GRAPH.ainvoke({"text": text}, config, context=deps)
Run one turn. `config` says which call it is; `context` carries things that are not state (bot, API, LLM).

## 5. One example
1. "track my claim" → understand → ask_slot. `pending = claim_status`
2. "one two three four" → understand sees `pending` and four digits → lookup → template reply

## 6. Speech
`speech.py` turns audio into text while you talk and decides you have finished after a short silence.
The reply is spoken sentence by sentence. If you say two or more words while the bot talks, it stops.

## 7. Likely interview questions
- **Why LangGraph, not if/else?** Each step is a separate testable node, routing is visible, and state is managed per call.
- **Why not let the LLM decide everything?** Amounts and dates must be exact, so they come from templates.
- **How would you scale it?** Replace `InMemorySaver` with a database checkpointer and run several servers.
- **What would you improve first?** Interrupt time (about 1.1 s) and recognition on real human voices.
