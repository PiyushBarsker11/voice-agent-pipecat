"""Optional LLM for out-of-scope questions, built with LangChain. Off unless GROQ_API_KEY is set."""
import logging, os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "{persona}\nYour words are spoken aloud: no lists, markdown or emojis."),
    ("human", "{question}")])

def make_llm(model=None):
    if model is None:
        if not os.getenv("GROQ_API_KEY"):
            return None
        from langchain_groq import ChatGroq
        model = ChatGroq(model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
                         temperature=0.2, max_tokens=80, timeout=4, max_retries=2)
    chain = PROMPT | model | StrOutputParser()

    async def ask(persona: str, question: str):
        try:
            return (await chain.ainvoke({"persona": persona, "question": question})).strip() or None
        except Exception:                    # any provider error falls back to the scripted reply
            logging.getLogger(__name__).warning("LLM call failed", exc_info=True)
            return None
    return ask
