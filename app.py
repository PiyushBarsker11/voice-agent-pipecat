"""Run with:  streamlit run app.py"""
import hashlib, os, time
import streamlit as st
from dotenv import load_dotenv
from bot import Chatbot, make_llm
from speech import speech_to_text, text_to_speech

load_dotenv()
st.set_page_config(page_title="SecureLife voice assistant", page_icon="🎙️")
st.title("🎙️ SecureLife voice assistant")
st.caption("Demo company and demo data. Try: claim status (1234 or 2468), premium (policy 5678), how to file a claim.")

def reset():
    st.session_state.update(bot=Chatbot(make_llm()), messages=[], heard=None, audio=None, timing="")

if "bot" not in st.session_state:
    reset()
st.sidebar.button("New conversation", on_click=reset)
has_key = bool(os.getenv("GROQ_API_KEY"))
if not has_key:
    st.warning("No GROQ_API_KEY found. Voice input is off. Typing still works for claims and premiums.")

def respond(text, stt_seconds=None, clear=True):
    start = time.perf_counter()
    reply = st.session_state.bot.reply(text) if clear else "Sorry, I did not catch that. Could you say it again?"
    think = time.perf_counter() - start
    start = time.perf_counter()
    st.session_state.audio = text_to_speech(reply)
    speak = time.perf_counter() - start
    st.session_state.messages += [("user", text or "(unclear audio)"), ("assistant", reply)]
    parts = [f"speech to text {stt_seconds:.2f}s"] if stt_seconds is not None else []
    st.session_state.timing = " · ".join(parts + [f"reply {think:.2f}s", f"text to speech {speak:.2f}s"])

recording = st.audio_input("Press the mic, speak, then press stop", disabled=not has_key)
typed = st.chat_input("Or type here")

if typed:
    respond(typed)
elif recording:
    data = recording.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if digest != st.session_state.heard:              # Streamlit reruns the script; handle audio once
        st.session_state.heard = digest
        try:
            start = time.perf_counter()
            text, clear = speech_to_text(data)
            respond(text, time.perf_counter() - start, clear)
        except Exception as error:
            st.error(f"Speech recognition failed: {error}")

for role, content in st.session_state.messages:
    st.chat_message(role).write(content)
if st.session_state.audio:
    st.audio(st.session_state.audio, format="audio/wav", autoplay=True)
    st.caption(st.session_state.timing)
