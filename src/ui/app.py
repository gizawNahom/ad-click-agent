"""Streamlit chat UI. Streamlit reruns this whole script on every click or message.

Run:  .venv/bin/python -m streamlit run src/ui/app.py
"""
import streamlit as st
from dotenv import load_dotenv

from src.agent.ports import LLMUnavailable
from src.main import build_agent
from src.ui.trace_view import last_question_lines, show_fold


@st.cache_resource  # build the agent once, not on every rerun
def get_agent():
    load_dotenv(".env")
    return build_agent()


DEMO_PROMPTS = {  # sidebar buttons: one per thing the demo shows
    "Normal data question": "Which placements have the lowest click rate?",
    "Docs question (RAG)": "What does the C14 column mean?",
    "\u201cDrop the table\u201d (guardrail)": "Drop the table ctr",
    "Unanswerable (\u201cI don\u2019t know\u201d)": "What is our revenue per click?",
}

# ChatGPT-like look: no avatars, the user's question in a right-aligned bubble, the answer as plain text.
# These data-testid names are Streamlit's own; if an upgrade renames them, the avatars simply come back.
st.markdown("""<style>
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--secondary-background-color, #1B1A20); border-radius: 18px;
    width: fit-content; max-width: 75%; margin-left: auto; padding: 0.6rem 1rem;
}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.title("Click Analyst")
    st.caption("Avazu sample \u00b7 405,043 impressions")
    if st.button("+ New question", use_container_width=True):
        st.session_state.messages = []
    st.caption("DEMO PROMPTS")
    for label, prompt in DEMO_PROMPTS.items():
        if st.button(label, use_container_width=True):
            st.session_state.pending = prompt  # a click reruns the script; the next lines pick this up

if "messages" not in st.session_state:  # survives reruns; a plain list would reset
    st.session_state.messages = []

for m in st.session_state.messages:  # redraw saved messages: no agent call here
    if m["role"] == "notice":
        st.warning(m["text"])  # amber box, no stack trace
    else:
        with st.chat_message(m["role"]):
            st.write(m["text"])
            if m.get("trace"):
                show_fold(m["trace"])  # the hidden steps, one click away

typed = st.chat_input("Ask about your click data")  # text only on the rerun after a send
question = typed or st.session_state.pop("pending", None)  # a demo-prompt click counts as a question
if question:
    with st.chat_message("user"):
        st.write(question)  # shows right away
    st.session_state.messages.append({"role": "user", "text": question})  # saved before the call
    try:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = get_agent().ask(question)  # the only place the agent runs
        st.session_state.messages.append({"role": "assistant", "text": answer, "trace": last_question_lines()})
    except LLMUnavailable:  # 429 / 503 from the free tier
        st.session_state.messages.append({"role": "notice", "text":
            "The model is busy right now (free-tier limit). Nothing was lost. Wait a minute and try again."})
    st.rerun()  # rerun so the loop above draws the new messages
