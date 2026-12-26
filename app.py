"""AI Video Assistant - Streamlit UI.  Run with:  streamlit run app.py"""
import html
import os
import uuid

from dotenv import load_dotenv

load_dotenv()  # must run before the core imports (Whisper reads .env on import)

import streamlit as st

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

UPLOAD_DIR = "downloades"

st.set_page_config(page_title="AI Video Assistant", page_icon="🌿", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=DM+Sans:wght@400;500;700&display=swap');

:root {
  --beige: #F5EFE0; --cream: #FFFBF1; --sand: #E6DCC3;
  --sage: #A3B18A; --green: #4F6F52; --forest: #2F4532; --ink: #2B2F25;
}
.stApp {
  background:
    radial-gradient(circle at 8% 0%, rgba(163,177,138,.35), transparent 34%),
    radial-gradient(circle at 96% 18%, rgba(214,196,154,.40), transparent 30%),
    var(--beige);
  color: var(--ink);
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button {
  font-family: 'DM Sans', sans-serif;
}
.stApp p, .stApp li, .stApp label { color: var(--ink); }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Fraunces', serif; color: var(--forest); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 2.5rem; padding-bottom: 4rem; }

.hero {
  background: linear-gradient(135deg, #2F4532 0%, #4F6F52 60%, #7D9471 100%);
  border-radius: 28px; padding: 44px 48px; margin-bottom: 24px;
  box-shadow: 0 18px 40px rgba(47,69,50,.22);
}
.hero h1 { color: #FFFBF1 !important; font-size: 2.7rem; margin: 0; padding: 0; }
.stApp .hero p { color: #E6DCC3; font-size: 1.05rem; margin: 10px 0 0; }

.title-card {
  background: var(--cream); border: 1px solid var(--sand); border-left: 8px solid var(--green);
  border-radius: 20px; padding: 22px 28px; margin: 22px 0 14px;
}
.title-card small { color: var(--green); letter-spacing: .14em; font-weight: 700; }
.title-card h2 { margin: 4px 0 0; padding: 0; }

.stat { background: var(--sand); border-radius: 18px; padding: 14px; text-align: center; }
.stat b { display: block; font-family: 'Fraunces', serif; font-size: 1.7rem; color: var(--forest); }
.stat span { color: var(--green); font-size: .85rem; }

div[class*="st-key-card"] {
  background: var(--cream); border: 1px solid var(--sand); border-radius: 22px;
  padding: 22px 26px; box-shadow: 0 8px 24px rgba(79,111,82,.10);
}

div[data-testid="stTextInput"] div[data-baseweb="input"],
div[data-testid="stTextInput"] input,
section[data-testid="stFileUploaderDropzone"],
div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] textarea {
  background-color: #F9F4E7 !important; color: var(--ink) !important;
}

.stButton button, .stDownloadButton button, section[data-testid="stFileUploaderDropzone"] button {
  background: var(--green); border: none; border-radius: 999px; padding: .6rem 1.4rem;
  transition: all .2s ease;
}
.stButton button p, .stDownloadButton button p,
section[data-testid="stFileUploaderDropzone"] button { color: #FFFBF1 !important; font-weight: 700; }
.stButton button:hover, .stDownloadButton button:hover {
  background: var(--forest); transform: translateY(-2px);
}

div[data-testid="stExpander"] details {
  background: var(--cream); border: 1px solid var(--sand); border-radius: 18px;
}
div[data-testid="stChatMessage"] { background: #F1EAD6; border-radius: 16px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.session_state.setdefault("result", None)
st.session_state.setdefault("messages", [])


def save_upload(uploaded) -> str:
    """Save an uploaded file to disk so process_input can read it."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    extension = os.path.splitext(uploaded.name)[1].lower()
    path = os.path.join(UPLOAD_DIR, f"upload_{uuid.uuid4().hex[:8]}{extension}")
    with open(path, "wb") as f:
        f.write(uploaded.getbuffer())
    return path


def run_pipeline(source: str, translate: bool) -> dict:
    """Same steps as main.py, with live progress on screen."""
    with st.status("Working on your video...", expanded=True) as status:
        bar = st.progress(0.0)

        def step(number, label, func, *args, **kwargs):
            status.update(label=label)
            st.write(label)
            output = func(*args, **kwargs)
            bar.progress(number / 8)
            return output

        chunks = step(1, "🎧 Fetching and preparing audio", process_input, source)
        transcript = step(2, "✍️ Transcribing (the slowest part)", transcribe_all,
                          chunks, translate=translate)
        if not transcript.strip():
            raise ValueError("No speech was found in this video.")

        result = {
            "transcript": transcript,
            "title": step(3, "🏷️ Writing a title", generate_title, transcript),
            "summary": step(4, "📋 Summarising", summarize, transcript),
            "action_items": step(5, "✅ Finding action items", extract_action_items, transcript),
            "key_decisions": step(6, "🔑 Finding key decisions", extract_key_decisions, transcript),
            "open_questions": step(7, "❓ Finding open questions", extract_questions, transcript),
            "rag_chain": step(8, "💬 Preparing the chat", build_rag_chain, transcript),
        }
        status.update(label="All done", state="complete", expanded=False)
    return result


def build_report(r: dict) -> str:
    sections = [
        ("Summary", r["summary"]),
        ("Action Items", r["action_items"]),
        ("Key Decisions", r["key_decisions"]),
        ("Open Questions", r["open_questions"]),
        ("Transcript", r["transcript"]),
    ]
    return f"# {r['title']}\n\n" + "\n\n".join(f"## {h}\n\n{b}" for h, b in sections)


def card(key: str, heading: str, body: str):
    with st.container(key=f"card_{key}"):
        st.subheader(heading)
        st.markdown(body)


# ── Header ────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="hero"><h1>🌿 AI Video Assistant</h1>'
    "<p>Turn any video or recording into a summary, action items and a chat you can question.</p></div>",
    unsafe_allow_html=True,
)

# ── Input ─────────────────────────────────────────────────────────────────
with st.container(key="card_input"):
    mode = st.radio("Source", ["YouTube link", "Upload a file"], horizontal=True,
                    label_visibility="collapsed")
    url, uploaded = "", None
    if mode == "YouTube link":
        url = st.text_input("YouTube URL", placeholder="https://youtu.be/...")
    else:
        uploaded = st.file_uploader("Audio or video file",
                                    type=["mp3", "mp4", "wav", "m4a", "mov", "mkv", "webm"])
    left, right = st.columns([3, 1], vertical_alignment="center")
    translate = left.toggle("Translate to English")
    start = right.button("✨ Analyse", use_container_width=True)

if start:
    if mode == "YouTube link" and not url.strip().startswith(("http://", "https://")):
        st.warning("Paste a full link that starts with https://")
    elif mode == "Upload a file" and uploaded is None:
        st.warning("Choose a file first.")
    else:
        st.session_state.result = None
        st.session_state.messages = []
        try:
            source = url.strip() if mode == "YouTube link" else save_upload(uploaded)
            st.session_state.result = run_pipeline(source, translate)
        except Exception as error:
            st.error(f"Something went wrong: {error}")

# ── Results ───────────────────────────────────────────────────────────────
r = st.session_state.result

if r is None:
    for column, (icon, name, text) in zip(st.columns(3), [
        ("📋", "Summary", "The main points in a quick read."),
        ("✅", "Actions and decisions", "What was agreed and who does what."),
        ("💬", "Ask anything", "Chat with the transcript."),
    ]):
        column.markdown(f'<div class="stat"><b>{icon}</b><b>{name}</b><span>{text}</span></div>',
                        unsafe_allow_html=True)
    st.stop()

st.markdown(
    f'<div class="title-card"><small>TITLE</small><h2>{html.escape(r["title"])}</h2></div>',
    unsafe_allow_html=True,
)

words = len(r["transcript"].split())
stats = [
    (f"{words:,}", "words spoken"),
    (f"{max(1, round(words / 200))} min", "to read the transcript"),
    (f"{len(r['transcript']):,}", "characters"),
]
for column, (value, label) in zip(st.columns(3), stats):
    column.markdown(f'<div class="stat"><b>{value}</b><span>{label}</span></div>',
                    unsafe_allow_html=True)

st.write("")
card("summary", "📋 Summary", r["summary"])

col1, col2, col3 = st.columns(3)
with col1:
    card("actions", "✅ Action items", r["action_items"])
with col2:
    card("decisions", "🔑 Key decisions", r["key_decisions"])
with col3:
    card("questions", "❓ Open questions", r["open_questions"])

# ── Chat ──────────────────────────────────────────────────────────────────
with st.container(key="card_chat"):
    st.subheader("💬 Chat with your video")
    history = st.container(height=360)
    question = st.chat_input("Ask something about the video...")

    with history:
        if not st.session_state.messages and not question:
            st.caption("Try asking: What is this video about?")
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if question:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Thinking..."):
                        answer = ask_question(r["rag_chain"], question)
                    st.markdown(answer)
                    st.session_state.messages += [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                except Exception as error:
                    st.error(f"Could not answer: {error}")

# ── Transcript and export ─────────────────────────────────────────────────
with st.expander("📜 Full transcript"):
    st.text_area("Transcript", r["transcript"], height=300, label_visibility="collapsed")

st.download_button("⬇️ Download report", build_report(r), file_name="video_report.md",
                   mime="text/markdown")