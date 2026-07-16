"""
Interface graphique de l'agent RAG : conversation façon chat, réponses avec
sources citées, boutons de feedback, et design modernisé.
"""
import json
import re
import glob
from pathlib import Path
from datetime import datetime, timezone

import streamlit as st
from src.rag_chain import ask as rag_ask

FEEDBACK_LOG = Path(__file__).parent / "feedback_log.json"
CLEAN_DATA_DIR = Path(__file__).parent / "data" / "clean"
PAGE_TAG_RE = re.compile(r"\s*\[page\s*:[^\]]+\]")

def render_sources(sources, key_prefix):
    with st.expander(f"📚 {len(sources)} source(s) utilisée(s)"):
        for j, s in enumerate(sources):
            section_clean = PAGE_TAG_RE.sub("", s.get("section", "")).strip()
            title = f"{s['source_file']}" + (f" — {section_clean}" if section_clean else "")
            link_html = (
                f'<a href="{s["url"]}" target="_blank">🔗 Voir la page officielle</a>'
                if s.get("url") else
                '<span style="color:#888;">📄 Document officiel scanné</span>'
            )
            st.markdown(f"""
<div class="source-card">
<div class="src-title">{title}</div>
{s['extrait']}
<div style="margin-top:0.4rem; font-size:0.8rem;">{link_html}</div>
</div>
""", unsafe_allow_html=True)

# --------------------- CONFIGURATION PAGE ---------------------
st.set_page_config(
    page_title="Assistant réglementaire IFOAD/UJKZ",
    page_icon="🎓",
    layout="centered",
)

# --------------------- STYLE CSS MODERN ---------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:opsz@14..32&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(145deg, #f6f9fc 0%, #eef2f7 100%);
    min-height: 100vh;
}

.ifoad-header {
    background: linear-gradient(135deg, #0b6e4f 0%, #1a8a6a 100%);
    border-radius: 24px;
    padding: 2.5rem 2.5rem 2rem 2.5rem;
    margin-bottom: 2rem;
    box-shadow: 0 12px 40px rgba(11, 110, 79, 0.25);
    color: white;
    text-align: center;
    position: relative;
    overflow: hidden;
}

.ifoad-header::after {
    content: "🎓";
    font-size: 6rem;
    position: absolute;
    right: 1.5rem;
    top: -1rem;
    opacity: 0.15;
    transform: rotate(8deg);
}

.ifoad-header h1 {
    font-weight: 700;
    font-size: 2.2rem;
    margin-bottom: 0.3rem;
    letter-spacing: -0.02em;
    color: white;
}

.ifoad-header p {
    color: rgba(255,255,255,0.9);
    font-size: 1rem;
    max-width: 600px;
    margin: 0 auto;
}

.ifoad-underline {
    width: 60px;
    height: 4px;
    background: #ffd966;
    border-radius: 4px;
    margin: 0.6rem auto 1rem auto;
}

.source-card {
    background: white;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    border-left: 5px solid #1a8a6a;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.source-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0,0,0,0.08);
}
.source-card .src-title {
    font-weight: 600;
    color: #0b6e4f;
    margin-bottom: 0.3rem;
    font-size: 0.95rem;
}

.status-pill {
    display: inline-block;
    background: #e2f0e8;
    color: #0b6e4f;
    border-radius: 999px;
    padding: 0.2rem 1rem;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.3px;
}

div[data-testid="stChatMessage"] {
    background: white;
    border-radius: 16px;
    padding: 0.8rem 1.2rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    margin-bottom: 0.8rem;
}

.stButton button {
    border-radius: 30px;
    font-weight: 500;
    background: white;
    border: 1px solid #dce5ec;
    transition: all 0.15s;
}
.stButton button:hover {
    background: #f0f5fa;
    border-color: #0b6e4f;
    color: #0b6e4f;
}

.css-1d391kg {
    background: white;
    border-right: 1px solid #e6edf4;
    padding-top: 2rem;
}

.stTextInput > div > div > input {
    border-radius: 30px;
    border: 1px solid #d0dbe6;
    padding: 0.6rem 1.2rem;
    font-size: 0.95rem;
}
.stTextInput > div > div > input:focus {
    border-color: #0b6e4f;
    box-shadow: 0 0 0 3px rgba(11, 110, 79, 0.15);
}

.streamlit-expanderHeader {
    font-weight: 600;
    color: #1e3a5f;
    background: transparent;
    border-bottom: 1px dashed #d0dbe6;
    padding-bottom: 0.3rem;
}
</style>
""", unsafe_allow_html=True)

# --------------------- EN-TÊTE ---------------------
st.markdown("""
<div class="ifoad-header">
    <h1>🎓 Assistant IFOAD</h1>
    <div class="ifoad-underline"></div>
    <p>Posez vos questions sur les formations, les tests, les frais…<br>
    L'assistant vous répond avec des sources vérifiées.</p>
</div>
""", unsafe_allow_html=True)

# --------------------- SIDEBAR ---------------------
with st.sidebar:
    st.markdown("### 📚 Corpus indexé")
    doc_files = sorted(glob.glob(str(CLEAN_DATA_DIR / "*.md")))
    if doc_files:
        st.markdown(f'<span class="status-pill">✅ {len(doc_files)} document(s)</span>', unsafe_allow_html=True)
        for f in doc_files:
            st.caption(f"📄 {Path(f).name}")
    else:
        st.warning("Aucun document trouvé. Lance `python src/ingest.py`.")

    st.divider()
    st.markdown("### 💡 Exemples de questions")
    examples = [
        "Quelle est la moyenne minimale pour passer en année supérieure ?",
        "Quels sont les frais de la Licence LIA 2026-2027 ?",
        "Quelles sont les matières du test d'entrée LIA ?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=f"ex_{ex[:20]}"):
            st.session_state.pending_question = ex

    st.divider()
    if FEEDBACK_LOG.exists():
        fb = json.loads(FEEDBACK_LOG.read_text(encoding="utf-8"))
        n_ok = sum(1 for f in fb if f.get("is_correct"))
        st.markdown("### 📊 Feedback reçu")
        st.caption(f"{n_ok} 👍 / {len(fb) - n_ok} 👎 sur {len(fb)} réponse(s)")

# --------------------- SESSION STATE ---------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# --------------------- HISTORIQUE ---------------------
for i, turn in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant", avatar="🎓"):
        st.write(turn["answer"])
        if turn["sources"]:
            render_sources(turn["sources"], key_prefix=f"hist_{i}")

        col1, col2, col3 = st.columns([1, 1, 4])
        with col1:
            if st.button("👍", key=f"up_{i}"):
                entry = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "question": turn["question"],
                    "answer": turn["answer"],
                    "is_correct": True,
                }
                existing = json.loads(FEEDBACK_LOG.read_text(encoding="utf-8")) if FEEDBACK_LOG.exists() else []
                existing.append(entry)
                FEEDBACK_LOG.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
                st.toast("Merci pour ton retour !")
        with col2:
            if st.button("👎", key=f"down_{i}"):
                entry = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "question": turn["question"],
                    "answer": turn["answer"],
                    "is_correct": False,
                }
                existing = json.loads(FEEDBACK_LOG.read_text(encoding="utf-8")) if FEEDBACK_LOG.exists() else []
                existing.append(entry)
                FEEDBACK_LOG.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
                st.toast("Merci, c'est noté.")

# --------------------- SAISIE ---------------------
question = st.chat_input("Pose ta question ici...")

if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Recherche dans les règlements..."):
            result = rag_ask(question)
        st.write(result["answer"])
        if result["sources"]:
            render_sources(result["sources"], key_prefix="new")

    st.session_state.history.append(result)
    st.rerun()