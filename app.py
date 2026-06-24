"""
app.py  –  RAG Document Assistant
Modern SaaS-style Streamlit UI  (dark theme, ChatGPT-style chat, rich dashboard)
Run:  streamlit run app.py
"""

import logging, os, sys, json
from pathlib import Path
from datetime import datetime

import streamlit as st

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pdf_loader import PDFLoader
from src.text_splitter import TextSplitter
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline
from src.summarizer import Summarizer
from src.chat_history import ChatHistory

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS  ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Base ── */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    background: #0a0b0f;
    color: #e2e8f0;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem 2rem 2rem; max-width: 100%; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0d0e14 !important;
    border-right: 1px solid #1e2230;
    width: 300px !important;
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
section[data-testid="stSidebar"] .stButton > button {
    background: #1e2230 !important;
    border: 1px solid #2d3452 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
    font-size: 0.82rem !important;
    padding: 0.4rem 0.8rem !important;
    transition: all 0.2s ease !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #252840 !important;
    border-color: #6366f1 !important;
    color: #a5b4fc !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0d0e14;
    border-bottom: 1px solid #1e2230;
    gap: 4px;
    padding: 0 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px 8px 0 0;
    color: #94a3b8;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 10px 20px;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: #1e2230 !important;
    color: #a5b4fc !important;
    border-bottom: 2px solid #6366f1 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
/* ── Metric cards ── */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #13141f 0%, #1a1d2e 100%);
    border: 1px solid #252840;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
    transition: transform 0.2s, box-shadow 0.2s;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(99,102,241,0.15);
    border-color: #6366f1;
}
div[data-testid="metric-container"] label {
    color: #94a3b8 !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
div[data-testid="metric-container"] [data-testid="metric-value"] {
    color: #e2e8f0 !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stTextArea textarea {
    background: #13141f !important;
    border: 1px solid #252840 !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    padding: 12px 16px !important;
    font-size: 0.9rem !important;
    transition: border-color 0.2s;
}
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
}

/* ── Main send button ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.35) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.5) !important;
}

/* ── Selectbox ── */
.stSelectbox > div > div {
    background: #13141f !important;
    border: 1px solid #252840 !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}

/* ── Progress bar ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
    border-radius: 99px;
}
.stProgress > div > div {
    background: #1e2230 !important;
    border-radius: 99px;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #13141f;
    border: 2px dashed #252840;
    border-radius: 12px;
    padding: 16px;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover { border-color: #6366f1; }

/* ── Expander ── */
.streamlit-expanderHeader {
    background: #13141f !important;
    border: 1px solid #252840 !important;
    border-radius: 10px !important;
    color: #cbd5e1 !important;
    font-weight: 500 !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
/* ── Chat bubbles ── */
.chat-row { display:flex; margin: 12px 0; align-items: flex-end; gap: 10px; }
.chat-row.user { flex-direction: row-reverse; }

.avatar {
    width: 36px; height: 36px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; flex-shrink: 0;
}
.avatar.ai  { background: linear-gradient(135deg,#6366f1,#8b5cf6); }
.avatar.usr { background: linear-gradient(135deg,#0ea5e9,#06b6d4); }

.bubble {
    max-width: 72%; padding: 14px 18px; border-radius: 18px;
    font-size: 0.9rem; line-height: 1.65; position: relative;
}
.bubble.ai {
    background: #13141f;
    border: 1px solid #252840;
    border-bottom-left-radius: 4px;
    color: #e2e8f0;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3);
}
.bubble.user {
    background: linear-gradient(135deg,#1e3a5f,#1a3550);
    border: 1px solid #1e4976;
    border-bottom-right-radius: 4px;
    color: #e8f4fd;
    box-shadow: 0 2px 12px rgba(14,165,233,0.1);
}
.msg-time {
    font-size: 0.68rem; color: #475569;
    margin-top: 4px; text-align: right;
}
.sources-row { display:flex; flex-wrap:wrap; gap:6px; margin-top: 10px; }
.src-chip {
    background: #1a1d2e; border: 1px solid #2d3452;
    color: #818cf8; border-radius: 20px;
    padding: 3px 10px; font-size: 0.72rem; cursor: default;
    transition: background 0.2s;
}
.src-chip:hover { background: #252840; }

/* ── Card ── */
.info-card {
    background: linear-gradient(135deg,#13141f,#1a1d2e);
    border: 1px solid #252840; border-radius: 14px;
    padding: 20px 22px; margin-bottom: 14px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35);
    transition: box-shadow 0.2s, border-color 0.2s;
}
.info-card:hover { border-color: #6366f1; box-shadow: 0 6px 28px rgba(99,102,241,0.12); }
.card-title { font-size:0.72rem; font-weight:600; text-transform:uppercase;
    letter-spacing:0.08em; color:#64748b; margin-bottom:6px; }
.card-value { font-size:1.55rem; font-weight:700; color:#e2e8f0; }
.card-sub   { font-size:0.78rem; color:#64748b; margin-top:3px; }

/* ── Section header ── */
.section-header {
    font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.1em; color: #475569; margin: 18px 0 10px 2px;
}
/* ── Status dot ── */
.status-dot { width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:6px; }
.dot-green  { background:#22c55e; box-shadow:0 0 6px #22c55e; }
.dot-yellow { background:#eab308; box-shadow:0 0 6px #eab308; }
.dot-red    { background:#ef4444; box-shadow:0 0 6px #ef4444; }

/* ── Scrollable chat container ── */
.chat-container {
    height: 480px; overflow-y: auto; padding: 10px 4px;
    scrollbar-width: thin; scrollbar-color: #252840 transparent;
}
.chat-container::-webkit-scrollbar { width: 4px; }
.chat-container::-webkit-scrollbar-thumb { background:#252840; border-radius:99px; }

/* ── Input row ── */
.input-bar {
    background: #13141f; border: 1px solid #252840;
    border-radius: 14px; padding: 6px 8px 6px 16px;
    display:flex; align-items:center; gap:8px;
    box-shadow: 0 -4px 24px rgba(0,0,0,0.3);
    transition: border-color 0.2s;
}
.input-bar:focus-within { border-color: #6366f1; }

/* ── Welcome empty state ── */
.empty-state {
    text-align:center; padding: 60px 20px; color:#475569;
}
.empty-state .icon { font-size:3.5rem; margin-bottom:14px; }
.empty-state h3 { color:#94a3b8; font-weight:600; margin-bottom:8px; }
.empty-state p  { font-size:0.88rem; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────────────────────
def _init():
    defaults = {
        "chat_history": ChatHistory(),
        "vector_store": VectorStore(),
        "documents": [],
        "uploaded_files_meta": [],
        "pipeline": None,
        "summarizer": None,
        "groq_api_key": os.getenv("GROQ_API_KEY", ""),
        "hf_token": "",
        "last_summary": None,
        "search_results": [],
        "last_chunks": [],       # retrieved chunks from last query (for debug)
        "last_query": "",
        "last_retrieval_mode": "unknown",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()

# ── Helpers ──────────────────────────────────────────────────────────────────
def _pipeline() -> RAGPipeline:
    if st.session_state.pipeline is None:
        st.session_state.pipeline = RAGPipeline(
            vector_store=st.session_state.vector_store,
            groq_api_key=st.session_state.groq_api_key,
        )
    else:
        # Update the key in case user just entered it
        st.session_state.pipeline.set_groq_key(st.session_state.groq_api_key)
    # Always sync the full document list so small-doc detection works
    st.session_state.pipeline.set_all_documents(st.session_state.documents)
    return st.session_state.pipeline

def _summarizer() -> Summarizer:
    token = st.session_state.hf_token or os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
    if st.session_state.summarizer is None:
        st.session_state.summarizer = Summarizer(api_token=token)
    return st.session_state.summarizer

def _token_ok() -> bool:
    return True   # local model — no token needed

def _docs_ready() -> bool:
    return st.session_state.vector_store.is_ready()

def _process_uploads(uploaded_files):
    loader = PDFLoader()
    splitter = TextSplitter()
    vs = st.session_state.vector_store
    new_docs, new_meta = [], []
    total = len(uploaded_files)
    pb = st.progress(0, text="Starting…")
    for i, uf in enumerate(uploaded_files):
        if any(m["name"] == uf.name for m in st.session_state.uploaded_files_meta):
            pb.progress((i+1)/total, text=f"⏭ Skipping {uf.name}")
            continue
        pb.progress((i+1)/total, text=f"📄 Loading {uf.name}…")
        try:
            path = loader.save_uploaded_file(uf)
            pages = loader.load_pdf(path)
            chunks = splitter.split_pages(pages)
            new_docs.extend(chunks)
            new_meta.append({"name": uf.name,
                             "pages": loader.get_page_count(path),
                             "chunks": len(chunks), "path": path})
        except Exception as e:
            st.error(f"Failed: {uf.name} — {e}")
    pb.progress(1.0, text="🧠 Indexing into FAISS…")
    if new_docs:
        vs.add_documents(new_docs)
        st.session_state.documents.extend(new_docs)
        st.session_state.uploaded_files_meta.extend(new_meta)
        st.session_state.pipeline = None
    pb.empty()
    return len(new_meta)

# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        # Logo / brand
        st.markdown("""
        <div style="padding:16px 4px 8px 4px">
          <div style="display:flex;align-items:center;gap:10px">
            <div style="background:linear-gradient(135deg,#6366f1,#8b5cf6);
                        border-radius:10px;width:38px;height:38px;
                        display:flex;align-items:center;justify-content:center;
                        font-size:20px;">🧠</div>
            <div>
              <div style="font-weight:700;font-size:0.95rem;color:#e2e8f0">RAG Assistant</div>
              <div style="font-size:0.68rem;color:#475569">Document Intelligence</div>
            </div>
          </div>
        </div>
        <hr style="border:none;border-top:1px solid #1e2230;margin:12px 0"/>
        """, unsafe_allow_html=True)

        # AI Engine / Groq key
        st.markdown('<div class="section-header">🤖 AI Engine</div>', unsafe_allow_html=True)

        groq_key = st.text_input(
            "Groq API Key",
            value=st.session_state.groq_api_key,
            type="password",
            placeholder="gsk_…  (free at console.groq.com)",
            label_visibility="collapsed",
            key="groq_key_input",
        )
        if groq_key != st.session_state.groq_api_key:
            st.session_state.groq_api_key = groq_key
            st.session_state.pipeline = None   # force rebuild with new key

        if st.session_state.groq_api_key:
            st.markdown("""
            <div style="background:#0f2318;border:1px solid #166534;border-radius:9px;
                        padding:9px 12px;margin-top:6px">
              <div style="font-size:0.78rem;font-weight:600;color:#4ade80">✓ Groq LLM active</div>
              <div style="font-size:0.7rem;color:#475569;margin-top:2px">llama-3.1-8b-instant · fast & free</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#1a1206;border:1px solid #854d0e;border-radius:9px;
                        padding:9px 12px;margin-top:6px">
              <div style="font-size:0.78rem;font-weight:600;color:#fbbf24">⚡ Extractive mode</div>
              <div style="font-size:0.7rem;color:#475569;margin-top:2px">
                Add a Groq key for full LLM answers.<br/>
                Free key → <b style="color:#a5b4fc">console.groq.com</b>
              </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<hr style="border:none;border-top:1px solid #1e2230;margin:14px 0"/>', unsafe_allow_html=True)

        # Upload
        st.markdown('<div class="section-header">📂 Upload Documents</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("PDFs", type=["pdf"],
                                    accept_multiple_files=True,
                                    label_visibility="collapsed")
        if st.button("⚙️ Process Documents", use_container_width=True):
            if not uploaded:
                st.warning("Select at least one PDF first.")
            else:
                n = _process_uploads(uploaded)
                if n:
                    st.success(f"✅ {n} new document(s) indexed!")
                else:
                    st.info("All files already indexed.")

        st.markdown('<hr style="border:none;border-top:1px solid #1e2230;margin:14px 0"/>', unsafe_allow_html=True)

        # Indexed docs
        meta = st.session_state.uploaded_files_meta
        if meta:
            st.markdown('<div class="section-header">📄 Indexed Documents</div>', unsafe_allow_html=True)
            for m in meta:
                st.markdown(f"""
                <div style="background:#13141f;border:1px solid #1e2230;border-radius:9px;
                            padding:10px 12px;margin-bottom:8px">
                  <div style="font-size:0.82rem;font-weight:600;color:#cbd5e1;
                              white-space:nowrap;overflow:hidden;text-overflow:ellipsis">
                    📎 {m['name']}</div>
                  <div style="font-size:0.72rem;color:#475569;margin-top:3px">
                    {m['pages']} pages &nbsp;·&nbsp; {m['chunks']} chunks</div>
                </div>""", unsafe_allow_html=True)
            st.markdown('<hr style="border:none;border-top:1px solid #1e2230;margin:14px 0"/>', unsafe_allow_html=True)

        # Actions
        st.markdown('<div class="section-header">⚙️ Actions</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🗑 Clear Chat", use_container_width=True):
                st.session_state.chat_history.clear()
                st.rerun()
        with c2:
            if st.button("♻ Reset All", use_container_width=True):
                st.session_state.chat_history.clear()
                st.session_state.vector_store.clear()
                st.session_state.documents = []
                st.session_state.uploaded_files_meta = []
                st.session_state.pipeline = None
                st.session_state.summarizer = None
                st.rerun()

        if len(st.session_state.chat_history) > 0:
            st.download_button("⬇ Export Chat",
                data=st.session_state.chat_history.export_to_text(),
                file_name="chat_export.txt", mime="text/plain",
                use_container_width=True)

        # System status
        st.markdown('<hr style="border:none;border-top:1px solid #1e2230;margin:14px 0"/>', unsafe_allow_html=True)
        st.markdown('<div class="section-header">🖥 System Status</div>', unsafe_allow_html=True)
        idx_status = ("dot-green","Ready") if _docs_ready() else ("dot-red","No index")
        st.markdown(f'<span class="status-dot {idx_status[0]}"></span><small>Vector index: {idx_status[1]}</small>', unsafe_allow_html=True)
        if st.session_state.groq_api_key:
            st.markdown('<br><span class="status-dot dot-green"></span><small>LLM: Groq llama-3.1-8b ⚡</small>', unsafe_allow_html=True)
        else:
            st.markdown('<br><span class="status-dot dot-yellow"></span><small>LLM: Extractive (no key)</small>', unsafe_allow_html=True)
        doc_count = len(meta)
        st.markdown(f'<br><span class="status-dot dot-green"></span><small>Documents: {doc_count} loaded</small>', unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
def render_header():
    meta  = st.session_state.uploaded_files_meta
    docs  = st.session_state.documents
    hist  = st.session_state.chat_history
    total_pages  = sum(m["pages"]  for m in meta)
    total_chunks = len(docs)

    st.markdown("""
    <div style="background:linear-gradient(135deg,#0d0e14 0%,#13141f 100%);
                border:1px solid #1e2230;border-radius:16px;
                padding:24px 28px;margin-bottom:24px">
      <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px">
        <div>
          <h1 style="margin:0;font-size:1.6rem;font-weight:700;color:#e2e8f0;letter-spacing:-0.02em">
            🧠 RAG Document Assistant</h1>
          <p style="margin:4px 0 0 0;color:#64748b;font-size:0.85rem">
            Intelligent document Q&amp;A powered by LangChain · FAISS · Groq LLaMA</p>
        </div>
        <div style="display:flex;gap:10px;flex-wrap:wrap">
          <div style="background:#1a1d2e;border:1px solid #252840;border-radius:10px;
                      padding:8px 16px;text-align:center">
            <div style="font-size:1.3rem;font-weight:700;color:#a5b4fc">{docs}</div>
            <div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em">Docs</div>
          </div>
          <div style="background:#1a1d2e;border:1px solid #252840;border-radius:10px;
                      padding:8px 16px;text-align:center">
            <div style="font-size:1.3rem;font-weight:700;color:#34d399">{pages}</div>
            <div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em">Pages</div>
          </div>
          <div style="background:#1a1d2e;border:1px solid #252840;border-radius:10px;
                      padding:8px 16px;text-align:center">
            <div style="font-size:1.3rem;font-weight:700;color:#f59e0b">{chunks}</div>
            <div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em">Chunks</div>
          </div>
          <div style="background:#1a1d2e;border:1px solid #252840;border-radius:10px;
                      padding:8px 16px;text-align:center">
            <div style="font-size:1.3rem;font-weight:700;color:#f472b6">{qs}</div>
            <div style="font-size:0.68rem;color:#64748b;text-transform:uppercase;letter-spacing:.06em">Queries</div>
          </div>
        </div>
      </div>
    </div>
    """.format(docs=len(meta), pages=total_pages,
               chunks=total_chunks, qs=hist.get_question_count()),
    unsafe_allow_html=True)

# ── Chat Tab ──────────────────────────────────────────────────────────────────
def render_chat():
    chat = st.session_state.chat_history
    messages = chat.messages

    # ── conversation area
    chat_html = '<div class="chat-container" id="chat-end">'
    if not messages:
        chat_html += """
        <div class="empty-state">
          <div class="icon">💬</div>
          <h3>Start a conversation</h3>
          <p>Upload PDFs in the sidebar, then ask anything about your documents.</p>
        </div>"""
    else:
        for msg in messages:
            is_user = msg["role"] == "user"
            role_cls = "user" if is_user else "ai"
            avatar_cls = "usr" if is_user else "ai"
            avatar_icon = "👤" if is_user else "🧠"
            content = msg["content"].replace("\n", "<br>")
            time_str = msg.get("timestamp", "")[:16].replace("T", " ")

            sources_html = ""
            if not is_user and msg.get("sources"):
                chips = " ".join(
                    f'<span class="src-chip">📄 {s["source"]} · p.{s["page"]}</span>'
                    for s in msg["sources"]
                )
                sources_html = f'<div class="sources-row">{chips}</div>'

            chat_html += f"""
            <div class="chat-row {role_cls}">
              <div class="avatar {avatar_cls}">{avatar_icon}</div>
              <div>
                <div class="bubble {role_cls}">{content}{sources_html}</div>
                <div class="msg-time">{time_str}</div>
              </div>
            </div>"""

    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)

    # auto-scroll JS
    st.markdown("""
    <script>
    const el = document.getElementById('chat-end');
    if(el){ el.scrollTop = el.scrollHeight; }
    </script>""", unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── input row
    col_input, col_btn = st.columns([6, 1])
    with col_input:
        question = st.text_input("Ask a question", placeholder="What is this document about?",
                                  label_visibility="collapsed", key="q_input")
    with col_btn:
        send = st.button("Send ➤", use_container_width=True)

    if send and question.strip():
        if not _docs_ready():
            st.warning("⚠️ Upload and process documents first.")
        else:
            chat.add_user_message(question)
            with st.spinner("🧠 Searching documents…"):
                try:
                    result = _pipeline().answer(question)
                    st.session_state.last_chunks        = result.get("chunks", [])
                    st.session_state.last_query         = question
                    st.session_state.last_retrieval_mode = result.get("retrieval_mode", "unknown")
                    mode = result.get("mode", "extractive")
                    mode_badge = " `[Groq LLaMA]`" if mode == "groq" else " `[Extractive]`"
                    chat.add_assistant_message(result["answer"] + mode_badge,
                                               sources=result["sources"])
                except Exception as e:
                    chat.add_assistant_message(
                        f"⚠️ **Error**: {str(e)[:300]}", sources=[])
            st.rerun()

    # ── quick-start suggestions
    if not messages and _docs_ready():
        st.markdown("""
        <div style="margin-top:16px">
          <div style="font-size:0.75rem;color:#475569;margin-bottom:8px;text-transform:uppercase;letter-spacing:.06em">
            💡 Try asking
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap">
        """, unsafe_allow_html=True)
        suggestions = [
            "Summarize the main points",
            "What are the key findings?",
            "List the important dates",
            "Who are the main authors?",
        ]
        cols = st.columns(len(suggestions))
        for col, s in zip(cols, suggestions):
            with col:
                if st.button(s, use_container_width=True, key=f"sug_{s}"):
                    chat.add_user_message(s)
                    with st.spinner("🧠 Searching…"):
                        try:
                            result = _pipeline().answer(s)
                            st.session_state.last_chunks         = result.get("chunks", [])
                            st.session_state.last_query          = s
                            st.session_state.last_retrieval_mode = result.get("retrieval_mode", "unknown")
                            mode = result.get("mode", "extractive")
                            mode_badge = " `[Groq LLaMA]`" if mode == "groq" else " `[Extractive]`"
                            chat.add_assistant_message(result["answer"] + mode_badge,
                                                       sources=result["sources"])
                        except Exception as e:
                            chat.add_assistant_message(f"⚠️ Error: {str(e)[:200]}", sources=[])
                    st.rerun()
        st.markdown("</div></div>", unsafe_allow_html=True)

# ── Document Insights Tab ─────────────────────────────────────────────────────
def render_insights():
    meta = st.session_state.uploaded_files_meta
    docs = st.session_state.documents

    if not meta:
        st.markdown("""
        <div class="empty-state">
          <div class="icon">🔍</div>
          <h3>No documents yet</h3>
          <p>Upload PDFs from the sidebar to see document insights here.</p>
        </div>""", unsafe_allow_html=True)
        return

    # ── Document cards
    st.markdown('<div style="font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-bottom:14px">📄 Uploaded Documents</div>', unsafe_allow_html=True)
    cols = st.columns(min(len(meta), 3))
    for i, m in enumerate(meta):
        with cols[i % len(cols)]:
            st.markdown(f"""
            <div class="info-card">
              <div style="font-size:1.4rem;margin-bottom:8px">📑</div>
              <div style="font-weight:600;font-size:0.9rem;color:#e2e8f0;
                          white-space:nowrap;overflow:hidden;text-overflow:ellipsis">
                {m['name']}</div>
              <div style="margin-top:10px;display:flex;gap:16px">
                <div><div class="card-title">Pages</div>
                  <div style="font-size:1.3rem;font-weight:700;color:#a5b4fc">{m['pages']}</div></div>
                <div><div class="card-title">Chunks</div>
                  <div style="font-size:1.3rem;font-weight:700;color:#34d399">{m['chunks']}</div></div>
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ── Summarizer
    st.markdown('<div style="font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-bottom:14px">📝 Document Summary</div>', unsafe_allow_html=True)
    options = ["All documents"] + [m["name"] for m in meta]
    col_sel, col_btn = st.columns([4, 1])
    with col_sel:
        selected = st.selectbox("Document", options, label_visibility="collapsed")
    with col_btn:
        do_sum = st.button("✨ Summarize", use_container_width=True)

    if do_sum:
        if not docs:
            st.warning("Process documents first.")
        else:
            src = "" if selected == "All documents" else Path(selected).stem
            with st.spinner("Generating summary…"):
                try:
                    res = _summarizer().summarize_documents(docs, source_filter=src)
                    st.session_state.last_summary = res
                except Exception as e:
                    st.error(f"Summarization failed: {str(e)[:200]}")

    if st.session_state.last_summary:
        r = st.session_state.last_summary
        st.markdown(f"""
        <div class="info-card" style="margin-top:14px">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px">
            <span style="font-weight:600;color:#a5b4fc">📋 Summary</span>
            <span style="font-size:0.72rem;color:#475569">{r.get('source','—')} · {r.get('chunk_count',0)} chunks</span>
          </div>
          <div style="color:#cbd5e1;font-size:0.88rem;line-height:1.7">{r.get('summary','')}</div>
        </div>""", unsafe_allow_html=True)

    # ── Keyword / Semantic Search
    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-bottom:14px">🔎 Search Documents</div>', unsafe_allow_html=True)

    sc1, sc2 = st.columns([5, 1])
    with sc1:
        q = st.text_input("Search query", placeholder="Enter keywords or a sentence for semantic search…",
                           label_visibility="collapsed", key="search_q")
    with sc2:
        do_search = st.button("Search 🔍", use_container_width=True)

    if do_search and q.strip():
        if not _docs_ready():
            st.warning("No index available.")
        else:
            results = st.session_state.vector_store.similarity_search_with_score(q, k=5)
            st.session_state.search_results = results

    if st.session_state.search_results:
        st.markdown(f"<div style='font-size:0.78rem;color:#64748b;margin:10px 0 8px'>Top {len(st.session_state.search_results)} results</div>", unsafe_allow_html=True)
        for doc, score in st.session_state.search_results:
            src  = doc.metadata.get("source", "—")
            pg   = doc.metadata.get("page", "?")
            dist = f"{score:.4f}"
            snippet = doc.page_content[:300].replace("\n", " ")
            st.markdown(f"""
            <div class="info-card" style="margin-bottom:10px">
              <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                <span class="src-chip">📄 {src} · p.{pg}</span>
                <span style="font-size:0.7rem;color:#475569">score: {dist}</span>
              </div>
              <div style="font-size:0.85rem;color:#94a3b8;line-height:1.6">{snippet}…</div>
            </div>""", unsafe_allow_html=True)

# ── Dashboard Tab ─────────────────────────────────────────────────────────────
def render_dashboard():
    try:
        import pandas as pd
        import plotly.graph_objects as go
        import plotly.express as px
        HAS_PLOTLY = True
    except ImportError:
        HAS_PLOTLY = False

    meta  = st.session_state.uploaded_files_meta
    docs  = st.session_state.documents
    hist  = st.session_state.chat_history

    total_docs    = len(meta)
    total_pages   = sum(m["pages"]  for m in meta)
    total_chunks  = len(docs)
    total_queries = hist.get_question_count()

    # ── KPI row
    st.markdown('<div style="font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-bottom:16px">📊 Usage Overview</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📁 Documents", total_docs)
    k2.metric("📄 Pages Processed", total_pages)
    k3.metric("🧩 Chunks Indexed", total_chunks)
    k4.metric("❓ Queries Asked", total_queries)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    if not meta:
        st.markdown("""
        <div class="empty-state">
          <div class="icon">📊</div>
          <h3>No data yet</h3>
          <p>Upload documents to populate the dashboard charts.</p>
        </div>""", unsafe_allow_html=True)
        return

    if not HAS_PLOTLY:
        st.info("Install plotly (`pip install plotly`) for interactive charts.")
        st.markdown("### Document Breakdown")
        for m in meta:
            with st.expander(f"📎 {m['name']}"):
                st.write(f"Pages: {m['pages']}  ·  Chunks: {m['chunks']}")
        return

    # ── Charts row
    col_bar, col_pie = st.columns(2)

    # Bar: pages per document
    with col_bar:
        names  = [m["name"][:25]+"…" if len(m["name"])>25 else m["name"] for m in meta]
        pages  = [m["pages"]  for m in meta]
        chunks = [m["chunks"] for m in meta]

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(name="Pages",  x=names, y=pages,
            marker_color="#6366f1",
            marker_line_width=0))
        fig_bar.add_trace(go.Bar(name="Chunks", x=names, y=chunks,
            marker_color="#8b5cf6",
            marker_line_width=0))
        fig_bar.update_layout(
            title=dict(text="Pages & Chunks per Document", font_color="#94a3b8", font_size=13),
            barmode="group",
            paper_bgcolor="#13141f", plot_bgcolor="#13141f",
            font_color="#94a3b8",
            xaxis=dict(gridcolor="#1e2230", showline=False, tickfont_color="#64748b"),
            yaxis=dict(gridcolor="#1e2230", showline=False, tickfont_color="#64748b"),
            legend=dict(bgcolor="rgba(0,0,0,0)", font_color="#94a3b8"),
            margin=dict(l=10, r=10, t=40, b=10),
            height=300,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Pie: chunk distribution
    with col_pie:
        fig_pie = go.Figure(go.Pie(
            labels=names, values=chunks,
            hole=0.55,
            marker=dict(colors=["#6366f1","#8b5cf6","#a78bfa","#c4b5fd","#ddd6fe"],
                        line=dict(color="#0a0b0f", width=2)),
            textfont_color="#94a3b8",
        ))
        fig_pie.add_annotation(text=f"{total_chunks}<br><span style='font-size:9'>chunks</span>",
            x=0.5, y=0.5, font_size=18, font_color="#e2e8f0", showarrow=False)
        fig_pie.update_layout(
            title=dict(text="Chunk Distribution", font_color="#94a3b8", font_size=13),
            paper_bgcolor="#13141f", plot_bgcolor="#13141f",
            font_color="#94a3b8",
            legend=dict(bgcolor="rgba(0,0,0,0)", font_color="#94a3b8"),
            margin=dict(l=10, r=10, t=40, b=10),
            height=300,
            showlegend=len(meta) <= 6,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # ── Document detail table
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.8rem;font-weight:600;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin-bottom:12px">📋 Document Detail</div>', unsafe_allow_html=True)

    df = pd.DataFrame([{"Document": m["name"],
                         "Pages": m["pages"],
                         "Chunks": m["chunks"],
                         "Avg chunk/page": round(m["chunks"]/max(m["pages"],1), 1)}
                        for m in meta])

    st.dataframe(df, use_container_width=True, hide_index=True,
        column_config={
            "Document": st.column_config.TextColumn("Document"),
            "Pages":    st.column_config.NumberColumn("Pages",    format="%d"),
            "Chunks":   st.column_config.NumberColumn("Chunks",   format="%d"),
            "Avg chunk/page": st.column_config.NumberColumn("Avg Chunks/Page", format="%.1f"),
        })

# ── Debug Tab ─────────────────────────────────────────────────────────────────
def render_debug():
    st.markdown("""
    <div style="background:linear-gradient(135deg,#13141f,#1a1d2e);border:1px solid #252840;
                border-radius:14px;padding:18px 22px;margin-bottom:20px">
      <div style="font-size:1rem;font-weight:700;color:#e2e8f0;margin-bottom:4px">
        🐛 Retrieval Debug Panel</div>
      <div style="font-size:0.8rem;color:#64748b">
        Shows the exact chunks retrieved for your last query — ranked by relevance score.
        Lower L2 score = more similar to your question.
        MMR chunks add diversity; they may have no score.</div>
    </div>
    """, unsafe_allow_html=True)

    chunks = st.session_state.get("last_chunks", [])
    query  = st.session_state.get("last_query", "")

    if not chunks:
        st.markdown("""
        <div class="empty-state">
          <div class="icon">🔍</div>
          <h3>No query yet</h3>
          <p>Ask a question in the Chat tab — retrieved chunks will appear here.</p>
        </div>""", unsafe_allow_html=True)
        return

    # Query banner
    retrieval_mode = st.session_state.get("last_retrieval_mode", "unknown")
    mode_colour = "#4ade80" if retrieval_mode == "full-text" else "#a5b4fc"
    mode_label  = "📄 Full-text (small doc)" if retrieval_mode == "full-text" else "🔍 MMR + Similarity"
    st.markdown(f"""
    <div style="background:#0f172a;border:1px solid #1e3a5f;border-radius:10px;
                padding:12px 16px;margin-bottom:16px;display:flex;align-items:center;
                justify-content:space-between;flex-wrap:wrap;gap:8px">
      <div style="display:flex;align-items:center;gap:10px">
        <span style="font-size:1.1rem">❓</span>
        <span style="font-size:0.9rem;color:#7dd3fc;font-weight:500">{query}</span>
      </div>
      <span style="background:#1a1d2e;border:1px solid #252840;border-radius:20px;
                   padding:3px 12px;font-size:0.72rem;color:{mode_colour};font-weight:600">
        {mode_label}
      </span>
    </div>
    """, unsafe_allow_html=True)

    # Summary row
    n_scored = sum(1 for c in chunks if c["score"] is not None)
    n_mmr    = len(chunks) - n_scored
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Chunks Retrieved", len(chunks))
    c2.metric("Similarity-scored",      n_scored)
    c3.metric("MMR-only (no score)",    n_mmr)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Score bar chart
    if n_scored > 0:
        try:
            import plotly.graph_objects as go
            scored = [(c["rank"], c["score"]) for c in chunks if c["score"] is not None]
            ranks  = [f"#{r}" for r, _ in scored]
            scores = [s for _, s in scored]
            # colour: green (low L2) → red (high L2)
            max_s = max(scores) if scores else 1
            colours = [
                f"rgba({int(255 * s/max_s)},{int(200 * (1-s/max_s))},80,0.85)"
                for s in scores
            ]
            fig = go.Figure(go.Bar(
                x=ranks, y=scores,
                marker_color=colours,
                text=[f"{s:.3f}" for s in scores],
                textposition="outside",
            ))
            fig.update_layout(
                title=dict(text="L2 Distance per Chunk (lower = more relevant)",
                           font=dict(color="#94a3b8", size=13)),
                paper_bgcolor="#0d0e14", plot_bgcolor="#0d0e14",
                font=dict(color="#94a3b8"),
                xaxis=dict(title="Chunk Rank", gridcolor="#1e2230"),
                yaxis=dict(title="L2 Distance", gridcolor="#1e2230"),
                height=280, margin=dict(t=40, b=30, l=40, r=20),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.8rem;font-weight:600;color:#94a3b8;'
                'text-transform:uppercase;letter-spacing:.08em;margin-bottom:12px">'
                '📄 Chunk Contents</div>', unsafe_allow_html=True)

    for chunk in chunks:
        score_str = f"{chunk['score']:.4f}" if chunk["score"] is not None else "MMR / full-text"
        score_colour = "#4ade80" if (chunk["score"] is not None and chunk["score"] < 0.8) \
                  else "#fbbf24" if (chunk["score"] is not None and chunk["score"] < 1.2) \
                  else "#94a3b8"

        confidence = (
            "✅ High confidence"   if chunk["score"] is not None and chunk["score"] < 0.8 else
            "🟡 Medium confidence" if chunk["score"] is not None and chunk["score"] < 1.2 else
            "📄 Full-text / MMR"   if chunk["score"] is None else
            "🔴 Low confidence"
        )

        with st.expander(
            f"#{chunk['rank']}  ·  {chunk['source']}  ·  page {chunk['page']}"
            f"  ·  chunk #{chunk.get('chunk_index','?')}  ·  score: {score_str}",
            expanded=(chunk["rank"] <= 3)
        ):
            st.markdown(
                f'<div style="display:flex;gap:10px;align-items:center;margin-bottom:10px">'
                f'<span style="background:#1a1d2e;border:1px solid #252840;'
                f'border-radius:6px;padding:3px 10px;font-size:0.75rem;'
                f'color:{score_colour};font-weight:600;">L2 = {score_str}</span>'
                f'<span style="font-size:0.75rem;color:#64748b;">{confidence}</span>'
                f'<span style="font-size:0.75rem;color:#475569;margin-left:auto;">'
                f'📄 {chunk["source"]} &nbsp;|&nbsp; page {chunk["page"]} &nbsp;|&nbsp; chunk {chunk.get("chunk_index","?")}'
                f'</span></div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div style="background:#0d0e14;border:1px solid #1e2230;'
                f'border-radius:8px;padding:14px 16px;font-size:0.82rem;'
                f'color:#cbd5e1;line-height:1.7;white-space:pre-wrap;">'
                f'{chunk["content"]}'
                f'</div>',
                unsafe_allow_html=True
            )


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    render_sidebar()
    render_header()

    tab_chat, tab_insights, tab_dash, tab_debug = st.tabs([
        "  💬  Chat  ",
        "  🔍  Document Insights  ",
        "  📊  Dashboard  ",
        "  🐛  Debug  ",
    ])

    with tab_chat:
        render_chat()

    with tab_insights:
        render_insights()

    with tab_dash:
        render_dashboard()

    with tab_debug:
        render_debug()

if __name__ == "__main__":
    main()
