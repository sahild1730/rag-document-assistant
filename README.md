# 🧠 RAG Document Assistant

> A production-ready **Retrieval-Augmented Generation (RAG)** application — upload PDFs, ask questions in natural language, and get precise cited answers powered by **Groq LLaMA 3.1**.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20DB-orange)](https://github.com/facebookresearch/faiss)
[![Groq](https://img.shields.io/badge/Groq-LLaMA%203.1-purple)](https://console.groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📸 Screenshots

> _Chat tab, Document Insights tab, and Debug panel shown below._

| Chat Interface | Document Insights | Debug Panel |
|---|---|---|
| ![Chat](screenshots/chat.png) | ![Insights](screenshots/insights.png) | ![Debug](screenshots/debug.png) |

---

## ✨ Features

### Core RAG Pipeline
- 📄 **Multi-PDF upload** — drag-and-drop one or more PDFs via the sidebar
- 🔍 **Smart retrieval** — auto-selects strategy based on document size:
  - **Small docs (< 20 chunks)**: full-text mode — entire document sent to LLM, nothing missed
  - **Large docs (≥ 20 chunks)**: MMR + similarity search (k=10 each), merged and deduplicated
- 🎯 **Keyword boosting** — factual questions (duration, location, dates, eligibility) trigger keyword-aware chunk injection
- 🤖 **Groq LLaMA 3.1** — `llama-3.1-8b-instant` for fast, accurate, no-hallucination answers
- ⚡ **Extractive fallback** — instant sentence-ranking answers using cached MiniLM embeddings (no API key needed)
- 📌 **Source citations** — every answer shows document name + page number

### No-Hallucination Prompting
- Temperature set to `0.0` — fully deterministic, no creative gap-filling
- System prompt explicitly forbids inference, assumptions, and external knowledge
- If the answer isn't in the document: _"The answer is not available in the retrieved document context."_

### UI & Experience
- 🎨 **Modern dark theme** — ChatGPT-style interface with message bubbles and avatars
- 📊 **Dashboard tab** — live metrics (docs / pages / chunks / queries), Plotly bar and donut charts
- 🔍 **Document Insights tab** — per-document cards, extractive summarizer, semantic search
- 🐛 **Debug tab** — see exact retrieved chunks ranked by L2 score, with confidence badges and a bar chart
- 💬 **Chat history** — full session history, exportable as `.txt`
- 🗑️ **Clear / Reset** — wipe chat or entire FAISS index from the sidebar

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI (app.py)                │
│  Sidebar: Upload → Process → API Key                    │
│  Tabs: Chat | Insights | Dashboard | Debug              │
└────────────┬────────────────────────────┬───────────────┘
             │                            │
     ┌───────▼────────┐          ┌────────▼────────┐
     │   PDF Loader   │          │   RAG Pipeline  │
     │  (PyMuPDF)     │          │                 │
     └───────┬────────┘          │  1. Size check  │
             │                   │  2. Full-text   │
     ┌───────▼────────┐          │     OR          │
     │  Text Splitter │          │  3. MMR + Sim   │
     │  (LangChain)   │          │  4. KW boost    │
     │  1000c / 200o  │          │  5. Groq API    │
     └───────┬────────┘          └────────┬────────┘
             │                            │
     ┌───────▼────────┐          ┌────────▼────────┐
     │  Embeddings    │          │  Chat History   │
     │  MiniLM-L6-v2  │          │  + Citations    │
     └───────┬────────┘          └─────────────────┘
             │
     ┌───────▼────────┐
     │  FAISS Index   │
     │  (persisted)   │
     └────────────────┘
```

---

## 📁 Project Structure

```
rag-document-assistant/
│
├── app.py                   # Streamlit entry point — UI, tabs, session state
├── requirements.txt         # All pinned dependencies
├── .env.example             # Environment variable template
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── pdf_loader.py        # PDF text extraction (PyMuPDF / fitz)
│   ├── text_splitter.py     # RecursiveCharacterTextSplitter wrapper
│   ├── embeddings.py        # MiniLM embedding model singleton
│   ├── vector_store.py      # FAISS index: build, persist, similarity + MMR search
│   ├── rag_pipeline.py      # Core RAG: retrieval strategy + Groq generation
│   ├── summarizer.py        # Extractive map-reduce summarizer
│   └── chat_history.py      # Session history + TXT export
│
├── data/
│   └── uploaded_docs/       # PDFs saved here after upload
│
├── vectorstore/             # Persisted FAISS index (auto-created)
├── screenshots/             # UI screenshots for README
└── assets/                  # Static assets
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-document-assistant.git
cd rag-document-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **PyTorch note:** `requirements.txt` uses the CPU build. If you have a CUDA GPU, replace `torch==2.3.1` with the appropriate CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/).

### 4. Get a free Groq API key

Groq gives you free access to LLaMA 3.1 — fast and accurate.

1. Go to **[console.groq.com](https://console.groq.com)**
2. Sign up (GitHub / Google login)
3. Click **API Keys → Create new key**
4. Copy the key (starts with `gsk_…`)

### 5. Configure the API key

**Option A — `.env` file (recommended)**

```bash
cp .env.example .env
```

Edit `.env`:
```
GROQ_API_KEY=gsk_your_key_here
```

**Option B — Sidebar input**

Paste the key directly in the app sidebar. It activates immediately.

### 6. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🖥️ Usage Guide

### Step 1 — Upload & Process

1. Click the **sidebar file uploader** → select one or more PDFs
2. Click **⚙️ Process Documents**
3. Watch the progress bar — chunks are embedded and indexed into FAISS

### Step 2 — Ask Questions

1. Switch to the **💬 Chat** tab
2. Type your question and press **Send ➤**
3. The answer appears with source citations (document + page)

The system automatically picks the best retrieval mode:
- **2-page JD or small doc** → full document sent to LLM — guaranteed to find "6 months internship duration"
- **50-page report** → MMR + similarity search with keyword boosting

### Step 3 — Debug Retrieval

Click the **🐛 Debug** tab after any query to inspect:
- Which retrieval mode was used (full-text vs MMR+similarity)
- Every retrieved chunk with its L2 distance score
- Confidence rating: ✅ High / 🟡 Medium / 🔴 Low
- A bar chart of scores across all chunks

### Step 4 — Summarize Documents

1. Go to **🔍 Document Insights** tab
2. Select a document (or "All documents")
3. Click **✨ Summarize**

---

## 🧠 Retrieval Strategy Details

| Condition | Strategy | Why |
|---|---|---|
| Total chunks < 20 | **Full-text mode** | Small docs — send everything, never miss a fact |
| Total chunks ≥ 20 | **MMR + Similarity** | Large docs — balance relevance and diversity |
| Factual question detected | **+ Keyword injection** | Scan all chunks for question keywords, prepend matches |
| Groq API error | **Extractive fallback** | Sentence-level MiniLM similarity, no download needed |

**Factual question keywords** (trigger keyword injection):  
`duration`, `how long`, `months`, `location`, `remote`, `date`, `eligibility`, `salary`, `stipend`, `responsibilities`, and more.

---

## ⚙️ Configuration Reference

| Setting | Location | Default | Notes |
|---|---|---|---|
| `GROQ_API_KEY` | `.env` or sidebar | — | Required for LLM answers |
| Chunk size | `src/text_splitter.py` | 1000 chars | Lower for more precise retrieval |
| Chunk overlap | `src/text_splitter.py` | 200 chars | Higher = better context continuity |
| Small doc threshold | `src/rag_pipeline.py` | 20 chunks | Docs below this use full-text mode |
| Top-k retrieval | `src/rag_pipeline.py` | 10 | Per method (MMR + similarity each) |
| LLM temperature | `src/rag_pipeline.py` | 0.0 | Keep at 0 to prevent hallucination |
| Groq model | `src/rag_pipeline.py` | `llama-3.1-8b-instant` | Free tier, ~500 tokens/sec |

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| **UI** | [Streamlit 1.35](https://streamlit.io) | Interactive web app |
| **LLM** | [Groq](https://console.groq.com) — LLaMA 3.1 8B | Fast, free, accurate generation |
| **Embeddings** | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 384-dim semantic vectors |
| **Vector DB** | [FAISS](https://github.com/facebookresearch/faiss) | Approximate nearest-neighbour search |
| **RAG Framework** | [LangChain 0.2](https://python.langchain.com) | Document loaders, splitters, chains |
| **PDF Parsing** | [PyMuPDF](https://pymupdf.readthedocs.io) | Reliable page-accurate extraction |
| **Charts** | [Plotly 5.x](https://plotly.com/python/) | Dashboard bar and donut charts |

---

## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first.

```bash
# Run the app in dev mode
streamlit run app.py --server.runOnSave true
```

---

## 📄 License

MIT © 2024 Sahil Pasha D — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [LangChain](https://langchain.com) for the RAG orchestration primitives
- [Groq](https://groq.com) for blazing-fast free LLM inference
- [Facebook Research](https://github.com/facebookresearch/faiss) for FAISS
- [Sentence Transformers](https://www.sbert.net/) for the embedding model
