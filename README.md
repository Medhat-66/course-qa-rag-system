# 📚 Standard Course Q&A RAG System

A production-grade Retrieval-Augmented Generation (RAG) application that answers student
questions **strictly** from uploaded course materials — PDF, DOCX, TXT, and CSV — with
transparent source attribution and zero hallucination tolerance.

Built as a portfolio-quality reference implementation of a real-world RAG system: modular
architecture, configurable LLM providers, persistent FAISS vector storage, hybrid retrieval,
and a polished Streamlit UI.

---

## ✨ Key Features

- **Multi-course, multi-format ingestion** — PDF (PyMuPDF), DOCX (python-docx), TXT, CSV (pandas)
- **Grounded answers only** — the assistant explicitly refuses to answer when the retrieved
  context is insufficient, instead of guessing
- **Full source attribution** — every answer lists filename, course, and page number
- **Configurable LLM provider** — OpenAI or Google Gemini, switchable via `.env` or the UI
- **Persistent FAISS vector database** — build once, query many times; rebuild on demand
- **Hybrid retrieval (bonus)** — BM25 keyword search + FAISS dense search via `EnsembleRetriever`
- **Streaming responses** in the UI for a live "typing" experience
- **Similarity score display** and expandable retrieved chunks for full transparency
- **Session question history** and **PDF export** of the latest answer
- **Structured logging** across every pipeline stage
- **Defensive error handling** everywhere — missing API keys, corrupt files, empty indexes, etc.
- **Unit tests** for loading, chunking, and retrieval

---

## 🏗️ Architecture

```
                 ┌──────────────┐
   Question ───▶ │  Retriever   │───▶ Top-K relevant chunks (FAISS / Hybrid)
                 └──────┬───────┘
                        │
                        ▼
                 ┌──────────────┐
                 │   Prompt     │  (context + guardrail instructions)
                 └──────┬───────┘
                        │
                        ▼
                 ┌──────────────┐
                 │     LLM      │  (OpenAI or Gemini, configurable)
                 └──────┬───────┘
                        │
                        ▼
                 Answer + Sources
```

**Ingestion pipeline** (`build_database.py`):

```
Documents (PDF/DOCX/TXT/CSV)
        │  loader.py     — extract & clean text per format
        ▼
Raw Segments
        │  splitter.py   — RecursiveCharacterTextSplitter (800 / 150 overlap)
        ▼
Chunks + Metadata (course, filename, page, doc_type, chunk_id)
        │  embeddings.py — BAAI/bge-base-en-v1.5 (configurable)
        ▼
Vectors
        │  vector_store.py — FAISS, persisted to disk
        ▼
Persisted Vector Database (vector_db/)
```

---

## 📁 Folder Structure

```
project/
│
├── app/
│   ├── __init__.py
│   ├── loader.py          # Multi-format document loading
│   ├── splitter.py        # Cleaning + chunking with metadata
│   ├── embeddings.py       # Embedding model factory
│   ├── vector_store.py     # FAISS persistence layer
│   ├── retriever.py        # Similarity + hybrid (BM25+FAISS) retrieval
│   ├── rag_pipeline.py     # End-to-end orchestration, LLM providers
│   ├── prompt.py           # RAG prompt template & guardrails
│   └── utils.py            # Logging, config, text helpers, exceptions
│
├── data/
│   ├── course_1/
│   ├── course_2/
│   └── course_3/
│
├── vector_db/              # Persisted FAISS index (generated)
│
├── tests/
│   ├── test_loader.py
│   ├── test_splitter.py
│   └── test_retriever.py
│
├── streamlit_app.py        # Streamlit UI
├── build_database.py       # CLI: (re)build the vector database
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🚀 Installation

```bash
git clone <your-repo-url>
cd project
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 🔑 Environment Variables

Copy the template and fill in your keys:

```bash
cp .env.example .env
```

| Variable          | Description                                      | Default                 |
|-------------------|---------------------------------------------------|--------------------------|
| `LLM_PROVIDER`    | `openai` or `gemini`                              | `openai`                |
| `OPENAI_API_KEY`  | Required if `LLM_PROVIDER=openai`                 | —                        |
| `GOOGLE_API_KEY`  | Required if `LLM_PROVIDER=gemini`                 | —                        |
| `MODEL_NAME`      | Chat model name                                   | `gpt-4o-mini`            |
| `EMBEDDING_MODEL` | Sentence-Transformers model                       | `BAAI/bge-base-en-v1.5`  |
| `CHUNK_SIZE`      | Characters per chunk                              | `800`                    |
| `CHUNK_OVERLAP`   | Overlap between chunks                            | `150`                    |
| `TOP_K`           | Number of chunks retrieved per query              | `5`                      |
| `DATA_DIR`        | Root folder for course documents                  | `data`                   |
| `VECTOR_DB_DIR`   | Output folder for the FAISS index                 | `vector_db`              |

## 📥 Adding Course Materials

Place files under `data/<course_name>/`:

```
data/
  course_1/
    syllabus.pdf
    lecture_notes.docx
  course_2/
    dataset.csv
```

## 🏗️ Building the Vector Database

```bash
python build_database.py
```

This loads every supported file, cleans and chunks the text, embeds it, and persists a FAISS
index to `vector_db/`. Re-run any time your course materials change, or use **Rebuild Database**
in the Streamlit sidebar.

## ▶️ Running the App

```bash
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints (typically `http://localhost:8501`).

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 🖼️ Screenshots

_(placeholders — add screenshots after running the app)_

- `docs/screenshot_main.png` — Main Q&A interface
- `docs/screenshot_sidebar.png` — Sidebar configuration & upload
- `docs/screenshot_sources.png` — Source attribution & retrieved chunks

---

## 🔮 Future Improvements

- [ ] Reranking retrieved chunks with a cross-encoder for higher precision
- [ ] Per-course access control / multi-tenant auth
- [ ] Async ingestion pipeline for large document batches
- [ ] Swap FAISS for a managed vector DB (Pinecone / Qdrant) for horizontal scaling
- [ ] Conversation-aware follow-up question rewriting
- [ ] Automated evaluation harness (answer relevancy, faithfulness, context precision)
- [ ] Docker Compose deployment with a reverse proxy
- [ ] CI pipeline running `pytest` + linting on every push

---

## 🧠 Design Principles

- **Single-responsibility modules** — each file in `app/` owns exactly one concern
- **Fail loud, fail safe** — custom exceptions (`DocumentLoadError`, `VectorStoreError`,
  `RetrievalError`, `GenerationError`, `ConfigurationError`) surface actionable errors instead
  of silent failures or stack traces in the UI
- **No hidden state** — configuration flows explicitly through a single `Settings` dataclass
- **Provider-agnostic LLM layer** — adding a third provider means touching only `rag_pipeline.py`
- **Testable by construction** — pure functions and dependency-injected retrievers/stores make
  unit testing straightforward without hitting real APIs

---

## 📜 License

MIT — use this project freely as a portfolio piece or a foundation for your own RAG systems.
