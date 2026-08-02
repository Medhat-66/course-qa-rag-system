"""
streamlit_app.py
=================

Professional Streamlit front-end for the Standard Course Q&A RAG System.

Features
--------
- Sidebar: document upload, rebuild database, course selector, LLM provider
- Main page: question box, streamed answer, source attribution, expandable
  retrieved chunks with similarity scores
- Question history for the session
- Dark-mode-friendly custom CSS
- Export the latest answer to PDF
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import streamlit as st

from app.embeddings import get_embedding_model
from app.loader import load_documents
from app.rag_pipeline import RAGPipeline
from app.retriever import Retriever
from app.splitter import ChunkingConfig, split_documents
from app.utils import ConfigurationError, GenerationError, RetrievalError, get_logger, load_settings
from app.vector_store import VectorStoreManager

logger = get_logger(__name__)

st.set_page_config(
    page_title="Course Q&A RAG System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 2rem; max-width: 1100px; }
    .source-card {
        background: rgba(127, 127, 127, 0.08);
        border-left: 4px solid #6C63FF;
        border-radius: 6px;
        padding: 0.6rem 1rem;
        margin-bottom: 0.5rem;
    }
    .answer-box {
        background: rgba(108, 99, 255, 0.08);
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        border: 1px solid rgba(108, 99, 255, 0.25);
    }
    .app-title { font-weight: 700; font-size: 2rem; margin-bottom: 0; }
    .app-subtitle { color: gray; margin-top: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cached resource loaders
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner=False)
def _load_embeddings(model_name: str):
    return get_embedding_model(model_name)


def _get_vector_manager(settings) -> VectorStoreManager:
    embeddings = _load_embeddings(settings.embedding_model)
    return VectorStoreManager(settings.vector_db_dir, embeddings)


def _get_pipeline(settings) -> RAGPipeline | None:
    manager = _get_vector_manager(settings)
    if not manager.exists():
        return None
    store = manager.load()
    retriever = Retriever(store, top_k=settings.top_k)
    return RAGPipeline(retriever, settings)


def _discover_courses(data_dir: str) -> list[str]:
    root = Path(data_dir)
    if not root.exists():
        return []
    return sorted([d.name for d in root.iterdir() if d.is_dir()])


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: question, answer, sources
if "last_response" not in st.session_state:
    st.session_state.last_response = None

settings = load_settings()

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    llm_provider = st.selectbox(
        "LLM Provider",
        options=["openai", "gemini"],
        index=0 if settings.llm_provider == "openai" else 1,
        help="Configurable per project spec — requires the matching API key in .env",
    )
    settings = settings.__class__(**{**settings.__dict__, "llm_provider": llm_provider})

    st.markdown("---")
    st.markdown("### 📂 Course Materials")

    courses = _discover_courses(settings.data_dir)
    course_options = ["All Courses"] + courses
    selected_course = st.selectbox("Select course", options=course_options)

    st.markdown("---")
    st.markdown("### ⬆️ Upload Documents")

    upload_course = st.text_input("Target course folder", value=courses[0] if courses else "course_1")
    uploaded_files = st.file_uploader(
        "Upload PDF / DOCX / TXT / CSV",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
    )

    if st.button("Save uploaded files", disabled=not uploaded_files):
        target_dir = Path(settings.data_dir) / upload_course
        target_dir.mkdir(parents=True, exist_ok=True)
        for f in uploaded_files:
            with open(target_dir / f.name, "wb") as out:
                out.write(f.getbuffer())
        st.success(f"Saved {len(uploaded_files)} file(s) to '{upload_course}'. Rebuild the database to index them.")

    st.markdown("---")
    st.markdown("### 🛠️ Vector Database")

    manager = _get_vector_manager(settings)
    db_status = "✅ Ready" if manager.exists() else "⚠️ Not built yet"
    st.write(f"Status: **{db_status}**")

    if st.button("🔄 Rebuild Database", type="primary"):
        with st.spinner("Loading documents, chunking, embedding, and indexing..."):
            try:
                raw_docs = load_documents(settings.data_dir)
                if not raw_docs:
                    st.error("No documents found to index. Add files under the data/ directory first.")
                else:
                    chunks = split_documents(
                        raw_docs,
                        config=ChunkingConfig(
                            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
                        ),
                    )
                    manager.rebuild(chunks)
                    st.success(f"Database rebuilt successfully: {len(chunks)} chunks indexed.")
                    st.cache_resource.clear()
            except Exception as exc:  # noqa: BLE001
                logger.error("Database rebuild failed: %s", exc)
                st.error(f"Rebuild failed: {exc}")

    if manager.exists() and st.button("🗑️ Delete Database"):
        shutil.rmtree(settings.vector_db_dir, ignore_errors=True)
        st.cache_resource.clear()
        st.success("Vector database deleted.")
        st.rerun()

# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #

st.markdown('<p class="app-title">📚 Course Q&A RAG System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="app-subtitle">Ask questions about your course materials. Answers are grounded strictly in your uploaded documents.</p>',
    unsafe_allow_html=True,
)
st.markdown("")

pipeline = _get_pipeline(settings)

if pipeline is None:
    st.warning(
        "No vector database found yet. Add documents under `data/<course_name>/` and click "
        "**Rebuild Database** in the sidebar to get started."
    )
else:
    question = st.text_input(
        "Ask a question about your course materials",
        placeholder="e.g. What are the main assumptions of linear regression?",
    )
    ask_col, clear_col = st.columns([1, 1])
    ask_clicked = ask_col.button("Ask", type="primary", use_container_width=True)
    clear_col.button("Clear history", use_container_width=True, on_click=lambda: st.session_state.history.clear())

    if ask_clicked and question.strip():
        answer_placeholder = st.empty()
        try:
            with st.spinner("Retrieving relevant course material..."):
                streamed_text = ""
                for piece in pipeline.answer_stream(question, course=selected_course):
                    streamed_text += piece
                    answer_placeholder.markdown(
                        f'<div class="answer-box">{streamed_text}▌</div>', unsafe_allow_html=True
                    )

            # Run the non-streaming call too, to reliably get structured sources.
            response = pipeline.answer(question, course=selected_course)
            answer_placeholder.markdown(f'<div class="answer-box">{response.answer}</div>', unsafe_allow_html=True)

            if response.sources:
                st.markdown("#### 📎 Sources")
                for src in response.sources:
                    page_str = f" — Page {src.page}" if src.page else ""
                    st.markdown(
                        f'<div class="source-card"><b>{src.filename}</b> ({src.course}){page_str} '
                        f'<span style="color:gray;">— relevance {src.score}</span></div>',
                        unsafe_allow_html=True,
                    )

            if response.retrieved_chunks:
                with st.expander("🔍 View retrieved chunks"):
                    for rc in response.retrieved_chunks:
                        meta = rc.document.metadata
                        st.markdown(
                            f"**{meta.get('filename')}** (page {meta.get('page')}, "
                            f"score {round(rc.score, 4)})"
                        )
                        st.text(rc.document.page_content[:800])
                        st.markdown("---")

            st.session_state.history.append(
                {
                    "question": question,
                    "answer": response.answer,
                    "sources": [f"{s.filename} (p.{s.page})" for s in response.sources],
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
            )
            st.session_state.last_response = response

        except ConfigurationError as exc:
            st.error(f"Configuration error: {exc}")
        except RetrievalError as exc:
            st.error(f"Retrieval error: {exc}")
        except GenerationError as exc:
            st.error(f"Generation error: {exc}")
        except Exception as exc:  # noqa: BLE001
            logger.error("Unexpected error answering question: %s", exc)
            st.error(f"An unexpected error occurred: {exc}")

    if st.session_state.last_response and st.session_state.last_response.answer:
        if st.button("📄 Export last answer to PDF"):
            try:
                from fpdf import FPDF

                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("Helvetica", size=12)
                pdf.multi_cell(0, 8, st.session_state.last_response.answer)
                out_path = Path("exported_answer.pdf")
                pdf.output(str(out_path))
                with open(out_path, "rb") as f:
                    st.download_button("Download PDF", f, file_name="answer.pdf")
            except ImportError:
                st.error("Install 'fpdf2' to enable PDF export: pip install fpdf2")

    if st.session_state.history:
        st.markdown("---")
        st.markdown("#### 🕘 Question History")
        for item in reversed(st.session_state.history[-10:]):
            with st.expander(f"{item['timestamp']} — {item['question']}"):
                st.write(item["answer"])
                if item["sources"]:
                    st.caption("Sources: " + ", ".join(item["sources"]))
