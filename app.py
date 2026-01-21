import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import rag_pipeline as rp

RAW_PDF_DIR = Path("data") / "raw" / "pdfs"
RAW_TEXT_DIR = Path("data") / "raw" / "texts"
VECTORSTORE_DIR = Path(rp.DB_DIR)
COLLECTION_NAME = rp.COLLECTION_NAME


def _reset_vectorstore():
    rp.reset_vectorstore(collection_name=COLLECTION_NAME)


def _ensure_dirs():
    RAW_PDF_DIR.mkdir(parents=True, exist_ok=True)
    RAW_TEXT_DIR.mkdir(parents=True, exist_ok=True)


def _unique_destination_path(dest_dir: Path, filename: str) -> Path:
    safe_name = Path(filename).name
    candidate = dest_dir / safe_name
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    for i in range(2, 10_000):
        alt = dest_dir / f"{stem}__{i}{suffix}"
        if not alt.exists():
            return alt

    raise RuntimeError(f"Could not find a unique filename for: {safe_name}")


def _save_uploaded_files(uploaded_files) -> list[Path]:
    saved = []
    for uf in uploaded_files or []:
        suffix = Path(uf.name).suffix.lower()
        dest_dir = RAW_PDF_DIR if suffix == ".pdf" else RAW_TEXT_DIR
        dest = _unique_destination_path(dest_dir, uf.name)
        dest.write_bytes(uf.getbuffer())
        saved.append(dest)
    return saved


def _ingest_current_raw_dir() -> dict:
    stats = rp.ingest_sources(pdf_dir=str(RAW_PDF_DIR), text_dir=str(RAW_TEXT_DIR))
    stats["pdf_dir"] = str(RAW_PDF_DIR)
    stats["text_dir"] = str(RAW_TEXT_DIR)
    return stats


st.set_page_config(page_title="Lecture-Saver 3000", layout="centered")
st.title("🎓 Lecture-Saver 3000")

_ensure_dirs()

if "index_ready" not in st.session_state:
    st.session_state.index_ready = VECTORSTORE_DIR.exists()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Upload files")

    uploaded = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded:
        st.write("Selected:")
        for uf in uploaded:
            st.write(f"- {uf.name}")

    st.divider()
    st.header("Build / Update Index")

    rebuild = st.checkbox("Rebuild from scratch (clears vectorstore)", value=False)

    col1, col2 = st.columns(2)
    with col1:
        build_clicked = st.button("Build / Update", type="primary", use_container_width=True)
    with col2:
        clear_chat_clicked = st.button("Clear chat", use_container_width=True)

    if clear_chat_clicked:
        st.session_state.chat_history = []

    if build_clicked:
        if rebuild:
            st.session_state.index_ready = False
            _reset_vectorstore()

            for file_path in RAW_PDF_DIR.glob("*.*"):
                try:
                    file_path.unlink()
                except Exception:
                    pass
            for file_path in RAW_TEXT_DIR.glob("*.*"):
                try:
                    file_path.unlink()
                except Exception:
                    pass

        saved_paths = _save_uploaded_files(uploaded)

        if not any(RAW_PDF_DIR.glob("*.pdf")) and not any(RAW_TEXT_DIR.glob("*.txt")) and not any(RAW_TEXT_DIR.glob("*.md")):
            st.session_state.index_ready = False
            st.error("No files available to index. Upload at least one file, then click 'Build / Update'.")
        else:
            try:
                with st.spinner("Indexing Files..."):
                    stats = _ingest_current_raw_dir()
            except Exception as e:
                st.session_state.index_ready = False
                st.error(str(e))
            else:
                st.session_state.index_ready = True

                st.success("Ingestion complete")
                st.write(f"- PDF dir: {stats['pdf_dir']}")
                st.write(f"- Pages loaded: {stats['pages_loaded']}")
                st.write(f"- Chunks created: {stats['chunks_created']}")
                st.write(f"- Chunks indexed: {stats['chunks_indexed']}")
                st.write(f"- Collection: {stats['collection']}")
                if "index_mode" in stats:
                    st.write(f"- Index mode: {stats['index_mode']}")

        if saved_paths:
            st.write("Saved uploads:")
            for p in saved_paths:
                st.write(f"- {p.name}")

st.divider()

if not st.session_state.index_ready:
    st.info("Upload files in the sidebar, then click 'Build / Update' to create the index.")
    st.stop()

st.subheader("Chat")

top_k = st.slider("Top-k retrieved chunks", min_value=3, max_value=10, value=5, step=1)
show_retrieved = st.checkbox("Show retrieved chunks", value=False)

for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])

question = st.chat_input("Ask a question about your uploaded lectures")
if question:
    with st.chat_message("user"):
        st.write(question)

    chunks = rp.retrieve(question, top_k=top_k)
    messages = rp.build_messages(question, chunks)
    answer = rp.generate_answer(messages)

    if rp.is_unknown_answer(answer):
        sources_block = rp.build_sources_block([], include_header_if_empty=True)
        final_answer = f"{answer}\n\n{sources_block}"
    else:
        sources_block = rp.build_sources_block(chunks)
        final_answer = answer if not sources_block else f"{answer}\n\n{sources_block}"

    with st.chat_message("assistant"):
        st.write(final_answer)

        if show_retrieved:
            with st.expander("Retrieved context"):
                for i, c in enumerate(chunks, start=1):
                    st.markdown(f"**{i}. {c.get('source')} (Page {c.get('page')})**")
                    st.code((c.get("text") or "").strip())

    st.session_state.chat_history.append({"question": question, "answer": final_answer})
