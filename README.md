# Lecture-Saver 3000 (RAG-Based Academic Assistant)

A Retrieval-Augmented Generation (RAG) app that ingests your course PDFs/text notes, indexes them in a vector database (Chroma), and answers questions grounded in the retrieved context with page/file citations.

## Requirements

- Python 3.10+
- A Groq API key (free tier)

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```ini
GROQ_API_KEY=your_key_here
```

Optional:

```ini
GROQ_MODEL=llama-3.1-8b-instant
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
CHROMA_COLLECTION=lecture_chunks
```

Security note: never commit `.env`. If a key was ever committed or shared, rotate/revoke it immediately.

## Data Locations

- PDFs: `data/raw/pdfs/`
- Text notes (`.txt`, `.md`): `data/raw/texts/`
- Vector DB (Chroma, persistent): `vectorstore/chroma/`

## CLI Usage

### 1) Ingest (build/update the index)

```powershell
python rag_pipeline.py --ingest --pdf-dir "data\raw\pdfs"
```

### 2) Chat (multi-turn)

```powershell
python rag_pipeline.py --top-k 5
```

Options:
- `--top-k`: number of chunks to retrieve per question (recommended 3–5)
- `--show-retrieved`: print retrieved chunks to help debug grounding

## Streamlit App (UI)

```powershell
streamlit run app.py
```

- Upload PDFs and/or text files.
- Click "Build / Update" to index.
- Ask questions in the chat.

## Citations Behavior

- For grounded answers, the app appends a `🔍 Sources:` block with `Filename (Page N)` derived from retrieved chunk metadata.
- For “unknown/refusal” answers, the app still prints the `🔍 Sources:` header with no entries.

## Project Entry Points

- `rag_pipeline.py`: ingestion + retrieval + generation + citations (CLI)
- `app.py`: Streamlit UI that calls into `rag_pipeline.py`