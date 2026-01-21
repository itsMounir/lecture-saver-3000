import argparse
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

from groq import Groq

_groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")


def generate_answer(messages: list[dict], model: str = DEFAULT_MODEL, temperature: float = 0) -> str:
    response = _groq_client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


UNKNOWN_ANSWER_EN = "I don't know based on the provided material."
UNKNOWN_ANSWER_AR = "لا أعرف على أساس المواد المُقدمة."


def _normalize_text(text: str) -> str:
    if text is None:
        return ""

    normalized = " ".join(text.strip().split())
    return normalized.rstrip(" .!?:;؟،۔。")


def is_unknown_answer(answer: str) -> bool:
    if answer is None:
        return False

    normalized = _normalize_text(answer)
    return normalized in {
        _normalize_text(UNKNOWN_ANSWER_EN),
        _normalize_text(UNKNOWN_ANSWER_AR),
        _normalize_text("I don't know based on the provided lectures."),
    }


BASE_SYSTEM_PROMPT = (
    "You are a university tutor. "
    "Answer ONLY using the provided context. "
    "Do not invent sources, page numbers, or quotes. "
    "Do not guess or infer missing information. "
    "If the context does not explicitly contain the answer, you MUST refuse. "
    "Your entire answer must be written in the required answer language only."
)


def _detect_language_hint(text: str):
    if not text:
        return None

    language_ranges = {
        "Arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
        "Cyrillic": [(0x0400, 0x04FF), (0x0500, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)],
        "Chinese": [(0x3400, 0x4DBF), (0x4E00, 0x9FFF)],
        "Japanese": [(0x3040, 0x309F), (0x30A0, 0x30FF), (0x31F0, 0x31FF)],
        "Korean": [(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)],
        "Hebrew": [(0x0590, 0x05FF)],
        "Greek": [(0x0370, 0x03FF)],
        "Hindi": [(0x0900, 0x097F)],
        "Thai": [(0x0E00, 0x0E7F)],
    }

    counts = {k: 0 for k in language_ranges}
    for ch in text:
        cp = ord(ch)
        for lang, ranges in language_ranges.items():
            for lo, hi in ranges:
                if lo <= cp <= hi:
                    counts[lang] += 1
                    break

    best_lang = None
    best_count = 0
    for lang, count in counts.items():
        if count > best_count:
            best_lang = lang
            best_count = count

    if best_count > 0:
        return best_lang

    latin_letters = 0
    for ch in text:
        if ch.isascii() and ch.isalpha():
            latin_letters += 1

    if latin_letters > 0:
        return "English"

    return None


def unknown_answer_for_question(question: str) -> str:
    lang = _detect_language_hint(question)
    if lang == "Arabic":
        return UNKNOWN_ANSWER_AR

    return UNKNOWN_ANSWER_EN


def build_system_prompt(question: str) -> str:
    lang = _detect_language_hint(question)
    refusal = unknown_answer_for_question(question)

    if lang:
        lang_instruction = (
            f"The required answer language is {lang}. "
            f"Write the entire answer in {lang} only. "
            "Do not answer in any other language."
        )
    else:
        lang_instruction = (
            "The required answer language is the same language as the question. "
            "Write the entire answer in that language only. "
            "Do not answer in any other language."
        )

    return (
        f"{BASE_SYSTEM_PROMPT} {lang_instruction} "
        "If the provided context is in a different language than the question, translate the relevant context into the required answer language without adding new information. "
        "If you accidentally start writing in the wrong language, stop and rewrite the full answer in the required answer language. "
        f"If the answer is not explicitly present in the context, say exactly: \"{refusal}\""
    )


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    context = "\n\n".join(
        [
            f"[Source: {c.get('source')} - Page {c.get('page')}]\n{c.get('text')}"
            for c in chunks
        ]
    )

    answer_lang = _detect_language_hint(question)
    answer_lang_line = (
        f"Answer language: {answer_lang}." if answer_lang else "Answer language: same as the question."
    )

    user_prompt = f"""{answer_lang_line}

Context:
{context}

Question:
{question}
"""

    return [
        {"role": "system", "content": build_system_prompt(question)},
        {"role": "user", "content": user_prompt},
    ]


def load_pdf(path: str):
    reader = PdfReader(path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({
            "text": text.strip(),
            "metadata": {
                "source": Path(path).name,
                "page": i + 1,
            },
        })

    return pages


def load_text_file(path: str):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return [
        {
            "text": text.strip(),
            "metadata": {
                "source": Path(path).name,
                "page": 1,
            },
        }
    ]


def load_sources_from_dir(dir_path: str):
    dir_path = Path(dir_path)

    input_paths = [
        *dir_path.glob("*.pdf"),
        *dir_path.glob("*.txt"),
        *dir_path.glob("*.md"),
    ]
    input_paths = sorted(input_paths, key=lambda p: p.name.lower())

    all_pages = []
    for file_path in input_paths:
        if file_path.suffix.lower() == ".pdf":
            all_pages.extend(load_pdf(str(file_path)))
        else:
            all_pages.extend(load_text_file(str(file_path)))

    return all_pages


def load_sources_from_dirs(*, pdf_dir: str, text_dir: str):
    pdf_dir_path = Path(pdf_dir)
    text_dir_path = Path(text_dir)

    input_paths = []
    if pdf_dir_path.exists():
        input_paths.extend(list(pdf_dir_path.glob("*.pdf")))
    if text_dir_path.exists():
        input_paths.extend(list(text_dir_path.glob("*.txt")))
        input_paths.extend(list(text_dir_path.glob("*.md")))

    input_paths = sorted(input_paths, key=lambda p: p.name.lower())

    all_pages = []
    for file_path in input_paths:
        if file_path.suffix.lower() == ".pdf":
            all_pages.extend(load_pdf(str(file_path)))
        else:
            all_pages.extend(load_text_file(str(file_path)))

    return all_pages


def split_into_chunks(text, chunk_size=800, overlap=120):
    chunks = []
    start = 0
    length = len(text)

    if overlap >= chunk_size:
        overlap = max(0, chunk_size - 1)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end]

        if end < length:
            last_period = chunk.rfind(".")
            if last_period != -1 and last_period > chunk_size * 0.6:
                end = start + last_period + 1
                chunk = text[start:end]

        chunks.append(chunk.strip())

        if end >= length:
            break

        start = max(0, end - overlap)

    return chunks


def chunk_pages(pages, chunk_size=800, overlap=120):
    all_chunks = []

    for page in pages:
        splits = split_into_chunks(page["text"], chunk_size, overlap)
        for i, chunk in enumerate(splits):
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    **page["metadata"],
                    "chunk_id": f"{page['metadata']['source']}_p{page['metadata']['page']}_c{i}",
                },
            })

    return all_chunks


import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "vectorstore/chroma"
MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "lecture_chunks")
VECTORSTORE_DIR = Path(DB_DIR)


def reset_vectorstore(collection_name: str = COLLECTION_NAME):
    try:
        client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass
    except Exception:
        pass

    if VECTORSTORE_DIR.exists():
        shutil.rmtree(VECTORSTORE_DIR, ignore_errors=True)

_model = None
_model_name = None


def _get_model() -> SentenceTransformer:
    global _model, _model_name

    if _model is None or _model_name != MODEL_NAME:
        _model = SentenceTransformer(MODEL_NAME)
        _model_name = MODEL_NAME

    return _model


def _get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def retrieve(query: str, top_k: int = 5):
    model = _get_model()
    collection = _get_collection()

    if top_k <= 0:
        return []

    query_embedding = model.encode([query]).tolist()[0]

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
    except TypeError:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )
    except Exception:
        return []

    chunks = []
    for chunk_id, text, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results.get("distances", [[None]])[0],
    ):
        similarity = None if dist is None else (1.0 - float(dist))
        chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "source": meta.get("source"),
            "page": meta.get("page"),
            "distance": dist,
            "score": similarity,
        })

    return chunks


def _upsert_to_chroma(collection, *, ids, texts, metadatas, embeddings):
    if hasattr(collection, "upsert"):
        collection.upsert(
            documents=texts,
            metadatas=metadatas,
            ids=ids,
            embeddings=embeddings,
        )
        return "upsert"

    try:
        collection.delete(ids=ids)
    except Exception:
        pass

    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids,
        embeddings=embeddings,
    )
    return "delete_add"


def embed_chunks(chunks, collection_name: str = COLLECTION_NAME):
    if not chunks:
        return {
            "collection": collection_name,
            "chunks_indexed": 0,
            "index_mode": "noop",
        }

    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(name=collection_name)

    model = SentenceTransformer(MODEL_NAME)

    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    ids = [c["metadata"]["chunk_id"] for c in chunks]

    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    mode = _upsert_to_chroma(
        collection,
        ids=ids,
        texts=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return {
        "collection": collection_name,
        "chunks_indexed": len(ids),
        "index_mode": mode,
    }


def ingest_sources(*, pdf_dir: str, text_dir: str):
    pages = load_sources_from_dirs(pdf_dir=pdf_dir, text_dir=text_dir)
    if not pages:
        raise RuntimeError(f"No files found under: {pdf_dir} and {text_dir}")

    chunks = chunk_pages(pages)
    if not chunks:
        raise RuntimeError("No chunks were produced; check extraction and chunking.")

    stats = embed_chunks(chunks)
    return {
        "pdf_dir": pdf_dir,
        "text_dir": text_dir,
        "pages_loaded": len(pages),
        "chunks_created": len(chunks),
        **stats,
    }


def ingest_all_pdfs(pdf_dir: str):
    pages = load_sources_from_dir(pdf_dir)
    if not pages:
        raise RuntimeError(f"No files found under: {pdf_dir}")

    chunks = chunk_pages(pages)
    if not chunks:
        raise RuntimeError("No chunks were produced; check extraction and chunking.")

    stats = embed_chunks(chunks)
    return {
        "pdf_dir": pdf_dir,
        "pages_loaded": len(pages),
        "chunks_created": len(chunks),
        **stats,
    }


def format_citations(chunks: list[dict]) -> list[str]:
    seen = set()
    citations = []

    for c in chunks:
        key = (c.get("source"), c.get("page"))
        if key in seen:
            continue
        seen.add(key)
        citations.append(f"{key[0]} (Page {key[1]})")

    return citations


def build_sources_block(chunks: list[dict], include_header_if_empty: bool = False) -> str:
    citations = format_citations(chunks)
    if not citations:
        return "🔍 Sources:" if include_header_if_empty else ""

    lines = ["🔍 Sources:"]
    lines.extend([f"{i}. {item}" for i, item in enumerate(citations, start=1)])
    return "\n".join(lines)


def print_retrieved_chunks(chunks: list[dict], *, max_chars: int = 350):
    if not chunks:
        print("\n(No retrieved chunks)")
        return

    print("\n📚 Retrieved chunks:")
    for i, c in enumerate(chunks, start=1):
        source = c.get("source")
        page = c.get("page")
        chunk_id = c.get("chunk_id")
        dist = c.get("distance")
        score = c.get("score")

        text = (c.get("text") or "").strip().replace("\n", " ")
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "…"

        header = f"{i}. {source} (Page {page})"
        details = f"chunk_id={chunk_id}"
        if dist is not None:
            details += f", distance={dist}"
        if score is not None:
            details += f", score={score}"

        print(header)
        print(details)
        print(text)


def main():
    parser = argparse.ArgumentParser(description="Lecture-Saver 3000")
    parser.add_argument(
        "--pdf-dir",
        default=str(Path("data/raw/pdfs")),
        help="Directory containing lecture PDFs and/or text files",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest all files and build/update the vector index",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (recommended 3-5)",
    )
    parser.add_argument(
        "--show-retrieved",
        action="store_true",
        help="Print retrieved chunks (debugging)",
    )
    args = parser.parse_args()

    print("🎓 Lecture-Saver 3000")

    if args.ingest:
        stats = ingest_all_pdfs(args.pdf_dir)
        print("\n✅ Ingestion complete")
        print(f"- PDF dir: {stats['pdf_dir']}")
        print(f"- Pages loaded: {stats['pages_loaded']}")
        print(f"- Chunks created: {stats['chunks_created']}")
        print(f"- Chunks indexed: {stats['chunks_indexed']}")
        print(f"- Collection: {stats['collection']}")
        return

    while True:
        question = input("\nAsk a question (or type 'exit'): ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q", ":q"}:
            return

        chunks = retrieve(question, top_k=args.top_k)
        if args.show_retrieved:
            print_retrieved_chunks(chunks)

        messages = build_messages(question, chunks)
        answer = generate_answer(messages)

        if is_unknown_answer(answer):
            sources_block = build_sources_block([], include_header_if_empty=True)
            print("\n✅ Answer:\n", f"{answer}\n\n{sources_block}")
            continue

        sources_block = build_sources_block(chunks)
        if sources_block:
            print("\n✅ Answer:\n", f"{answer}\n\n{sources_block}")
        else:
            print("\n✅ Answer:\n", answer)


if __name__ == "__main__":
    main()