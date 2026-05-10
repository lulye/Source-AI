"""Document loading + structure-aware chunking.

Pipeline:
    raw file --(Unstructured.partition)--> elements with structural metadata
    elements --(chunk_by_title)--> size-bounded chunks that respect section boundaries
    chunks --(this module)--> {text, metadata} dicts ready for embedding & BM25
"""
from pathlib import Path
from typing import List, Dict, Any

from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title


SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".txt", ".md",
    ".html", ".htm", ".pptx", ".ppt",
    ".xlsx", ".xls", ".csv", ".eml", ".rtf",
}


def _serializable(value: Any) -> Any:
    """Make sure a metadata value is something ChromaDB accepts (str/int/float/bool)."""
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        # e.g. page_number can sometimes be a list of ints
        return ", ".join(str(v) for v in value)
    return str(value)


def load_and_chunk(
    file_path: Path,
    max_chars: int = 1200,
    new_after: int = 1000,
    overlap: int = 150,
    combine_under: int = 200,
) -> List[Dict[str, Any]]:
    """Parse a single file and return a list of {text, metadata} chunks."""
    elements = partition(filename=str(file_path))

    chunks = chunk_by_title(
        elements,
        max_characters=max_chars,
        new_after_n_chars=new_after,
        overlap=overlap,
        combine_text_under_n_chars=combine_under,
    )

    results: List[Dict[str, Any]] = []
    for i, ch in enumerate(chunks):
        text = str(ch).strip()
        if not text:
            continue

        raw_meta = ch.metadata.to_dict() if hasattr(ch, "metadata") else {}

        metadata = {
            "source": file_path.name,
            "chunk_index": i,
            "page_number": _serializable(raw_meta.get("page_number")),
            "filetype": file_path.suffix.lower().lstrip("."),
        }
        # drop Nones because ChromaDB rejects them
        metadata = {k: v for k, v in metadata.items() if v is not None}

        results.append({"text": text, "metadata": metadata})

    return results


def load_documents_from_directory(
    directory: Path,
    max_chars: int = 1200,
    new_after: int = 1000,
    overlap: int = 150,
    combine_under: int = 200,
    log=print,
) -> List[Dict[str, Any]]:
    """Walk a directory, load + chunk every supported file."""
    all_chunks: List[Dict[str, Any]] = []
    files = [
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    log(f"Found {len(files)} supported file(s) in {directory}")

    for fp in files:
        try:
            log(f"  Parsing {fp.name} ...")
            chunks = load_and_chunk(
                fp,
                max_chars=max_chars,
                new_after=new_after,
                overlap=overlap,
                combine_under=combine_under,
            )
            all_chunks.extend(chunks)
            log(f"    -> {len(chunks)} chunks")
        except Exception as e:
            log(f"    ERROR ({type(e).__name__}): {e}")

    return all_chunks
