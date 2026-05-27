"""Ingest everything in `documents/` into the vector store + BM25 index.

Enriched with 6 Custom Scalar Research Metadata Signals.
"""
import uuid
import argparse

from src.config import config
from src.document_loader import load_documents_from_directory, SUPPORTED_EXTENSIONS
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.bm25_store import BM25Store
from src.manifest import current_state, save_manifest
from src.enrichment import MetadataEnricher


def ingest(reset: bool = True, log=print, embed_device: str = None) -> int:
    """Returns the number of chunks indexed."""
    embed_device = embed_device or config.INGEST_EMBED_DEVICE

    log("=" * 60)
    log("Metadata-Aware RAG Ingestion Layer")
    log("=" * 60)

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    config.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Parse + chunk
    log(f"\n[1/5] Loading documents from `{config.DOCUMENTS_DIR}` ...")
    raw_chunks = load_documents_from_directory(
        config.DOCUMENTS_DIR,
        max_chars=config.CHUNK_MAX_CHARS,
        new_after=config.CHUNK_NEW_AFTER,
        overlap=config.CHUNK_OVERLAP,
        combine_under=config.COMBINE_UNDER_N_CHARS,
        log=log,
    )
    if not raw_chunks:
        log("No content found. Drop files into the documents/ folder and re-run.")
        return 0

    # Execute Metadata Enrichment Layer
    log(f"\n[*] Enriching {len(raw_chunks)} chunks with statistical & layout metadata signals...")
    enricher = MetadataEnricher(raw_chunks)
    chunks = enricher.enrich_all()
    log(f"Total chunks successfully enriched: {len(chunks)}")

    ids = [str(uuid.uuid4()) for _ in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    # 2. Embed (GPU preferred)
    log(f"\n[2/5] Embedding with {config.EMBEDDING_MODEL} (device={embed_device}) ...")
    embedder = Embedder(config.EMBEDDING_MODEL, device=embed_device)
    embeddings = embedder.embed_documents(texts)
    log(f"Embedded {len(embeddings)} chunks on {embedder.device}")

    # 3. Vector store
    log(f"\n[3/5] Building metadata-aware vector store at {config.CHROMA_DIR} ...")
    vs = VectorStore(config.CHROMA_DIR, config.COLLECTION_NAME)
    if reset:
        vs.reset()
    vs.add(ids, texts, embeddings, metadatas)
    log(f"Vector store size: {vs.count()}")

    # 4. BM25
    log(f"\n[4/5] Building BM25 index at {config.BM25_PATH} ...")
    bm25 = BM25Store()
    bm25.build(ids, texts, metadatas)
    bm25.save(config.BM25_PATH)
    log(f"BM25 index size: {len(bm25)}")

    # 5. Manifest -> next launch will skip re-indexing if nothing changed
    log(f"\n[5/5] Saving manifest at {config.MANIFEST_PATH} ...")
    state = current_state(config.DOCUMENTS_DIR, SUPPORTED_EXTENSIONS)
    save_manifest(config.MANIFEST_PATH, state)
    log(f"Tracked {len(state)} files")

    log("\n[OK] Ingestion complete.")
    return len(chunks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--no-reset",
        action="store_true",
        help="Append to the existing index instead of rebuilding from scratch.",
    )
    ap.add_argument(
        "--device",
        default=None,
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device for the embedding model. Default: from config (auto).",
    )
    args = ap.parse_args()
    ingest(reset=not args.no_reset, embed_device=args.device)