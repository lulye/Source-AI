"""Track which files have been indexed, so we can decide if a re-index is needed.

Manifest format (data/manifest.json):
    {
      "doc1.pdf": {"mtime": 1731000000, "size": 102400},
      "subdir/doc2.docx": {"mtime": 1731000123, "size": 80000}
    }
"""
import json
from pathlib import Path
from typing import Dict, Optional, Set


def current_state(documents_dir: Path, supported_exts: Set[str]) -> Dict[str, Dict[str, int]]:
    """Build a {relative_path: {mtime, size}} map for every supported file."""
    state: Dict[str, Dict[str, int]] = {}
    if not documents_dir.exists():
        return state
    for fp in sorted(documents_dir.rglob("*")):
        if fp.is_file() and fp.suffix.lower() in supported_exts:
            stat = fp.stat()
            rel = str(fp.relative_to(documents_dir))
            state[rel] = {"mtime": int(stat.st_mtime), "size": stat.st_size}
    return state


def load_manifest(path: Path) -> Optional[Dict[str, Dict[str, int]]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_manifest(path: Path, state: Dict[str, Dict[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)


def needs_reindex(
    documents_dir: Path,
    manifest_path: Path,
    supported_exts: Set[str],
) -> bool:
    """True if the documents folder differs from what was last indexed."""
    current = current_state(documents_dir, supported_exts)
    if not current:
        return False  # no files at all -> nothing to index
    saved = load_manifest(manifest_path)
    if saved is None:
        return True  # files exist but no manifest -> first index
    return current != saved