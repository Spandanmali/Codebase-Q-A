"""Delete all persisted indexes for one repository after explicit confirmation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _repository_collections(index_dir: Path, repo: str) -> list[Any]:
    import chromadb

    client = chromadb.PersistentClient(path=str(index_dir))
    collections = [
        collection
        for collection in client.list_collections()
        if (collection.metadata or {}).get("repo") == repo
    ]
    return sorted(collections, key=lambda collection: collection.name)


def _repository_bm25_files(index_dir: Path, repo: str) -> list[Path]:
    files = []
    for path in sorted(index_dir.glob("bm25-*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"Warning: cannot identify repository in {path.name}: {error}")
            continue
        if isinstance(payload, dict) and payload.get("repo") == repo:
            files.append(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete all Chroma collections and BM25 indexes for one repository."
    )
    parser.add_argument("--repo", required=True, help="Repository identifier, e.g. psf/requests.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from config import load_settings

    index_dir = load_settings().index_dir
    collections = _repository_collections(index_dir, args.repo)
    bm25_files = _repository_bm25_files(index_dir, args.repo)
    if not collections and not bm25_files:
        print(f"No indexes found for {args.repo}.")
        return

    print(f"Repository: {args.repo}")
    print("Chroma collections to delete:")
    for collection in collections:
        metadata = collection.metadata or {}
        print(
            f"  {collection.name} "
            f"(commit={metadata.get('commit', '<unknown>')}, "
            f"chunker={metadata.get('chunker', '<unknown>')})"
        )
    print("BM25 files to delete:")
    for path in bm25_files:
        print(f"  {path}")

    confirmation = input("Delete these indexes? [y/N] ").strip().casefold()
    if confirmation not in {"y", "yes"}:
        print("Deletion cancelled.")
        return

    import chromadb

    client = chromadb.PersistentClient(path=str(index_dir))
    for collection in collections:
        client.delete_collection(collection.name)
    for path in bm25_files:
        path.unlink()
    print(f"Deleted {len(collections)} collection(s) and {len(bm25_files)} BM25 file(s).")


if __name__ == "__main__":
    main()
