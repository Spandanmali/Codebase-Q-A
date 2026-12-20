"""Read-only inventory and chunk search for the local Chroma/BM25 index.

Usage:
    python scripts/inspect_index.py
    python scripts/inspect_index.py --find sessions.py
    python scripts/inspect_index.py --contains "def resolve_redirects"
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any


def _collections(index_dir: Path) -> list[Any]:
    import chromadb

    client = chromadb.PersistentClient(path=str(index_dir))
    collections = [
        collection
        for collection in client.list_collections()
        if collection.count() > 0
    ]
    return sorted(
        collections,
        key=lambda collection: (
            str((collection.metadata or {}).get("repo", "")),
            str((collection.metadata or {}).get("commit", "")),
            str((collection.metadata or {}).get("chunker", "")),
            collection.name,
        ),
    )


def _read_chunks(collection: Any) -> list[dict[str, Any]]:
    result = collection.get(include=["documents", "metadatas"])
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    return [
        {
            "id": chunk_id,
            "document": documents[index] or "",
            "metadata": metadatas[index] or {},
        }
        for index, chunk_id in enumerate(ids)
    ]


def _print_inventory(collections: list[Any]) -> list[tuple[Any, list[dict[str, Any]]]]:
    indexed = []
    for collection in collections:
        metadata = collection.metadata or {}
        chunks = _read_chunks(collection)
        indexed.append((collection, chunks))
        counts = Counter(
            str(chunk["metadata"].get("file_path", "<unknown>"))
            for chunk in chunks
        )
        print(
            f"repository={metadata.get('repo', '<unknown>')} "
            f"commit={metadata.get('commit', '<unknown>')} "
            f"chunker={metadata.get('chunker', '<unknown>')} "
            f"chunks={len(chunks)}"
        )
        print("  top_files:")
        for file_path, count in counts.most_common(15):
            print(f"    {count:>5}  {file_path}")
    return indexed


def _print_matches(
    indexed: list[tuple[Any, list[dict[str, Any]]]],
    *,
    find_text: str | None,
    contains_text: str | None,
) -> None:
    for collection, chunks in indexed:
        collection_metadata = collection.metadata or {}
        for chunk in chunks:
            metadata = chunk["metadata"]
            file_path = str(metadata.get("file_path", "<unknown>"))
            if find_text is not None and find_text.casefold() in file_path.casefold():
                print(
                    "PATH_MATCH "
                    f"repository={collection_metadata.get('repo', '<unknown>')} "
                    f"commit={collection_metadata.get('commit', '<unknown>')} "
                    f"chunker={collection_metadata.get('chunker', '<unknown>')} "
                    f"path={file_path} "
                    f"lines={metadata.get('start_line', '?')}-{metadata.get('end_line', '?')}"
                )
            document = str(chunk["document"])
            if contains_text is not None and contains_text.casefold() in document.casefold():
                print(
                    "BODY_MATCH "
                    f"repository={collection_metadata.get('repo', '<unknown>')} "
                    f"commit={collection_metadata.get('commit', '<unknown>')} "
                    f"chunker={collection_metadata.get('chunker', '<unknown>')} "
                    f"path={file_path} "
                    f"lines={metadata.get('start_line', '?')}-{metadata.get('end_line', '?')}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only inventory and search of indexed repository chunks."
    )
    parser.add_argument("--find", help="List chunks whose file path contains this text.")
    parser.add_argument("--contains", help="List chunks whose body contains this text.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from config import load_settings

    collections = _collections(load_settings().index_dir)
    if not collections:
        raise SystemExit("No Chroma collections found.")
    indexed = _print_inventory(collections)
    if args.find is not None or args.contains is not None:
        _print_matches(indexed, find_text=args.find, contains_text=args.contains)


if __name__ == "__main__":
    main()
