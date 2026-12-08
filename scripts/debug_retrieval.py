"""Inspect indexed chunks returned by the retrieval pipeline without generating answers.

Usage:
    python scripts/debug_retrieval.py --repo-id owner/repository \
        --question "Where is the WebSocket provider configured?" \
        --mode hybrid+rerank+graph \
        --expect "WebsocketProvider,MonacoBinding,new Y.Doc"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

RETRIEVAL_MODES: dict[str, dict[str, bool]] = {
    "vector": {
        "vector": True,
        "bm25": False,
        "hybrid": False,
        "rerank": False,
        "graph_expansion": False,
    },
    "hybrid": {
        "vector": True,
        "bm25": True,
        "hybrid": True,
        "rerank": False,
        "graph_expansion": False,
    },
    "hybrid+rerank": {
        "vector": True,
        "bm25": True,
        "hybrid": True,
        "rerank": True,
        "graph_expansion": False,
    },
    "hybrid+rerank+graph": {
        "vector": True,
        "bm25": True,
        "hybrid": True,
        "rerank": True,
        "graph_expansion": True,
    },
}


def _indexed_collections(repo_id: str, index_dir: Path, embedding_model: str) -> list[Any]:
    import chromadb

    client = chromadb.PersistentClient(path=str(index_dir))
    collections = []
    for collection in client.list_collections():
        metadata = collection.metadata or {}
        if (
            metadata.get("repo") == repo_id
            and metadata.get("embedding_model") == embedding_model
        ):
            collections.append(collection)
    if not collections:
        raise ValueError(
            f"No indexed collections found for repo-id {repo_id!r} "
            f"using embedding model {embedding_model!r} in {index_dir}"
        )
    return sorted(
        collections,
        key=lambda collection: (
            str((collection.metadata or {}).get("commit", "")),
            str((collection.metadata or {}).get("chunker", "")),
        ),
    )


def _run_mode(
    *,
    repo_id: str,
    question: str,
    mode: str,
    settings: Any,
    embedder: Any,
    collections: list[Any],
    top_k: int,
) -> list[tuple[str, str, list[dict[str, Any]]]]:
    import chromadb

    from indexing.store import VectorStore
    from retrieval.bm25 import BM25Index
    from retrieval.pipeline import RetrievalPipeline
    from retrieval.rerank import Reranker

    flags = RETRIEVAL_MODES[mode]
    results = []
    client = chromadb.PersistentClient(path=str(settings.index_dir))
    for collection_summary in collections:
        metadata = collection_summary.metadata or {}
        commit = metadata.get("commit")
        chunker = metadata.get("chunker")
        if not isinstance(commit, str) or not isinstance(chunker, str):
            raise ValueError(
                f"Collection {collection_summary.name!r} is missing commit or chunker metadata"
            )

        store = VectorStore(
            settings.index_dir,
            repo_id,
            commit,
            chunker,
            settings.embedding_model,
        )
        chunk_collection = client.get_collection(collection_summary.name)

        def load_chunk(chunk_id: str) -> dict[str, Any] | None:
            result = chunk_collection.get(
                ids=[chunk_id],
                include=["metadatas", "documents"],
            )
            if not result.get("ids"):
                return None
            return {
                "id": chunk_id,
                "document": (result.get("documents") or [""])[0] or "",
                "metadata": (result.get("metadatas") or [{}])[0] or {},
            }

        bm25_index = (
            BM25Index(settings.index_dir, repo_id, commit, chunker).load()
            if flags["bm25"]
            else None
        )
        reranker = Reranker(settings=settings) if flags["rerank"] else None
        pipeline = RetrievalPipeline(
            vector_store=store,
            embedder=embedder,
            bm25_index=bm25_index,
            reranker=reranker,
            chunk_loader=load_chunk,
            **flags,
        )
        chunks = pipeline.retrieve(question, top_k)
        results.append((commit, chunker, chunks))
    return results


def _expected_terms(value: list[str] | None) -> list[str]:
    return [
        term.strip()
        for item in value or []
        for term in item.split(",")
        if term.strip()
    ]


def _print_chunks(
    mode: str,
    results: list[tuple[str, str, list[dict[str, Any]]]],
    expected: list[str],
) -> None:
    print(f"\nDetailed results for mode: {mode}")
    all_text = []
    for commit, chunker, chunks in results:
        print(f"\nIndex: commit={commit} chunker={chunker}")
        for rank, chunk in enumerate(chunks, start=1):
            metadata = chunk.get("metadata") or {}
            text = str(chunk.get("document") or "")
            all_text.append(text)
            first_lines = "\n".join(text.splitlines()[:3])
            print(
                f"rank={rank} file={metadata.get('file_path', '<unknown>')} "
                f"lines={metadata.get('start_line', '?')}-{metadata.get('end_line', '?')}"
            )
            print(first_lines)
    combined_text = "\n".join(all_text)
    print("\nExpected strings:")
    for term in expected:
        status = "FOUND" if term in combined_text else "MISSING"
        print(f"{status}: {term}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect retrieval results without invoking an LLM."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Repository identifier used when indexing (for example owner/repository).",
    )
    parser.add_argument("--question", required=True, help="Question to retrieve chunks for.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=sorted(RETRIEVAL_MODES),
        help="Mode whose chunks and expected strings are printed in detail.",
    )
    parser.add_argument(
        "--expect",
        action="append",
        help="Expected string(s), comma-separated; may be supplied more than once.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Chunks per indexed collection.")
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")
    if not args.question.strip():
        parser.error("--question must not be blank")

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    sys.path.insert(1, str(project_root / "src"))

    from config import load_settings
    from indexing.embedder import Embedder

    settings = load_settings()
    collections = _indexed_collections(
        args.repo_id,
        settings.index_dir,
        settings.embedding_model,
    )
    embedder = Embedder(settings=settings)
    expected = _expected_terms(args.expect)

    results_by_mode = {}
    for mode in RETRIEVAL_MODES:
        results = _run_mode(
            repo_id=args.repo_id,
            question=args.question,
            mode=mode,
            settings=settings,
            embedder=embedder,
            collections=collections,
            top_k=args.top_k,
        )
        results_by_mode[mode] = results
        if mode == args.mode:
            _print_chunks(mode, results, expected)

    print("\nRetrieval summary")
    print("| Mode | Chunks |")
    print("|---|---:|")
    for mode, results in results_by_mode.items():
        count = sum(len(chunks) for _commit, _chunker, chunks in results)
        print(f"| {mode} | {count} |")


if __name__ == "__main__":
    main()
