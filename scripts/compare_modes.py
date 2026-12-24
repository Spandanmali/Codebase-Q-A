"""Compare retrieval modes against known targets in existing repository indexes."""

from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime, timezone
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
}

QUESTIONS: list[dict[str, str | int]] = [
    {
        "number": 1,
        "repo_id": "psf/requests",
        "question": "Where are HTTP redirects handled in this project, and which function follows them?",
        "expected_file": "src/requests/sessions.py",
        "expected_text": "def resolve_redirects",
    },
    {
        "number": 2,
        "repo_id": "psf/requests",
        "question": "How does this project handle cookies?",
        "expected_file": "src/requests/cookies.py",
        "expected_text": "def merge_cookies",
    },
    {
        "number": 3,
        "repo_id": "psf/requests",
        "question": "How does this project implement HTTP basic authentication?",
        "expected_file": "src/requests/auth.py",
        "expected_text": "class HTTPBasicAuth",
    },
    {
        "number": 4,
        "repo_id": "psf/requests",
        "question": "Which Python versions does this project support?",
        "expected_file": "pyproject.toml",
        "expected_text": "requires-python",
    },
    {
        "number": 5,
        "repo_id": "psf/requests",
        "question": "What does the publish workflow do?",
        "expected_file": ".github/workflows/publish.yml",
        "expected_text": "pypi",
    },
    {
        "number": 6,
        "repo_id": "psf/requests",
        "question": "What exceptions are raised when a request times out?",
        "expected_file": "src/requests/exceptions.py",
        "expected_text": "class Timeout",
    },
    {
        "number": 7,
        "repo_id": "psf/requests",
        "question": "Where is the Session class defined, and what does it do?",
        "expected_file": "src/requests/sessions.py",
        "expected_text": "class Session",
    },
    {
        "number": 8,
        "repo_id": "Spandanmali/DevRoom",
        "question": "Where is the Monaco editor connected to the Yjs document?",
        "expected_file": "client/src/components/Editor.jsx",
        "expected_text": "MonacoBinding",
    },
    {
        "number": 9,
        "repo_id": "Spandanmali/DevRoom",
        "question": "How is a new room created, on the server side?",
        "expected_file": "server/routes/rooms.js",
        "expected_text": "router.post",
    },
    {
        "number": 10,
        "repo_id": "Spandanmali/DevRoom",
        "question": "Which library keeps the code editor in sync between users in real time, and where is it set up?",
        "expected_file": "client/src/components/Editor.jsx",
        "expected_text": "WebsocketProvider",
    },
]


def _indexed_collection(
    client: Any, repo_id: str, embedding_model: str
) -> Any:
    matches = []
    for collection_summary in client.list_collections():
        metadata = collection_summary.metadata or {}
        if (
            metadata.get("repo") == repo_id
            and metadata.get("embedding_model") == embedding_model
            and collection_summary.count() > 0
        ):
            matches.append(client.get_collection(collection_summary.name))

    if not matches:
        raise ValueError(
            f"No non-empty indexed collection found for {repo_id!r} "
            f"using embedding model {embedding_model!r}"
        )
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one non-empty indexed collection for {repo_id!r}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _chunk_loader(collection: Any):
    cache: dict[str, dict[str, Any] | None] = {}

    def load_chunk(chunk_id: str) -> dict[str, Any] | None:
        if chunk_id in cache:
            return cache[chunk_id]
        result = collection.get(
            ids=[chunk_id],
            include=["metadatas", "documents"],
        )
        if not result.get("ids"):
            cache[chunk_id] = None
            return None
        chunk = {
            "id": chunk_id,
            "document": (result.get("documents") or [""])[0] or "",
            "metadata": (result.get("metadatas") or [{}])[0] or {},
        }
        cache[chunk_id] = chunk
        return chunk

    return load_chunk


def _target_text_is_indexed(collection: Any, expected_text: str) -> bool:
    indexed = collection.get(include=["documents"])
    return any(
        expected_text in (document or "")
        for document in (indexed.get("documents") or [])
    )


def _first_hit(
    chunks: list[dict[str, Any]], expected_file: str, expected_text: str
) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata") or {}
        if (
            metadata.get("file_path") == expected_file
            and expected_text in str(chunk.get("document") or "")
        ):
            return rank
    return None


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    sys.path.insert(1, str(project_root / "src"))

    import chromadb

    from config import load_settings
    from indexing.embedder import Embedder
    from indexing.store import VectorStore
    from retrieval.bm25 import BM25Index
    from retrieval.pipeline import RetrievalPipeline
    from retrieval.rerank import Reranker

    settings = load_settings()
    client = chromadb.PersistentClient(path=str(settings.index_dir))
    repositories = sorted({str(item["repo_id"]) for item in QUESTIONS})
    indexed = {
        repo_id: _indexed_collection(client, repo_id, settings.embedding_model)
        for repo_id in repositories
    }
    embedder = Embedder(settings=settings)

    collection_metadata: dict[str, dict[str, str]] = {}
    collections_by_repo: dict[str, Any] = {}
    bm25_by_repo: dict[str, BM25Index] = {}
    stores_by_repo: dict[str, VectorStore] = {}
    for repo_id, collection in indexed.items():
        metadata = collection.metadata or {}
        commit = metadata.get("commit")
        chunker = metadata.get("chunker")
        if not isinstance(commit, str) or not isinstance(chunker, str):
            raise ValueError(
                f"Collection {collection.name!r} is missing commit or chunker metadata"
            )
        collection_metadata[repo_id] = {"commit": commit, "chunker": chunker}
        collections_by_repo[repo_id] = collection
        stores_by_repo[repo_id] = VectorStore(
            settings.index_dir,
            repo_id,
            commit,
            chunker,
            settings.embedding_model,
        )
        bm25_by_repo[repo_id] = BM25Index(
            settings.index_dir, repo_id, commit, chunker
        ).load()

    target_is_indexed = {
        int(item["number"]): _target_text_is_indexed(
            collections_by_repo[str(item["repo_id"])], str(item["expected_text"])
        )
        for item in QUESTIONS
    }

    result_rows: list[dict[str, Any]] = []
    for item in QUESTIONS:
        number = int(item["number"])
        repo_id = str(item["repo_id"])
        question = str(item["question"])
        expected_file = str(item["expected_file"])
        expected_text = str(item["expected_text"])
        collection = collections_by_repo[repo_id]

        per_mode: dict[str, dict[str, Any]] = {}
        for mode, flags in RETRIEVAL_MODES.items():
            reranker = Reranker(settings=settings) if flags["rerank"] else None
            pipeline = RetrievalPipeline(
                vector_store=stores_by_repo[repo_id],
                embedder=embedder,
                bm25_index=bm25_by_repo[repo_id] if flags["bm25"] else None,
                reranker=reranker,
                chunk_loader=_chunk_loader(collection),
                settings=settings,
                **flags,
            )
            chunks = pipeline.retrieve(question, settings.retrieval_top_k)
            rank = _first_hit(chunks, expected_file, expected_text)
            if not target_is_indexed[number]:
                status = "TARGET NOT IN INDEX"
            else:
                status = "HIT" if rank is not None else "MISS"
            per_mode[mode] = {"status": status, "rank": rank}

        result_rows.append(
            {
                "number": number,
                "repo_id": repo_id,
                "question": question,
                "expected_file": expected_file,
                "expected_text": expected_text,
                "target_text_in_index": target_is_indexed[number],
                "modes": per_mode,
            }
        )

    summaries: dict[str, dict[str, Any]] = {}
    for mode in RETRIEVAL_MODES:
        hit_ranks = [
            row["modes"][mode]["rank"]
            for row in result_rows
            if row["modes"][mode]["status"] == "HIT"
        ]
        summaries[mode] = {
            "hits": len(hit_ranks),
            "total": len(QUESTIONS),
            "average_rank_of_hits": (
                statistics.mean(hit_ranks) if hit_ranks else None
            ),
        }

    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        "settings": {
            "index_dir": str(settings.index_dir),
            "embedding_model": settings.embedding_model,
            "retrieval_top_k": settings.retrieval_top_k,
            "retrieval_candidates": settings.retrieval_candidates,
            "rerank_pool": settings.rerank_pool,
            "reranker_model": settings.reranker_model,
            "reranker_score_threshold": settings.reranker_score_threshold,
            "hybrid_vector_weight": settings.hybrid_vector_weight,
            "hybrid_bm25_weight": settings.hybrid_bm25_weight,
        },
        "commits": collection_metadata,
        "modes": RETRIEVAL_MODES,
        "results": result_rows,
        "summary": summaries,
    }

    output_path = project_root / "results" / "compare_modes.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("| Question | Mode | Result | Rank |")
    print("|---:|---|---|---:|")
    for row in result_rows:
        for mode in RETRIEVAL_MODES:
            result = row["modes"][mode]
            rank = result["rank"] if result["rank"] is not None else "-"
            print(f"| {row['number']} | {mode} | {result['status']} | {rank} |")

    print("\nSummary")
    print("| Mode | Hits / 10 | Average rank of hits |")
    print("|---|---:|---:|")
    for mode, summary in summaries.items():
        average = summary["average_rank_of_hits"]
        average_text = f"{average:.2f}" if average is not None else "N/A"
        print(
            f"| {mode} | {summary['hits']} / {summary['total']} | "
            f"{average_text} |"
        )
    print(f"\nSaved report: {output_path}")


if __name__ == "__main__":
    main()
