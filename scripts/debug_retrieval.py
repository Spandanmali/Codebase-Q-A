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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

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

TRACE_TARGET_FILE = "src/requests/sessions.py"
TRACE_TARGET_START_LINE = 186
TRACE_TARGET_END_LINE = 203


@dataclass
class _RetrievalTrace:
    retrieval_candidates: int
    rerank_pool: int
    vector_k: int | None = None
    vector_candidates: list[dict[str, Any]] = field(default_factory=list)
    bm25_k: int | None = None
    bm25_candidates: list[tuple[str, float]] = field(default_factory=list)
    fused_ids: list[str] = field(default_factory=list)
    reranker_top_n: int | None = None
    reranker_input: list[Any] = field(default_factory=list)
    reranked: list[tuple[Any, float]] = field(default_factory=list)


class _TracingVectorStore:
    def __init__(self, vector_store: Any, trace: _RetrievalTrace) -> None:
        self._vector_store = vector_store
        self._trace = trace

    def query(self, vector: list[float], k: int) -> list[dict[str, Any]]:
        self._trace.vector_k = k
        results = self._vector_store.query(vector, k)
        self._trace.vector_candidates = results
        return results


class _TracingBM25Index:
    def __init__(self, bm25_index: Any, trace: _RetrievalTrace) -> None:
        self._bm25_index = bm25_index
        self._trace = trace

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        self._trace.bm25_k = k
        results = self._bm25_index.search(query, k)
        self._trace.bm25_candidates = results
        return results


class _TracingReranker:
    def __init__(self, reranker: Any, trace: _RetrievalTrace) -> None:
        self._reranker = reranker
        self._trace = trace

    def rerank(self, query: str, chunks: list[Any], top_n: int) -> list[Any]:
        self._trace.reranker_top_n = top_n
        self._trace.reranker_input = list(chunks)
        self._trace.reranked = self._reranker.rerank_with_scores(
            query, chunks, top_n
        )
        return [chunk for chunk, _score in self._trace.reranked]


def _is_trace_target(value: Any, target_text: str) -> bool:
    text = ""
    if isinstance(value, dict):
        metadata = value.get("metadata") or {}
        text = str(value.get("document") or "")
    else:
        text = str(getattr(value, "text", "") or "")
    return bool(target_text) and target_text in text


def _rank_of_target(values: list[Any], target_text: str) -> int | None:
    return next(
        (
            rank
            for rank, value in enumerate(values, start=1)
            if _is_trace_target(value, target_text)
        ),
        None,
    )


def _print_stage_trace(
    trace: _RetrievalTrace,
    load_chunk: Any,
    *,
    commit: str,
    chunker: str,
    target_text: str,
    reranker_model: str,
) -> None:
    vector_rank = _rank_of_target(trace.vector_candidates, target_text)
    vector_target = next(
        (
            value
            for value in trace.vector_candidates
            if _is_trace_target(value, target_text)
        ),
        None,
    )
    vector_distance = (
        vector_target.get("distance")
        if isinstance(vector_target, dict)
        else None
    )
    bm25_rank = next(
        (
            rank
            for rank, (chunk_id, _score) in enumerate(
                trace.bm25_candidates, start=1
            )
            if _is_trace_target(load_chunk(chunk_id), target_text)
        ),
        None,
    )
    fused_rank = next(
        (
            rank
            for rank, chunk_id in enumerate(trace.fused_ids, start=1)
            if _is_trace_target(load_chunk(chunk_id), target_text)
        ),
        None,
    )
    reranker_input_rank = _rank_of_target(trace.reranker_input, target_text)
    reranked_target = next(
        (
            (rank, score)
            for rank, (chunk, score) in enumerate(trace.reranked, start=1)
            if _is_trace_target(chunk, target_text)
        ),
        None,
    )
    target_chunk = next(
        (
            chunk
            for chunk in trace.reranker_input
            if _is_trace_target(chunk, target_text)
        ),
        None,
    )
    if target_chunk is None:
        target_chunk = next(
            (
                chunk
                for chunk, _score in trace.reranked
                if _is_trace_target(chunk, target_text)
            ),
            None,
        )

    print("\nStage trace")
    print(f"Index: commit={commit} chunker={chunker}")
    print(
        "Effective settings: "
        f"RETRIEVAL_CANDIDATES={trace.retrieval_candidates}; "
        f"RERANK_POOL={trace.rerank_pool}"
    )
    print(
        "Code-path use: RETRIEVAL_CANDIDATES is passed to vector/BM25 "
        f"(k={trace.vector_k}/{trace.bm25_k}); RERANK_POOL is used as the "
        f"fusion cap and reranker top_n={trace.reranker_top_n}."
    )
    if vector_rank is None:
        print(
            "Vector candidates: target NOT PRESENT; "
            f"fetched {len(trace.vector_candidates)} "
            f"(requested k={trace.vector_k})."
        )
    else:
        print(
            f"Vector candidates: target PRESENT at rank {vector_rank}; "
            f"distance={vector_distance if vector_distance is not None else 'unknown'}; "
            f"fetched {len(trace.vector_candidates)} "
            f"(requested k={trace.vector_k})."
        )
    if bm25_rank is None:
        print(
            "BM25 candidates: target NOT PRESENT; "
            f"fetched {len(trace.bm25_candidates)} "
            f"(requested k={trace.bm25_k})."
        )
    else:
        print(
            f"BM25 candidates: target PRESENT at rank {bm25_rank}; "
            f"fetched {len(trace.bm25_candidates)} "
            f"(requested k={trace.bm25_k})."
        )
    if fused_rank is None:
        print(
            f"Fused list: target NOT PRESENT; contains {len(trace.fused_ids)} "
            f"IDs; {len(trace.reranker_input)} chunks went into the reranker "
            f"(RERANK_POOL config={trace.rerank_pool})."
        )
    else:
        print(
            f"Fused list: target PRESENT at rank {fused_rank} of "
            f"{len(trace.fused_ids)}; {len(trace.reranker_input)} chunks went "
            f"into the reranker (RERANK_POOL config={trace.rerank_pool})."
        )
    if reranker_input_rank is None:
        print("Reranker input: target NOT PRESENT; it was not scored.")
    elif reranked_target is None:
        print(
            f"Reranker input: target PRESENT at rank {reranker_input_rank}; "
            "it was not returned in the reranked list."
        )
    else:
        reranked_rank, score = reranked_target
        print(
            f"Reranked: target PRESENT at rank {reranked_rank}; "
            f"score={score:.6f}."
        )

    if target_chunk is not None:
        from chunking.context import build_embedding_text

        reranker_text = build_embedding_text(target_chunk)
        char_length = len(reranker_text)
        estimated_token_length = None
        max_input_length = None
        try:
            from retrieval.rerank import _load_model

            model = _load_model(reranker_model)
            max_input_length = getattr(model, "max_seq_length", None)
            tokenizer = getattr(model, "tokenizer", None)
            if tokenizer is not None:
                encoded = tokenizer.encode(reranker_text, add_special_tokens=True)
                estimated_token_length = len(encoded)
            if max_input_length is None and tokenizer is not None:
                candidate = getattr(tokenizer, "model_max_length", None)
                if candidate is not None and candidate < 10**9:
                    max_input_length = int(candidate)
            if max_input_length is None:
                config = getattr(model, "config", None)
                candidate = getattr(config, "max_position_embeddings", None)
                if candidate is not None:
                    max_input_length = int(candidate)
        except Exception:
            estimated_token_length = None
            max_input_length = None

        print(
            "Target chunk: "
            f"id={target_chunk.id} file={target_chunk.file_path} "
            f"lines={target_chunk.start_line}-{target_chunk.end_line}"
        )
        print(
            f"Reranker input text length: chars={char_length}; "
            f"estimated_tokens="
            f"{estimated_token_length if estimated_token_length is not None else 'unknown'}"
        )
        print(
            "Reranker maximum input length: "
            f"{max_input_length if max_input_length is not None else 'unknown'}"
        )
    else:
        print("Target chunk: NOT PRESENT")

    print("Final top 8 after reranking (rank, score, id, file, lines):")
    for rank, (chunk, score) in enumerate(trace.reranked[:8], start=1):
        print(
            f"rank={rank} score={score:.6f} id={chunk.id} file={chunk.file_path} "
            f"lines={chunk.start_line}-{chunk.end_line}"
        )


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
    trace_stages: bool = False,
    target_text: str = "def resolve_redirects",
) -> list[tuple[str, str, list[dict[str, Any]]]]:
    import chromadb

    from indexing.store import VectorStore
    from retrieval.bm25 import BM25Index
    import retrieval.pipeline as retrieval_pipeline_module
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
        trace = (
            _RetrievalTrace(
                retrieval_candidates=settings.retrieval_candidates,
                rerank_pool=settings.rerank_pool,
            )
            if trace_stages
            else None
        )
        chunk_cache: dict[str, dict[str, Any] | None] = {}

        def load_chunk(chunk_id: str) -> dict[str, Any] | None:
            if trace is not None and chunk_id in chunk_cache:
                return chunk_cache[chunk_id]
            result = chunk_collection.get(
                ids=[chunk_id],
                include=["metadatas", "documents"],
            )
            if not result.get("ids"):
                if trace is not None:
                    chunk_cache[chunk_id] = None
                return None
            chunk = {
                "id": chunk_id,
                "document": (result.get("documents") or [""])[0] or "",
                "metadata": (result.get("metadatas") or [{}])[0] or {},
            }
            if trace is not None:
                chunk_cache[chunk_id] = chunk
            return chunk

        bm25_index = (
            BM25Index(settings.index_dir, repo_id, commit, chunker).load()
            if flags["bm25"]
            else None
        )
        reranker = Reranker(settings=settings) if flags["rerank"] else None
        vector_store: Any = store
        if trace is not None:
            vector_store = _TracingVectorStore(store, trace)
            bm25_index = _TracingBM25Index(bm25_index, trace)
            reranker = _TracingReranker(reranker, trace)
        pipeline = RetrievalPipeline(
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
            reranker=reranker,
            chunk_loader=load_chunk,
            settings=settings,
            **flags,
        )
        if trace is None:
            chunks = pipeline.retrieve(question, top_k)
        else:
            original_rrf = retrieval_pipeline_module.rrf

            def traced_rrf(
                rankings: list[list[str]],
                k: int = 60,
                weights: list[float] | None = None,
            ) -> list[str]:
                trace.fused_ids = original_rrf(rankings, k, weights)
                return trace.fused_ids

            with patch.object(retrieval_pipeline_module, "rrf", traced_rrf):
                chunks = pipeline.retrieve(question, max(top_k, 10))
            _print_stage_trace(
                trace,
                load_chunk,
                commit=commit,
                chunker=chunker,
                target_text=target_text,
                reranker_model=settings.reranker_model,
            )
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
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print candidate, fusion, and reranker details for hybrid+rerank.",
    )
    parser.add_argument(
        "--target-text",
        default="def resolve_redirects",
        help="Text contained by the chunk to identify in trace output.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Chunks per indexed collection.")
    args = parser.parse_args()
    if args.trace and args.mode != "hybrid+rerank":
        parser.error("--trace requires --mode hybrid+rerank")
    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")
    if not args.question.strip():
        parser.error("--question must not be blank")
    if not args.target_text.strip():
        parser.error("--target-text must not be blank")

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
            trace_stages=args.trace and mode == "hybrid+rerank",
            target_text=args.target_text,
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
