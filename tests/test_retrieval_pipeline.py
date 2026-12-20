from dataclasses import replace

from chunking.models import Chunk
from config import load_settings
from retrieval.pipeline import RetrievalPipeline


def _result(chunk_id: str) -> dict[str, object]:
    return {
        "id": chunk_id,
        "document": chunk_id,
        "metadata": {
            "file_path": f"src/{chunk_id}.py",
            "start_line": 1,
            "end_line": 1,
        },
    }


class _Embedder:
    def embed(self, _texts: list[str]) -> list[list[float]]:
        return [[1.0]]


def test_candidate_at_rank_25_can_be_reranked_into_top_k() -> None:
    ids = [f"chunk-{index}" for index in range(1, 41)]
    results = [_result(chunk_id) for chunk_id in ids]

    class VectorStore:
        def query(self, _vector: list[float], k: int) -> list[dict[str, object]]:
            assert k == 40
            return results

    class BM25:
        def search(self, _query: str, k: int) -> list[tuple[str, float]]:
            assert k == 40
            return [(chunk_id, 1.0) for chunk_id in ids]

    class Reranker:
        def rerank(
            self, _query: str, chunks: list[Chunk], top_n: int
        ) -> list[Chunk]:
            assert top_n == 30
            assert len(chunks) == 30
            assert chunks[24].id == "chunk-25"
            scores = [float(chunk.id == "chunk-25") for chunk in chunks]
            return [
                chunk
                for _score, chunk in sorted(
                    zip(scores, chunks, strict=True),
                    key=lambda item: -item[0],
                )[:top_n]
            ]

    pipeline = RetrievalPipeline(
        vector_store=VectorStore(),
        embedder=_Embedder(),
        bm25_index=BM25(),
        reranker=Reranker(),
        chunk_loader=lambda chunk_id: next(
            result for result in results if result["id"] == chunk_id
        ),
        settings=replace(load_settings(), retrieval_candidates=40, rerank_pool=30),
        vector=True,
        bm25=True,
        hybrid=True,
        rerank=True,
    )

    retrieved = pipeline.retrieve("find rank 25", top_k=5)

    assert len(retrieved) == 5
    assert retrieved[0]["id"] == "chunk-25"


def test_non_reranked_output_is_limited_to_top_k() -> None:
    results = [_result(f"chunk-{index}") for index in range(1, 41)]

    class VectorStore:
        def query(self, _vector: list[float], k: int) -> list[dict[str, object]]:
            assert k == 40
            return results

    pipeline = RetrievalPipeline(
        vector_store=VectorStore(),
        embedder=_Embedder(),
        settings=replace(load_settings(), retrieval_candidates=40, rerank_pool=30),
        vector=True,
    )

    assert len(pipeline.retrieve("find it", top_k=5)) == 5


def test_vector_rank_16_outranks_bm25_only_ranks_1_through_5() -> None:
    vector_ids = [f"vector-{rank}" for rank in range(1, 16)] + ["target"]
    bm25_ids = [f"bm25-{rank}" for rank in range(1, 6)]
    results = [_result(chunk_id) for chunk_id in vector_ids + bm25_ids]
    results_by_id = {result["id"]: result for result in results}

    class VectorStore:
        def query(self, _vector: list[float], k: int) -> list[dict[str, object]]:
            assert k == 16
            return [results_by_id[chunk_id] for chunk_id in vector_ids]

    class BM25:
        def search(self, _query: str, k: int) -> list[tuple[str, float]]:
            assert k == 16
            return [(chunk_id, 1.0) for chunk_id in bm25_ids]

    vector_score = 1.0 / (60 + 16)
    bm25_scores = [0.4 / (60 + rank) for rank in range(1, 6)]
    assert vector_score == 1 / 76
    assert bm25_scores == [0.4 / 61, 0.4 / 62, 0.4 / 63, 0.4 / 64, 0.4 / 65]
    assert vector_score > max(bm25_scores)

    pipeline = RetrievalPipeline(
        vector_store=VectorStore(),
        embedder=_Embedder(),
        bm25_index=BM25(),
        chunk_loader=results_by_id.get,
        settings=replace(
            load_settings(),
            retrieval_candidates=16,
            rerank_pool=40,
            hybrid_vector_weight=1.0,
            hybrid_bm25_weight=0.4,
        ),
        vector=True,
        bm25=True,
        hybrid=True,
    )

    retrieved_ids = [
        result["id"] for result in pipeline.retrieve("find target", top_k=21)
    ]

    assert retrieved_ids.index("target") < min(
        retrieved_ids.index(chunk_id) for chunk_id in bm25_ids
    )


def test_reranker_score_threshold_filters_only_when_reranking_is_enabled() -> None:
    results = [_result("keep"), _result("remove")]

    class VectorStore:
        def query(self, _vector: list[float], _k: int) -> list[dict[str, object]]:
            return results

    class Reranker:
        def rerank(self, _query: str, chunks: list[Chunk], _top_n: int) -> list[Chunk]:
            return chunks

        def rerank_with_scores(
            self, _query: str, chunks: list[Chunk], _top_n: int
        ) -> list[tuple[Chunk, float]]:
            return [(chunks[0], 0.8), (chunks[1], 0.2)]

    settings = replace(
        load_settings(),
        retrieval_candidates=2,
        rerank_pool=2,
        reranker_score_threshold=0.5,
    )
    pipeline = RetrievalPipeline(
        vector_store=VectorStore(),
        embedder=_Embedder(),
        reranker=Reranker(),
        settings=settings,
        vector=True,
        rerank=True,
    )

    assert [item["id"] for item in pipeline.retrieve("find", top_k=2)] == ["keep"]
