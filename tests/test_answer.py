from types import SimpleNamespace

import pytest

from generation import answer as answer_module


class FakeEmbedder:
    def __init__(self, settings: object) -> None:
        pass

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeStore:
    def __init__(self, *args: object) -> None:
        pass

    def query_file_header(
        self, file_path: str, *, commit: str | None = None
    ) -> dict[str, object] | None:
        return None

    def query_repository(
        self, repo: str, vector: list[float], k: int
    ) -> list[dict[str, object]]:
        return []


def test_empty_retrieval_does_not_call_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(answer_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(answer_module, "VectorStore", FakeStore)
    monkeypatch.setattr(
        answer_module,
        "_ollama_chat_request",
        lambda *_args: pytest.fail("LLM should not be called"),
    )

    assert answer_module.answer("What is this?", "repo") == (
        {"answer": "not enough information", "status": "supported", "warnings": []},
        [],
    )


def test_short_chunks_keep_top_three_or_question_code_tokens() -> None:
    chunks = [
        {
            "id": "matching",
            "document": "def resolve_redirects(): pass",
            "metadata": {"file_path": "src/sessions.py", "start_line": 1, "end_line": 2},
        },
        {
            "id": "short",
            "document": "unrelated helper",
            "metadata": {"file_path": "src/helper.py", "start_line": 1, "end_line": 3},
        },
        {
            "id": "long",
            "document": "four lines\nof source\nwith a value\nreturned",
            "metadata": {"file_path": "src/other.py", "start_line": 1, "end_line": 4},
        },
    ]

    kept = answer_module._filter_short_context_chunks(
        chunks, "Where is resolve_redirects?", 4
    )

    assert [chunk["id"] for chunk in kept] == ["matching", "short", "long"]


def test_two_line_chunk_at_rank_two_is_kept() -> None:
    chunks = [
        {
            "id": "rank-1",
            "document": "first",
            "metadata": {"file_path": "src/first.py", "start_line": 1, "end_line": 5},
        },
        {
            "id": "rank-2",
            "document": "second",
            "metadata": {"file_path": "src/second.py", "start_line": 1, "end_line": 2},
        },
    ]

    kept = answer_module._filter_short_context_chunks(chunks, "What is this?", 4)

    assert [chunk["id"] for chunk in kept] == ["rank-1", "rank-2"]


def test_two_line_chunk_at_rank_six_is_dropped() -> None:
    chunks = [
        {
            "id": f"rank-{rank}",
            "document": f"chunk {rank}",
            "metadata": {
                "file_path": f"src/file{rank}.py",
                "start_line": 1,
                "end_line": 5 if rank != 6 else 2,
            },
        }
        for rank in range(1, 7)
    ]

    kept = answer_module._filter_short_context_chunks(chunks, "What is this?", 4)

    assert [chunk["id"] for chunk in kept] == [
        "rank-1",
        "rank-2",
        "rank-3",
        "rank-4",
        "rank-5",
    ]


def test_source_preference_keeps_rank_and_caps_test_documentation_chunks() -> None:
    chunks = [
        {
            "id": "test-a",
            "document": "test",
            "metadata": {"file_path": "tests/test_a.py", "start_line": 1, "end_line": 4},
        },
        {
            "id": "source-a",
            "document": "source",
            "metadata": {"file_path": "src/a.py", "start_line": 1, "end_line": 4},
        },
        {
            "id": "readme",
            "document": "docs",
            "metadata": {"file_path": "README.md", "start_line": 1, "end_line": 4},
        },
        {
            "id": "source-b",
            "document": "source",
            "metadata": {"file_path": "src/b.py", "start_line": 1, "end_line": 4},
        },
        {
            "id": "test-b",
            "document": "test",
            "metadata": {"file_path": "tests/test_b.py", "start_line": 1, "end_line": 4},
        },
        {
            "id": "test-c",
            "document": "test",
            "metadata": {"file_path": "tests/test_c.py", "start_line": 1, "end_line": 4},
        },
    ]

    ordered = answer_module._prefer_source_context(chunks, "How does it work?", True)
    exempt = answer_module._prefer_source_context(chunks, "How do tests work?", True)

    assert [chunk["id"] for chunk in ordered] == [
        "source-a",
        "source-b",
        "test-a",
        "readme",
    ]
    assert [chunk["id"] for chunk in exempt] == [chunk["id"] for chunk in chunks]


def test_answer_normalizes_snippet_number_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace(
        index_dir="",
        embedding_model="",
        generation_model="test-model",
        generation_temperature=0.0,
        generation_seed=42,
        include_file_header_chunk=False,
        context_min_chunk_lines=4,
        source_preference=False,
        answer_constraints=True,
        normalize_snippet_citations=True,
        require_validated_citations=True,
    )
    chunk = {
        "id": "target",
        "document": "def resolve_redirects():\n    return []\n",
        "metadata": {"file_path": "src/sessions.py", "start_line": 1, "end_line": 4},
    }
    monkeypatch.setattr(answer_module, "load_settings", lambda: settings)
    monkeypatch.setattr(answer_module, "VectorStore", FakeStore)
    monkeypatch.setattr(
        answer_module,
        "_ollama_chat_request",
        lambda *_args: {
            "message": {
                "content": (
                    "In this repository\n`resolve_redirects` follows redirects in snippet [1]."
                )
            }
        },
    )

    result, _ = answer_module.answer(
        "Where is resolve_redirects?",
        "repo",
        context_chunks=[chunk],
    )

    assert result["answer"].endswith("follows redirects in [1].")
    assert result["status"] == "supported"


def test_overview_context_uses_readme_dependencies_and_indexed_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        {
            "id": f"readme-{line}",
            "document": f"README content {line}",
            "metadata": {
                "file_path": "README.md",
                "language": "markdown",
                "start_line": line,
                "end_line": line,
            },
        }
        for line in (7, 1, 6, 2, 5, 3, 4)
    ] + [
        {
            "id": "pyproject",
            "document": "project dependencies",
            "metadata": {
                "file_path": "pyproject.toml",
                "language": "toml",
                "start_line": 1,
                "end_line": 4,
            },
        },
        {
            "id": "client-package",
            "document": "client dependencies",
            "metadata": {
                "file_path": "client/package.json",
                "language": "json",
                "start_line": 1,
                "end_line": 3,
            },
        },
        {
            "id": "server-pyproject",
            "document": "server dependencies",
            "metadata": {
                "file_path": "server/pyproject.toml",
                "language": "toml",
                "start_line": 1,
                "end_line": 3,
            },
        },
        {
            "id": "nested-package",
            "document": "nested dependencies",
            "metadata": {
                "file_path": "src/nested/package.json",
                "language": "json",
                "start_line": 1,
                "end_line": 3,
            },
        },
        {
            "id": "source",
            "document": "implementation details",
            "metadata": {
                "file_path": "src/app.py",
                "language": "python",
                "start_line": 1,
                "end_line": 3,
            },
        },
        {
            "id": "unrelated",
            "document": "unrelated source details",
            "metadata": {
                "file_path": "src/other.py",
                "language": "python",
                "start_line": 1,
                "end_line": 2,
            },
        },
    ]

    class OverviewStore:
        def __init__(self, *_args: object) -> None:
            pass

        def get_chunks(self) -> list[dict[str, object]]:
            return chunks

    monkeypatch.setattr(answer_module, "VectorStore", OverviewStore)

    context = answer_module.get_overview_context(
        "owner/repo", commit="commit", chunker="ast"
    )

    selected_ids = [chunk["id"] for chunk in context]
    assert selected_ids[:6] == [f"readme-{line}" for line in (1, 2, 3, 4, 5, 6)]
    assert selected_ids[6:9] == ["pyproject", "client-package", "server-pyproject"]
    assert "readme-7" not in selected_ids
    assert "nested-package" not in selected_ids
    assert "unrelated" not in selected_ids
    path_context = [
        chunk["document"]
        for chunk in context
        if str(chunk["id"]).startswith("overview-path-")
    ]
    assert any("Indexed top-level path segment: src" in text for text in path_context)
    assert all("unrelated source details" not in str(chunk["document"]) for chunk in context)


def test_llm_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    class StoreWithChunk(FakeStore):
        def query_repository(
            self, repo: str, vector: list[float], k: int
        ) -> list[dict[str, object]]:
            return [
                {
                    "document": "value = 1",
                    "metadata": {"file_path": "config.py", "start_line": 1, "end_line": 4},
                }
            ]

    monkeypatch.setattr(answer_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(answer_module, "VectorStore", StoreWithChunk)
    monkeypatch.setattr(
        answer_module,
        "_ollama_chat_request",
        lambda *_args: (_ for _ in ()).throw(answer_module.AnswerError("timed out")),
    )

    with pytest.raises(answer_module.AnswerError, match="timed out"):
        answer_module.answer("What is the value?", "repo")


def test_debug_trace_captures_prompt_chunks_and_raw_model_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        {
            "id": "first",
            "document": "value = 1",
            "metadata": {"file_path": "config.py", "start_line": 1, "end_line": 4},
        },
        {
            "id": "overlap",
            "document": "value = 2",
            "metadata": {"file_path": "config.py", "start_line": 4, "end_line": 7},
        },
    ]

    class StoreWithOverlappingChunks(FakeStore):
        def query_repository(
            self, repo: str, vector: list[float], k: int
        ) -> list[dict[str, object]]:
            return chunks

    raw_output = "In this repository\nThe value is 1 [1]."
    request_payload = {}
    monkeypatch.setattr(answer_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(answer_module, "VectorStore", StoreWithOverlappingChunks)
    monkeypatch.setattr(
        answer_module,
        "load_settings",
        lambda: SimpleNamespace(
            index_dir="",
            embedding_model="",
            generation_model="test-model",
            generation_temperature=0.3,
            generation_seed=1234,
            reranker_score_threshold=0,
            retrieval_candidates=40,
            rerank_pool=40,
            retrieval_top_k=8,
            include_file_header_chunk=True,
        ),
    )

    def fake_chat(
        _host: str, payload: dict[str, object], timeout: float
    ) -> dict[str, object]:
        request_payload.update(payload)
        request_payload["timeout"] = timeout
        return {"message": {"content": raw_output}}

    monkeypatch.setattr(answer_module, "_ollama_chat_request", fake_chat)
    trace = {}

    result, _ = answer_module.answer("What is the value?", "repo", debug_trace=trace)

    assert result["answer"] == raw_output
    assert result["citations"] == [
        {
            "id": 1,
            "chunk_id": "first",
            "file": "config.py",
            "start": 1,
            "end": 4,
        }
    ]
    assert result["status"] == "supported"
    assert result["warnings"] == []
    assert request_payload["options"] == {"temperature": 0.3, "seed": 1234}
    assert request_payload["timeout"] == 180.0
    assert trace["generation_temperature"] == 0.3
    assert trace["generation_seed"] == 1234
    assert [chunk["id"] for chunk in trace["retrieved_chunks_before_dedup"]] == [
        "first",
        "overlap",
    ]
    assert [chunk["id"] for chunk in trace["retrieved_chunks_after_dedup"]] == [
        "first",
        "overlap",
    ]
    assert trace["final_prompt_chunks"] == trace["retrieved_chunks_after_dedup"]
    assert trace["prompt_text"] == request_payload["messages"][0]["content"]
    assert trace["raw_model_output"] == raw_output
    assert trace["validation"]["changed_answer"] is False
    assert trace["final_answer"] == result["answer"]


def test_retrieved_later_file_chunk_adds_clipped_header_without_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieved = {
        "id": "later",
        "document": "".join(f"line {number}\n" for number in range(51, 111)),
        "metadata": {"file_path": "src/code.py", "start_line": 51, "end_line": 110},
    }

    class StoreWithHeader(FakeStore):
        def query_repository(
            self, repo: str, vector: list[float], k: int
        ) -> list[dict[str, object]]:
            return [retrieved]

        def query_file_header(
            self, file_path: str, *, commit: str | None = None
        ) -> dict[str, object]:
            return {
                "id": "first",
                "document": "".join(f"line {number}\n" for number in range(1, 61)),
                "metadata": {
                    "file_path": file_path,
                    "start_line": 1,
                    "end_line": 60,
                },
            }

    monkeypatch.setattr(answer_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(answer_module, "VectorStore", StoreWithHeader)
    monkeypatch.setattr(
        answer_module,
        "load_settings",
        lambda: SimpleNamespace(
            index_dir="",
            embedding_model="",
            generation_model="test-model",
            generation_temperature=0.0,
            generation_seed=42,
            reranker_score_threshold=0,
            retrieval_candidates=40,
            rerank_pool=40,
            retrieval_top_k=8,
            include_file_header_chunk=True,
        ),
    )
    monkeypatch.setattr(
        answer_module,
        "_ollama_chat_request",
        lambda *_args: {
            "message": {"content": "In this repository\nThe code is shown [1]."}
        },
    )
    trace = {}

    _, context_chunks = answer_module.answer(
        "What does this code do?", "repo", debug_trace=trace
    )

    assert [
        (chunk["metadata"]["start_line"], chunk["metadata"]["end_line"])
        for chunk in context_chunks
    ] == [
        (51, 110),
        (1, 50),
    ]
    documents = [chunk["document"] for chunk in context_chunks]
    all_lines = [line for document in documents for line in document.splitlines()]
    assert len(all_lines) == len(set(all_lines)) == 110
    assert "line 50" in trace["prompt_text"]
    assert "line 51" in trace["prompt_text"]


def test_header_chunk_is_skipped_when_prompt_budget_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieved = {
        "id": "later",
        "document": " ".join(f"retrieved{number}" for number in range(4050)),
        "metadata": {"file_path": "src/code.py", "start_line": 51, "end_line": 110},
    }

    class StoreWithHeader(FakeStore):
        def query_repository(
            self, repo: str, vector: list[float], k: int
        ) -> list[dict[str, object]]:
            return [retrieved]

        def query_file_header(
            self, file_path: str, *, commit: str | None = None
        ) -> dict[str, object]:
            return {
                "id": "first",
                "document": " ".join(f"header{number}" for number in range(50)),
                "metadata": {
                    "file_path": file_path,
                    "start_line": 1,
                    "end_line": 50,
                },
            }

    monkeypatch.setattr(answer_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(answer_module, "VectorStore", StoreWithHeader)
    monkeypatch.setattr(
        answer_module,
        "load_settings",
        lambda: SimpleNamespace(
            index_dir="",
            embedding_model="",
            generation_model="test-model",
            generation_temperature=0.0,
            generation_seed=42,
            reranker_score_threshold=0,
            retrieval_candidates=40,
            rerank_pool=40,
            retrieval_top_k=8,
            include_file_header_chunk=True,
        ),
    )
    monkeypatch.setattr(
        answer_module,
        "_ollama_chat_request",
        lambda *_args: {
            "message": {
                "content": "In this repository\nThe retrieved code is shown [1]."
            }
        },
    )
    trace = {}

    _, context_chunks = answer_module.answer(
        "What does this code do?", "repo", debug_trace=trace
    )

    assert len(context_chunks) == 1
    assert context_chunks[0]["id"] == "later"
    assert sum(len(chunk["document"].split()) for chunk in context_chunks) <= (
        answer_module._PROMPT_CONTEXT_TOKEN_BUDGET
    )


def test_header_setting_off_keeps_only_retrieved_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieved = {
        "id": "later",
        "document": "retrieved content",
        "metadata": {"file_path": "src/code.py", "start_line": 51, "end_line": 110},
    }

    class StoreWithHeader(FakeStore):
        def query_repository(
            self, repo: str, vector: list[float], k: int
        ) -> list[dict[str, object]]:
            return [retrieved]

        def query_file_header(
            self, file_path: str, *, commit: str | None = None
        ) -> dict[str, object]:
            pytest.fail("header lookup must not run when disabled")

    monkeypatch.setattr(answer_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(answer_module, "VectorStore", StoreWithHeader)
    monkeypatch.setattr(
        answer_module,
        "load_settings",
        lambda: SimpleNamespace(
            index_dir="",
            embedding_model="",
            generation_model="test-model",
            generation_temperature=0.0,
            generation_seed=42,
            reranker_score_threshold=0,
            retrieval_candidates=40,
            rerank_pool=40,
            retrieval_top_k=8,
            include_file_header_chunk=False,
        ),
    )
    monkeypatch.setattr(
        answer_module,
        "_ollama_chat_request",
        lambda *_args: {
            "message": {
                "content": "In this repository\nThe retrieved code is shown [1]."
            }
        },
    )
    trace = {}

    answer_module.answer("What does this code do?", "repo", debug_trace=trace)

    assert trace["final_prompt_chunks"] == [
        {"id": "later", "file": "src/code.py", "start": 51, "end": 110}
    ]


@pytest.mark.parametrize(
    ("flags", "expected_flags"),
    [
        (
            {"vector": True},
            {
                "vector": True,
                "bm25": False,
                "hybrid": False,
                "rerank": False,
                "graph_expansion": False,
            },
        ),
        (
            {"vector": True, "bm25": True, "hybrid": True},
            {
                "vector": True,
                "bm25": True,
                "hybrid": True,
                "rerank": False,
                "graph_expansion": False,
            },
        ),
        (
            {"vector": True, "bm25": True, "hybrid": True, "rerank": True},
            {
                "vector": True,
                "bm25": True,
                "hybrid": True,
                "rerank": True,
                "graph_expansion": False,
            },
        ),
        (
            {
                "vector": True,
                "bm25": True,
                "hybrid": True,
                "rerank": True,
                "graph_expansion": True,
            },
            {
                "vector": True,
                "bm25": True,
                "hybrid": True,
                "rerank": True,
                "graph_expansion": True,
            },
        ),
    ],
)
def test_answer_passes_retrieval_modes_to_pipeline(
    monkeypatch: pytest.MonkeyPatch, flags: dict[str, bool], expected_flags: dict[str, bool]
) -> None:
    settings = SimpleNamespace(
        index_dir="index",
        embedding_model="test-model",
        retrieval_top_k=8,
        retrieval_candidates=40,
        rerank_pool=40,
        reranker_score_threshold=0,
        include_file_header_chunk=False,
        generation_model="test-model",
        generation_temperature=0.0,
        generation_seed=42,
    )
    chunks = [
        {
            "id": f"chunk-{index}",
            "document": f"content {index}",
            "metadata": {
                "file_path": f"src/chunk_{index}.py",
                "start_line": index,
                "end_line": index + 3,
            },
        }
        for index in range(1, 9)
    ]
    captured: dict[str, object] = {}

    class FakePipeline:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def retrieve(self, _question: str, top_k: int) -> list[dict[str, object]]:
            captured["top_k"] = top_k
            return chunks[:top_k]

    monkeypatch.setattr(answer_module, "load_settings", lambda: settings)
    monkeypatch.setattr(answer_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(answer_module, "VectorStore", FakeStore)
    monkeypatch.setattr(answer_module, "RetrievalPipeline", FakePipeline)
    monkeypatch.setattr(answer_module, "Reranker", lambda **_kwargs: object())
    monkeypatch.setattr(
        answer_module,
        "_load_bm25_index",
        lambda *_args: object(),
    )
    monkeypatch.setattr(
        answer_module,
        "_ollama_chat_request",
        lambda *_args: {"message": {"content": "answer"}},
    )
    monkeypatch.setattr(
        answer_module,
        "parse_response_or_fallback",
        lambda *_args, **_kwargs: {
            "answer": "answer",
            "status": "supported",
            "warnings": [],
        },
    )

    _, retrieved = answer_module.answer(
        "question",
        "owner/repo",
        commit="commit",
        vector=flags.get("vector", True),
        bm25=flags.get("bm25", False),
        hybrid=flags.get("hybrid", False),
        rerank=flags.get("rerank", False),
        graph_expansion=flags.get("graph_expansion", False),
    )

    assert {key: captured[key] for key in expected_flags} == expected_flags
    assert captured["top_k"] == 8
    assert len(retrieved) == 8


def test_missing_bm25_index_falls_back_to_vector_with_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace(
        index_dir="index",
        embedding_model="test-model",
        retrieval_top_k=8,
        retrieval_candidates=40,
        rerank_pool=40,
        reranker_score_threshold=0,
        include_file_header_chunk=False,
        generation_model="test-model",
        generation_temperature=0.0,
        generation_seed=42,
    )
    chunk = {
        "id": "vector-result",
        "document": "content",
        "metadata": {"file_path": "src/vector.py", "start_line": 1, "end_line": 4},
    }
    captured: dict[str, object] = {}

    class FakePipeline:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def retrieve(self, _question: str, _top_k: int) -> list[dict[str, object]]:
            return [chunk]

    monkeypatch.setattr(answer_module, "load_settings", lambda: settings)
    monkeypatch.setattr(answer_module, "Embedder", FakeEmbedder)
    monkeypatch.setattr(answer_module, "VectorStore", FakeStore)
    monkeypatch.setattr(answer_module, "RetrievalPipeline", FakePipeline)
    monkeypatch.setattr(
        answer_module,
        "_load_bm25_index",
        lambda *_args: (_ for _ in ()).throw(FileNotFoundError("missing index")),
    )
    monkeypatch.setattr(
        answer_module,
        "_ollama_chat_request",
        lambda *_args: {"message": {"content": "answer"}},
    )
    monkeypatch.setattr(
        answer_module,
        "parse_response_or_fallback",
        lambda *_args, **_kwargs: {
            "answer": "answer",
            "status": "supported",
            "warnings": [],
        },
    )

    result, _ = answer_module.answer(
        "question",
        "owner/repo",
        commit="commit",
        vector=True,
        bm25=True,
        hybrid=True,
    )

    assert captured["vector"] is True
    assert captured["bm25"] is False
    assert captured["hybrid"] is False
    assert result["warnings"] == [
        "BM25 index unavailable; falling back to vector retrieval."
    ]
