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


def test_llm_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    class StoreWithChunk(FakeStore):
        def query_repository(
            self, repo: str, vector: list[float], k: int
        ) -> list[dict[str, object]]:
            return [
                {
                    "document": "value = 1",
                    "metadata": {"file_path": "config.py", "start_line": 1, "end_line": 1},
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
            "metadata": {"file_path": "config.py", "start_line": 1, "end_line": 2},
        },
        {
            "id": "overlap",
            "document": "value = 2",
            "metadata": {"file_path": "config.py", "start_line": 2, "end_line": 3},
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
            include_file_header_chunk=True,
        ),
    )

    def fake_chat(_host: str, payload: dict[str, object], _timeout: float) -> dict[str, object]:
        request_payload.update(payload)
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
            "end": 2,
        }
    ]
    assert result["status"] == "supported"
    assert result["warnings"] == []
    assert request_payload["options"] == {"temperature": 0.3, "seed": 1234}
    assert trace["generation_temperature"] == 0.3
    assert trace["generation_seed"] == 1234
    assert [chunk["id"] for chunk in trace["retrieved_chunks_before_dedup"]] == [
        "first",
        "overlap",
    ]
    assert [chunk["id"] for chunk in trace["retrieved_chunks_after_dedup"]] == ["first"]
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
