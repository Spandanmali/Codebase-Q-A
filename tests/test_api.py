import json

import pytest
from fastapi.testclient import TestClient

from app import api

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def disable_debug_trace(monkeypatch) -> None:
    monkeypatch.delenv("DEBUG_TRACE", raising=False)


def test_index_rejects_non_github_url() -> None:
    response = client.post("/index", json={"url": "C:\\repositories\\repo"})
    assert response.status_code == 422
    assert "local path" not in response.text.lower()


def test_index_failure_is_reported_by_status(monkeypatch) -> None:
    job_id = "00000000-0000-0000-0000-000000000008"

    def fail_index(*_args, **_kwargs):
        raise RuntimeError("embedding service unavailable")

    monkeypatch.setattr(api, "index_repo", fail_index)
    api._run_index(job_id, "https://github.com/owner/repo")

    response = client.get(f"/status/{job_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["error"] == "embedding service unavailable"


def test_ask_rejects_unknown_repo_id() -> None:
    response = client.post(
        "/ask",
        json={"repo_id": "00000000-0000-0000-0000-000000000000", "question": "What is this?"},
    )
    assert response.status_code == 404


def test_question_only_returns_chunks_from_requested_repository(monkeypatch) -> None:
    repo_a = "00000000-0000-0000-0000-000000000001"
    repo_b = "00000000-0000-0000-0000-000000000002"
    api._repositories.clear()
    api._repositories.update(
        {
            repo_a: {"repository": "owner/repo-a", "commit": "a" * 40, "chunker": "ast"},
            repo_b: {"repository": "owner/repo-b", "commit": "b" * 40, "chunker": "ast"},
        }
    )

    def fake_answer(question, repository, *, commit, chunker, **retrieval_flags):
        assert repository == "owner/repo-a"
        assert retrieval_flags == {
            "vector": True,
            "bm25": False,
            "hybrid": False,
            "rerank": False,
            "graph_expansion": False,
        }
        return {
            "answer": "answer",
            "status": "partially_supported",
            "warnings": ['Missing inline citation marker: "An uncited repository claim."'],
            "citations": [
                {
                    "id": 1,
                    "chunk_id": "a1",
                    "file": "README.md",
                    "start": 1,
                    "end": 1,
                    "auto_attached": True,
                }
            ],
        }, [
            {
                "id": "a1",
                "document": "only repo A",
                "metadata": {"file_path": "README.md", "start_line": 1, "end_line": 1},
            },
            {
                "id": "a2",
                "document": "also repo A",
                "metadata": {"file_path": "src/app.py", "start_line": 10, "end_line": 12},
            },
        ]

    monkeypatch.setattr(api, "answer", fake_answer)
    response = client.post("/ask", json={"repo_id": repo_a, "question": "Where?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partially_supported"
    assert body["warnings"] == [
        'Missing inline citation marker: "An uncited repository claim."'
    ]
    assert body["citations"] == [
        {
            "id": "a1",
            "marker": 1,
            "file": "README.md",
            "start": 1,
            "end": 1,
            "auto_attached": True,
            "status": "valid",
        }
    ]
    assert [chunk["id"] for chunk in body["retrieved_chunks"]] == ["a1"]
    assert [chunk["id"] for chunk in body["also_retrieved"]] == ["a2"]
    assert all(chunk["repository"] == "owner/repo-a" for chunk in body["retrieved_chunks"])
    assert all(chunk["repository"] == "owner/repo-a" for chunk in body["also_retrieved"])
    assert "repo-b" not in response.text


def test_ask_returns_each_cited_chunk_once_and_keeps_citation_markers(monkeypatch) -> None:
    repo_id = "00000000-0000-0000-0000-000000000007"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "7" * 40,
        "chunker": "ast",
    }

    def fake_answer(*_args, **_kwargs):
        return {
            "answer": "answer",
            "status": "supported",
            "warnings": [],
            "citations": [
                {"id": 1, "chunk_id": "same", "file": "src/a.py", "start": 1, "end": 1},
                {"id": 2, "chunk_id": "same", "file": "src/a.py", "start": 1, "end": 1},
            ],
        }, [
            {
                "id": "same",
                "document": "first copy",
                "metadata": {"file_path": "src/a.py", "start_line": 1, "end_line": 1},
            },
            {
                "id": "same",
                "document": "duplicate copy",
                "metadata": {"file_path": "src/a.py", "start_line": 1, "end_line": 1},
            },
        ]

    monkeypatch.setattr(api, "answer", fake_answer)
    response = client.post("/ask", json={"repo_id": repo_id, "question": "Where?"})

    assert response.status_code == 200
    body = response.json()
    assert [chunk["id"] for chunk in body["retrieved_chunks"]] == ["same"]
    assert [citation["marker"] for citation in body["citations"]] == [1, 2]


@pytest.mark.parametrize(
    ("mode", "expected_flags"),
    [
        (
            "vector",
            {"vector": True, "bm25": False, "hybrid": False, "rerank": False, "graph_expansion": False},
        ),
        (
            "hybrid",
            {"vector": True, "bm25": True, "hybrid": True, "rerank": False, "graph_expansion": False},
        ),
        (
            "hybrid+rerank",
            {"vector": True, "bm25": True, "hybrid": True, "rerank": True, "graph_expansion": False},
        ),
        (
            "hybrid+rerank+graph",
            {"vector": True, "bm25": True, "hybrid": True, "rerank": True, "graph_expansion": True},
        ),
    ],
)
def test_ask_passes_retrieval_mode_flags(monkeypatch, mode, expected_flags) -> None:
    repo_id = "00000000-0000-0000-0000-000000000003"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "c" * 40,
        "chunker": "ast",
    }
    captured = {}

    def fake_answer(question, repository, **kwargs):
        captured.update(kwargs)
        return {"answer": "answer", "status": "supported", "warnings": []}, []

    monkeypatch.setattr(api, "answer", fake_answer)
    response = client.post(
        "/ask",
        json={"repo_id": repo_id, "question": "Where?"},
        headers={"X-Retrieval-Mode": mode},
    )

    assert response.status_code == 200
    assert {key: captured[key] for key in expected_flags} == expected_flags


def test_ask_missing_retrieval_mode_uses_default(monkeypatch) -> None:
    repo_id = "00000000-0000-0000-0000-000000000004"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "d" * 40,
        "chunker": "ast",
    }
    captured = {}
    monkeypatch.setattr(
        api,
        "answer",
        lambda _question, _repository, **kwargs: (
            captured.update(kwargs)
            or ({"answer": "answer", "status": "supported", "warnings": []}, [])
        ),
    )

    response = client.post("/ask", json={"repo_id": repo_id, "question": "Where?"})

    assert response.status_code == 200
    assert captured == {
        "commit": "d" * 40,
        "chunker": "ast",
        "vector": True,
        "bm25": False,
        "hybrid": False,
        "rerank": False,
        "graph_expansion": False,
    }


def test_ask_returns_answer_validation_reason(monkeypatch) -> None:
    repo_id = "00000000-0000-0000-0000-000000000006"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "f" * 40,
        "chunker": "ast",
    }
    validation_reason = (
        "the model's answer failed validation: model response answer is empty"
    )
    monkeypatch.setattr(
        api,
        "answer",
        lambda *_args, **_kwargs: (
            {"answer": validation_reason, "status": "rejected", "warnings": []},
            [],
        ),
    )

    response = client.post("/ask", json={"repo_id": repo_id, "question": "Where?"})

    assert response.status_code == 200
    assert response.json()["answer"] == validation_reason


def test_ask_saves_debug_trace_when_enabled(monkeypatch, tmp_path) -> None:
    repo_id = "00000000-0000-0000-0000-000000000005"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "e" * 40,
        "chunker": "ast",
    }
    monkeypatch.setenv("DEBUG_TRACE", "1")
    monkeypatch.setattr(api, "_DEBUG_TRACE_DIR", tmp_path / "debug")

    captured = {}

    def fake_answer(_question, _repository, **kwargs):
        captured.update(kwargs)
        return {"answer": "answer", "status": "supported", "warnings": []}, []

    monkeypatch.setattr(
        api,
        "answer",
        fake_answer,
    )

    response = client.post(
        "/ask",
        json={"repo_id": repo_id, "question": "Where?"},
        headers={"X-Retrieval-Mode": "hybrid"},
    )

    assert response.status_code == 200
    assert "debug_trace" in captured
    assert captured["debug_trace"]["question"] == "Where?"
    traces = list((tmp_path / "debug").glob("*.json"))
    assert len(traces) == 1
    trace = json.loads(traces[0].read_text(encoding="utf-8"))
    assert trace["question"] == "Where?"
    assert trace["retrieval_mode"] == "hybrid"
    assert trace["final_answer"] == "answer"
    assert trace["citation_validation"]["performed"] is False
    assert trace["support_check"]["performed"] is False


def test_ask_rejects_unknown_retrieval_mode() -> None:
    response = client.post(
        "/ask",
        json={
            "repo_id": "00000000-0000-0000-0000-000000000000",
            "question": "Where?",
        },
        headers={"X-Retrieval-Mode": "invalid"},
    )

    assert response.status_code == 422
    assert "vector, hybrid, hybrid+rerank, hybrid+rerank+graph" in response.json()["detail"]
