import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import api
from generation import answer as answer_module
from generation.prompt import parse_response_or_fallback
from generation import router as router_module

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def disable_debug_trace(monkeypatch) -> None:
    monkeypatch.delenv("DEBUG_TRACE", raising=False)

    def empty_retrieval(_question, _repository, **kwargs):
        flags = {
            key: kwargs[key]
            for key in ("vector", "bm25", "hybrid", "rerank", "graph_expansion")
        }
        return [], [], flags

    monkeypatch.setattr(api, "retrieve_context", empty_retrieval)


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
        assert {
            key: retrieval_flags[key]
            for key in ("vector", "bm25", "hybrid", "rerank", "graph_expansion")
        } == {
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
            {"vector": True, "bm25": True, "hybrid": True, "rerank": True, "graph_expansion": False},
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
        "context_chunks": [],
        "context_warnings": [],
        "effective_retrieval_flags": {
            "vector": True,
            "bm25": False,
            "hybrid": False,
            "rerank": False,
            "graph_expansion": False,
        },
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
    assert trace["route"] == "repo_question"
    assert trace["best_distance"] is None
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
    assert "vector, hybrid, hybrid+rerank" in response.json()["detail"]
    assert "hybrid+rerank+graph is a backward-compatible alias for hybrid+rerank" in response.json()["detail"]


def test_greeting_skips_retrieval_and_answer(monkeypatch) -> None:
    repo_id = "00000000-0000-0000-0000-000000000009"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "9" * 40,
        "chunker": "ast",
    }
    monkeypatch.setattr(
        api,
        "retrieve_context",
        lambda *_args, **_kwargs: pytest.fail("retrieval called"),
    )
    monkeypatch.setattr(
        api, "answer", lambda *_args, **_kwargs: pytest.fail("answer called")
    )
    llm = Mock()
    monkeypatch.setattr(answer_module, "_ollama_chat_request", llm)

    response = client.post("/ask", json={"repo_id": repo_id, "question": "Hello!!!"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "supported"
    assert body["route"] == "greeting"
    assert body["citations"] == []
    assert "owner/repo" in body["answer"]
    assert "What does this project do?" in body["answer"]
    llm.assert_not_called()


def test_off_topic_skips_answer_and_returns_no_citations(monkeypatch, tmp_path) -> None:
    repo_id = "00000000-0000-0000-0000-000000000010"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "a" * 40,
        "chunker": "ast",
    }
    monkeypatch.setattr(
        router_module,
        "load_settings",
        lambda: type("SettingsStub", (), {"off_topic_distance": 0.8})(),
    )
    monkeypatch.setenv("DEBUG_TRACE", "1")
    monkeypatch.setattr(api, "_DEBUG_TRACE_DIR", tmp_path)
    monkeypatch.setattr(
        api,
        "retrieve_context",
        lambda *_args, **_kwargs: (
            [
                {
                    "id": "irrelevant",
                    "document": "code",
                    "distance": 0.99,
                    "metadata": {
                        "file_path": "src/main.py",
                        "start_line": 1,
                        "end_line": 1,
                    },
                }
            ],
            [],
            {
                "vector": True,
                "bm25": False,
                "hybrid": False,
                "rerank": False,
                "graph_expansion": False,
            },
        ),
    )
    monkeypatch.setattr(api, "answer", lambda *_args, **_kwargs: pytest.fail("answer called"))
    llm = Mock()
    monkeypatch.setattr(answer_module, "_ollama_chat_request", llm)

    response = client.post(
        "/ask", json={"repo_id": repo_id, "question": "What is the weather today?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "off_topic"
    assert body["route"] == "off_topic"
    assert body["citations"] == []
    assert body["retrieved_chunks"] == []
    assert "indexed repository" in body["answer"]
    assert "What does this project do?" in body["answer"]
    llm.assert_not_called()
    traces = list(tmp_path.glob("*.json"))
    assert len(traces) == 1
    trace = json.loads(traces[0].read_text(encoding="utf-8"))
    assert trace["route"] == "off_topic"
    assert trace["best_distance"] == 0.99


def test_overview_uses_selected_context_and_returns_citations(monkeypatch) -> None:
    repo_id = "00000000-0000-0000-0000-000000000011"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "b" * 40,
        "chunker": "ast",
    }
    overview_chunk = {
        "id": "readme",
        "document": "A library for example tasks.",
        "metadata": {"file_path": "README.md", "start_line": 1, "end_line": 2},
    }
    monkeypatch.setattr(api, "get_overview_context", lambda *_args, **_kwargs: [overview_chunk])

    def fake_answer(_question, _repository, **kwargs):
        assert kwargs["overview"] is True
        assert kwargs["context_chunks"] == [overview_chunk]
        return (
            {
                "answer": (
                    "General background\nA repository contains files.\n\n"
                    "In this repository\nThis is a library [1]."
                ),
                "status": "supported",
                "warnings": [],
                "citations": [
                    {"id": 1, "chunk_id": "readme", "file": "README.md", "start": 1, "end": 2}
                ],
            },
            [overview_chunk],
        )

    monkeypatch.setattr(api, "answer", fake_answer)

    response = client.post(
        "/ask", json={"repo_id": repo_id, "question": "What does this project do?"}
    )

    assert response.status_code == 200
    assert response.json()["route"] == "overview"
    assert response.json()["citations"][0]["file"] == "README.md"


def test_overview_plain_prose_auto_attaches_citations(monkeypatch) -> None:
    repo_id = "00000000-0000-0000-0000-000000000014"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "e" * 40,
        "chunker": "ast",
    }
    chunks = [
        {
            "id": "readme",
            "document": "A collaborative editor built with React and Vite.",
            "metadata": {"file_path": "README.md", "start_line": 1, "end_line": 2},
        },
        {
            "id": "package",
            "document": "The project uses Monaco and Yjs.",
            "metadata": {"file_path": "package.json", "start_line": 1, "end_line": 4},
        },
    ]
    raw = (
        "This is a collaborative editor built with React and Vite. "
        "The editor uses Monaco and Yjs."
    )
    monkeypatch.setattr(api, "get_overview_context", lambda *_args, **_kwargs: chunks)
    monkeypatch.setattr(
        api,
        "answer",
        lambda _question, _repository, **kwargs: (
            parse_response_or_fallback(
                raw,
                kwargs["context_chunks"],
                overview=kwargs["overview"],
            ),
            chunks,
        ),
    )

    response = client.post(
        "/ask", json={"repo_id": repo_id, "question": "What does this project do?"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partially_supported"
    assert [citation["file"] for citation in body["citations"]] == [
        "README.md",
        "package.json",
    ]
    assert all(citation["auto_attached"] for citation in body["citations"])
    assert body["warnings"] == [
        "Citations were attached automatically because the repository section "
        "had no citation markers."
    ]


def test_overview_plain_prose_without_attachable_terms_is_rejected(monkeypatch) -> None:
    repo_id = "00000000-0000-0000-0000-000000000015"
    api._repositories[repo_id] = {
        "repository": "owner/repo",
        "commit": "f" * 40,
        "chunker": "ast",
    }
    chunk = {
        "id": "readme",
        "document": "A repository summary source.",
        "metadata": {"file_path": "README.md", "start_line": 1, "end_line": 2},
    }
    raw = "This project contains a zorb engine."
    monkeypatch.setattr(api, "get_overview_context", lambda *_args, **_kwargs: [chunk])
    monkeypatch.setattr(
        api,
        "answer",
        lambda _question, _repository, **kwargs: (
            parse_response_or_fallback(
                raw,
                kwargs["context_chunks"],
                overview=kwargs["overview"],
            ),
            [chunk],
        ),
    )

    response = client.post(
        "/ask", json={"repo_id": repo_id, "question": "What does this project do?"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "rejected"
    assert response.json()["answer"] == "I couldn't build a summary from the retrieved files."
    assert response.json()["citations"] == []


def test_overview_saves_debug_trace_with_route(monkeypatch, tmp_path) -> None:
    repo_id = "00000000-0000-0000-0000-000000000013"
    api._repositories[repo_id] = {
        "repository": "Spandanmali/DevRoom",
        "commit": "d" * 40,
        "chunker": "ast",
    }
    overview_chunk = {
        "id": "readme",
        "document": "A collaborative coding application.",
        "metadata": {"file_path": "README.md", "start_line": 1, "end_line": 3},
    }
    monkeypatch.setenv("DEBUG_TRACE", "1")
    monkeypatch.setattr(api, "_DEBUG_TRACE_DIR", tmp_path)
    monkeypatch.setattr(
        api, "get_overview_context", lambda *_args, **_kwargs: [overview_chunk]
    )
    monkeypatch.setattr(
        api,
        "answer",
        lambda *_args, **_kwargs: (
            {
                "answer": "In this repository\nDevRoom is collaborative [1].",
                "status": "supported",
                "warnings": [],
                "citations": [
                    {
                        "id": 1,
                        "chunk_id": "readme",
                        "file": "README.md",
                        "start": 1,
                        "end": 3,
                    }
                ],
            },
            [overview_chunk],
        ),
    )

    response = client.post(
        "/ask", json={"repo_id": repo_id, "question": "what is devroom"}
    )

    assert response.status_code == 200
    traces = list(tmp_path.glob("*.json"))
    assert len(traces) == 1
    trace = json.loads(traces[0].read_text(encoding="utf-8"))
    assert trace["route"] == "overview"
    assert trace["overview_context_chunks"] == [
        {"id": "readme", "file": "README.md", "start": 1, "end": 3}
    ]


def test_overview_without_validated_citations_returns_fallback(
    monkeypatch, tmp_path
) -> None:
    repo_id = "00000000-0000-0000-0000-000000000012"
    api._repositories[repo_id] = {
        "repository": "owner/DevRoom",
        "commit": "c" * 40,
        "chunker": "ast",
    }
    overview_chunk = {
        "id": "readme",
        "document": "A repository summary source.",
        "metadata": {"file_path": "README.md", "start_line": 1, "end_line": 2},
    }
    monkeypatch.setattr(
        api,
        "get_overview_context",
        lambda *_args, **_kwargs: [overview_chunk],
    )
    monkeypatch.setenv("DEBUG_TRACE", "1")
    monkeypatch.setattr(api, "_DEBUG_TRACE_DIR", tmp_path)

    def fake_answer(*_args, **_kwargs):
        return (
            {
                "answer": "Unsupported generated summary.",
                "status": "supported",
                "warnings": [],
                "citations": [],
            },
            [overview_chunk],
        )

    monkeypatch.setattr(api, "answer", fake_answer)
    response = client.post(
        "/ask", json={"repo_id": repo_id, "question": "tell me about devroom"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "overview"
    assert body["status"] == "rejected"
    assert body["citations"] == []
    assert body["answer"] == "I couldn't build a summary from the retrieved files."
    traces = list(tmp_path.glob("*.json"))
    assert len(traces) == 1
    trace = json.loads(traces[0].read_text(encoding="utf-8"))
    assert trace["route"] == "overview"
    assert trace["rejection_reason"] == (
        "overview answer has no citation mapped to a valid indexed file"
    )
    assert trace["citation_validation"] == {
        "performed": True,
        "changed_answer": True,
        "reason": "overview answer has no citation mapped to a valid indexed file",
    }
