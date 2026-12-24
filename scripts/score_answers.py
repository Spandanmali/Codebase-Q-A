"""Score generated answers against a fixed set of indexed source targets."""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any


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
        "question": "What exceptions are raised when a request times out?",
        "expected_file": "src/requests/exceptions.py",
        "expected_text": "class Timeout",
    },
    {
        "number": 5,
        "repo_id": "psf/requests",
        "question": "Where is the Session class defined, and what does it do?",
        "expected_file": "src/requests/sessions.py",
        "expected_text": "class Session",
    },
    {
        "number": 6,
        "repo_id": "pallets/click",
        "question": "Where is the Command class defined, and what does it do?",
        "expected_file": "src/click/core.py",
        "expected_text": "class Command",
    },
    {
        "number": 7,
        "repo_id": "pallets/click",
        "question": "How does click handle prompts for user input?",
        "expected_file": "src/click/termui.py",
        "expected_text": "def prompt",
    },
    {
        "number": 8,
        "repo_id": "pallets/click",
        "question": "How does click parse command-line options?",
        "expected_file": "src/click/core.py",
        "expected_text": "def parse_args",
    },
    {
        "number": 9,
        "repo_id": "Spandanmali/DevRoom",
        "question": "Where is the Monaco editor connected to the Yjs document?",
        "expected_file": "client/src/components/Editor.jsx",
        "expected_text": "MonacoBinding",
    },
    {
        "number": 10,
        "repo_id": "Spandanmali/DevRoom",
        "question": "How is a new room created, on the server side?",
        "expected_file": "server/routes/rooms.js",
        "expected_text": "router.post",
    },
]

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


def _indexed_collection(client: Any, repo_id: str, embedding_model: str) -> Any:
    matches = []
    for summary in client.list_collections():
        metadata = summary.metadata or {}
        if (
            metadata.get("repo") == repo_id
            and metadata.get("embedding_model") == embedding_model
            and summary.count() > 0
        ):
            matches.append(client.get_collection(summary.name))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one non-empty indexed collection for {repo_id!r}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _target_is_indexed(collection: Any, expected_text: str) -> bool:
    documents = collection.get(include=["documents"]).get("documents") or []
    return any(expected_text in (document or "") for document in documents)


def _citation_noise(
    chunk: dict[str, Any], expected_file_is_cited: bool
) -> bool:
    metadata = chunk.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    start = metadata.get("start_line")
    end = metadata.get("end_line")
    if isinstance(start, int) and isinstance(end, int):
        tiny = end - start + 1 <= 3
    else:
        tiny = len(str(chunk.get("document") or "").splitlines()) <= 3

    file_path = str(metadata.get("file_path") or "").replace("\\", "/")
    path_parts = {part.casefold() for part in file_path.split("/")}
    test_or_docs = bool(path_parts & {"tests", "test", "docs", "doc"})
    return tiny or (test_or_docs and not expected_file_is_cited)


def _score_result(
    item: dict[str, str | int],
    answer_result: dict[str, Any],
    chunks: list[dict[str, Any]],
    target_is_indexed: bool,
) -> dict[str, Any]:
    expected_file = str(item["expected_file"])
    expected_text = str(item["expected_text"])
    chunk_by_id = {chunk.get("id"): chunk for chunk in chunks}
    citations = answer_result.get("citations", [])
    cited_chunks_by_id: dict[Any, dict[str, Any]] = {}
    for citation in citations:
        chunk_id = citation.get("chunk_id")
        if chunk_id in chunk_by_id:
            cited_chunks_by_id.setdefault(chunk_id, chunk_by_id[chunk_id])
    cited_chunks = list(cited_chunks_by_id.values())
    expected_file_is_cited = any(
        (chunk.get("metadata") or {}).get("file_path") == expected_file
        for chunk in cited_chunks
    )
    source_hit = any(
        (chunk.get("metadata") or {}).get("file_path") == expected_file
        and expected_text in str(chunk.get("document") or "")
        for chunk in cited_chunks
    )
    noise_count = sum(
        _citation_noise(chunk, expected_file_is_cited) for chunk in cited_chunks
    )
    warnings = answer_result.get("warnings", [])
    uncited_warnings = sum(
        "Missing inline citation marker" in str(warning) for warning in warnings
    )
    answer_text = str(answer_result.get("answer") or "")
    snippet_leak = bool(re.search(r"\bsnippet\s+\[?\d+\]?\b", answer_text, re.I))
    answer_status = str(answer_result.get("status", ""))
    status = answer_status if target_is_indexed else "TARGET NOT IN INDEX"

    score = 4 if source_hit else 0
    score += 2 if noise_count == 0 else 1 if noise_count == 1 else 0
    score += 2 if uncited_warnings == 0 else 1 if uncited_warnings == 1 else 0
    score += int(not snippet_leak)
    score += int(status in {"supported", "partially_supported"})

    return {
        "number": item["number"],
        "repo_id": item["repo_id"],
        "question": item["question"],
        "expected_file": expected_file,
        "expected_text": expected_text,
        "target_is_indexed": target_is_indexed,
        "source_hit": source_hit,
        "noise_count": noise_count,
        "uncited_warnings": uncited_warnings,
        "status": status,
        "answer_status": answer_status,
        "snippet_leak": snippet_leak,
        "answer_length_words": len(answer_text.split()),
        "auto_score": score,
        "answer": answer_text,
        "citations": [
            {
                "file": (chunk.get("metadata") or {}).get("file_path"),
                "start_line": (chunk.get("metadata") or {}).get("start_line"),
                "end_line": (chunk.get("metadata") or {}).get("end_line"),
            }
            for chunk in cited_chunks
        ],
        "warnings": warnings,
    }


def main() -> None:
    run_started = time.perf_counter()
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    sys.path.insert(1, str(project_root / "src"))
    os.environ["GENERATION_TEMPERATURE"] = "0"

    import chromadb

    from config import load_settings
    from generation.answer import answer, retrieve_context

    mode = os.environ.get("RETRIEVAL", "vector").strip().lower()
    if mode not in RETRIEVAL_MODES:
        raise ValueError(
            f"RETRIEVAL must be one of {', '.join(RETRIEVAL_MODES)}; got {mode!r}"
        )

    settings = load_settings()
    client = chromadb.PersistentClient(path=str(settings.index_dir))
    collections = {
        repo_id: _indexed_collection(client, repo_id, settings.embedding_model)
        for repo_id in sorted({str(item["repo_id"]) for item in QUESTIONS})
    }
    collection_metadata = {
        repo_id: {
            "commit": collection.metadata["commit"],
            "chunker": collection.metadata["chunker"],
        }
        for repo_id, collection in collections.items()
    }
    flags = RETRIEVAL_MODES[mode]
    rows = []

    for item in QUESTIONS:
        question_started = time.perf_counter()
        repo_id = str(item["repo_id"])
        metadata = collection_metadata[repo_id]
        chunks, retrieval_warnings, effective_flags = retrieve_context(
            str(item["question"]),
            repo_id,
            commit=metadata["commit"],
            chunker=metadata["chunker"],
            settings=settings,
            **flags,
        )
        answer_result, used_chunks = answer(
            str(item["question"]),
            repo_id,
            commit=metadata["commit"],
            chunker=metadata["chunker"],
            context_chunks=chunks,
            context_warnings=retrieval_warnings,
            effective_retrieval_flags=effective_flags,
        )
        row = _score_result(
                item,
                answer_result,
                used_chunks,
                _target_is_indexed(
                    collections[repo_id], str(item["expected_text"])
                ),
        )
        row["seconds"] = round(time.perf_counter() - question_started, 3)
        rows.append(row)

    numeric_fields = (
        "source_hit",
        "noise_count",
        "uncited_warnings",
        "snippet_leak",
        "answer_length_words",
        "auto_score",
    )
    averages = {
        field: statistics.mean(
            int(row[field]) if isinstance(row[field], bool) else row[field]
            for row in rows
        )
        for field in numeric_fields
    }
    report = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        "retrieval_mode": mode,
        "generation_model": settings.generation_model,
        "generation_temperature": 0.0,
        "generation_timeout_seconds": settings.generation_timeout_seconds,
        "whole_run_seconds": round(time.perf_counter() - run_started, 3),
        "commits": collection_metadata,
        "results": rows,
        "averages": averages,
    }
    output_path = project_root / "results" / f"score_answers_{date.today().isoformat()}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        "| # | Question | Source hit | Noise | Uncited warnings | Status | "
        "Snippet leak | Words | Score / 10 | Seconds |"
    )
    print("|---:|---|:---:|---:|---:|---|:---:|---:|---:|---:|")
    for row in rows:
        question = str(row["question"]).replace("|", "\\|")
        print(
            f"| {row['number']} | {question} | {row['source_hit']} | "
            f"{row['noise_count']} | {row['uncited_warnings']} | {row['status']} | "
            f"{row['snippet_leak']} | {row['answer_length_words']} | {row['auto_score']} | "
            f"{row['seconds']:.3f} |"
        )
    print("\nAverages")
    print("| Source hit | Noise | Uncited warnings | Snippet leak | Words | Score / 10 |")
    print("|---:|---:|---:|---:|---:|---:|")
    print(
        f"| {averages['source_hit']:.2f} | {averages['noise_count']:.2f} | "
        f"{averages['uncited_warnings']:.2f} | {averages['snippet_leak']:.2f} | "
        f"{averages['answer_length_words']:.2f} | {averages['auto_score']:.2f} |"
    )
    print(f"\nSaved report: {output_path}")


if __name__ == "__main__":
    main()
