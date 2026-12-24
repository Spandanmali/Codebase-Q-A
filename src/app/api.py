"""HTTP API for asynchronous repository indexing and repository-scoped Q&A."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

try:
    from generation.answer import (
        answer,
        get_overview_context,
        retrieve_context,
        trace_chunk_locations,
    )
    from generation.router import classify_question
    from indexing.pipeline import index_repo
    from ingestion.clone import _repository_url
except ModuleNotFoundError:
    from ..generation.answer import (
        answer,
        get_overview_context,
        retrieve_context,
        trace_chunk_locations,
    )
    from ..generation.router import classify_question
    from ..indexing.pipeline import index_repo
    from ..ingestion.clone import _repository_url

LOGGER = logging.getLogger(__name__)
MAX_QUESTION_LENGTH = 4_000
_DEBUG_TRACE_DIR = Path(__file__).resolve().parents[2] / "debug"
_SAFE_ERROR = re.compile(r"(?i)(?:[A-Za-z]:[\\/]|/)[^ ]+")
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
    # Backward-compatible API alias; graph expansion is not implemented.
    "hybrid+rerank+graph": {
        "vector": True,
        "bm25": True,
        "hybrid": True,
        "rerank": True,
        "graph_expansion": False,
    },
}


class IndexRequest(BaseModel):
    """Request to index one public GitHub repository."""

    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return _repository_url(value)


class AskRequest(BaseModel):
    """Question tied to a server-issued repository identifier."""

    model_config = ConfigDict(extra="forbid")
    repo_id: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("repo_id")
    @classmethod
    def validate_repo_id(cls, value: str) -> str:
        try:
            UUID(value)
        except ValueError as error:
            raise ValueError("repo_id must be a server-generated identifier") from error
        return value

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


app = FastAPI(title="Codebase Q&A API")
_jobs: dict[str, dict[str, Any]] = {}
_repositories: dict[str, dict[str, str]] = {}
_lock = threading.Lock()


def _retrieval_flags(mode: str | None) -> dict[str, bool]:
    if mode is None:
        return RETRIEVAL_MODES["vector"]
    flags = RETRIEVAL_MODES.get(mode)
    if flags is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "invalid X-Retrieval-Mode; valid values: "
                "vector, hybrid, hybrid+rerank "
                "(hybrid+rerank+graph is a backward-compatible alias for hybrid+rerank)"
            ),
        )
    return flags


def _public_error(message: str) -> str:
    """Keep implementation details and local filesystem paths out of responses."""
    return _SAFE_ERROR.sub("<local path>", message).splitlines()[0][:500]


def _run_index(job_id: str, url: str) -> None:
    started = time.perf_counter()
    with _lock:
        _jobs[job_id] = {"job_id": job_id, "status": "running"}
    try:
        stats = index_repo(url, chunker="ast", allow_local=False)
        commit = stats.get("commit")
        if not isinstance(commit, str) or not commit:
            raise RuntimeError("indexing did not produce a commit")
        repository = url.removeprefix("https://github.com/").removesuffix(".git")
        with _lock:
            _repositories[job_id] = {
                "repository": repository,
                "commit": commit,
                "chunker": "ast",
            }
            _jobs[job_id] = {
                "job_id": job_id,
                "repo_id": job_id,
                "status": "completed",
                "commit": commit,
                "stats": {key: value for key, value in stats.items() if key != "commit"},
                "stage_timings": {"index_ms": round((time.perf_counter() - started) * 1000, 3)},
            }
    except Exception as error:
        LOGGER.exception("repository indexing failed")
        with _lock:
            _jobs[job_id] = {
                "job_id": job_id,
                "status": "failed",
                "error": _public_error(str(error)) or "indexing failed",
                "stage_timings": {"index_ms": round((time.perf_counter() - started) * 1000, 3)},
            }


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _request: Request, error: RequestValidationError
) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _public_error(str(error))})


@app.post("/index", status_code=202)
def create_index_job(payload: IndexRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    job_id = str(uuid4())
    with _lock:
        _jobs[job_id] = {"job_id": job_id, "status": "queued"}
    background_tasks.add_task(_run_index, job_id, payload.url)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def get_status(job_id: str) -> dict[str, Any]:
    try:
        UUID(job_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail="job not found") from error
    with _lock:
        status = _jobs.get(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail="job not found")
    return status


def _retrieved_chunk(chunk: dict[str, Any], repository: str, commit: str) -> dict[str, Any]:
    metadata = chunk.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    file_path = metadata.get("file_path")
    safe_file = (
        file_path
        if isinstance(file_path, str)
        and not PurePath(file_path).is_absolute()
        and not PureWindowsPath(file_path).is_absolute()
        else "<unknown>"
    )
    text = chunk.get("document", "")
    context_header = metadata.get("context_header")
    if (
        isinstance(text, str)
        and isinstance(context_header, str)
        and text.startswith(f"{context_header}\n")
    ):
        text = text[len(context_header) + 1 :]
    return {
        "id": chunk.get("id"),
        "file": safe_file,
        "start": metadata.get("start_line"),
        "end": metadata.get("end_line"),
        "text": text,
        "repository": repository,
        "commit": commit,
    }


def _new_debug_trace(question: str, retrieval_mode: str | None) -> dict[str, Any]:
    return {
        "question": question,
        "retrieval_mode": retrieval_mode or "vector",
        "route": None,
        "best_distance": None,
        "overview_context_chunks": [],
        "retrieved_chunks_before_dedup": [],
        "retrieved_chunks_after_dedup": [],
        "final_prompt_chunks": [],
        "prompt_text": None,
        "raw_model_output": None,
        "rejection_reason": None,
        "validation": {
            "performed": False,
            "changed_answer": False,
            "reason": "not reached",
        },
        "citation_validation": {
            "performed": False,
            "changed_answer": False,
            "reason": "not run by the /ask flow",
        },
        "support_check": {
            "performed": False,
            "changed_answer": False,
            "reason": "not run by the /ask flow",
        },
        "final_answer": None,
    }


def _save_debug_trace(trace: dict[str, Any] | None) -> None:
    if trace is None:
        return
    try:
        _DEBUG_TRACE_DIR.mkdir(parents=True, exist_ok=True)
        trace_path = _DEBUG_TRACE_DIR / f"ask-{uuid4()}.json"
        trace_path.write_text(
            json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        LOGGER.exception("failed to save /ask debug trace")


def _fixed_route_answer(route: str, repository: str) -> dict[str, Any]:
    if route == "greeting":
        message = (
            f"Hi! I'm your repository assistant for {repository}. "
            'Try asking: "What does this project do?", "Where is a feature implemented?", '
            'or "What does a particular file do?"'
        )
        return {"answer": message, "status": "supported", "warnings": [], "citations": []}
    message = (
        f"Sorry, I can answer questions about the indexed repository {repository}, "
        'but not unrelated topics. Try asking: "What does this project do?", '
        '"Where is a feature implemented?", or "What does a particular file do?"'
    )
    return {"answer": message, "status": "off_topic", "warnings": [], "citations": []}


@app.post("/ask")
def ask_question(
    payload: AskRequest,
    retrieval_mode: str | None = Header(default=None, alias="X-Retrieval-Mode"),
) -> dict[str, Any]:
    debug_trace = (
        _new_debug_trace(payload.question, retrieval_mode)
        if os.environ.get("DEBUG_TRACE") == "1"
        else None
    )
    started = time.perf_counter()
    try:
        retrieval_flags = _retrieval_flags(retrieval_mode)
        with _lock:
            repository_info = _repositories.get(payload.repo_id)
        if repository_info is None:
            raise HTTPException(status_code=404, detail="unknown repo_id")

        answer_kwargs: dict[str, Any] = {
            "commit": repository_info["commit"],
            "chunker": repository_info["chunker"],
            **retrieval_flags,
        }
        if debug_trace is not None:
            answer_kwargs["debug_trace"] = debug_trace
        try:
            route = classify_question(
                payload.question,
                None,
                repository_name=repository_info["repository"],
            )
            best_distance: float | None = None
            if debug_trace is not None:
                debug_trace["route"] = route
                debug_trace["best_distance"] = best_distance
            chunks: list[dict[str, Any]] = []
            if route == "greeting":
                answer_result = _fixed_route_answer(
                    route, repository_info["repository"]
                )
            elif route == "overview":
                overview_chunks = get_overview_context(
                    repository_info["repository"],
                    commit=repository_info["commit"],
                    chunker=repository_info["chunker"],
                )
                if debug_trace is not None:
                    debug_trace["overview_context_chunks"] = trace_chunk_locations(
                        overview_chunks
                    )
                answer_result, chunks = answer(
                    payload.question,
                    repository_info["repository"],
                    context_chunks=overview_chunks,
                    context_warnings=[],
                    overview=True,
                    **answer_kwargs,
                )
            else:
                retrieval_kwargs = {
                    key: value
                    for key, value in answer_kwargs.items()
                    if key != "debug_trace"
                }
                retrieved_chunks, retrieval_warnings, effective_flags = retrieve_context(
                    payload.question,
                    repository_info["repository"],
                    **retrieval_kwargs,
                )
                distances = [
                    chunk["distance"]
                    for chunk in retrieved_chunks
                    if isinstance(chunk.get("distance"), (int, float))
                ]
                best_distance = min(distances) if distances else None
                route = classify_question(
                    payload.question,
                    best_distance,
                    repository_name=repository_info["repository"],
                )
                if debug_trace is not None:
                    debug_trace["route"] = route
                    debug_trace["best_distance"] = best_distance
                if route == "off_topic":
                    answer_result = _fixed_route_answer(
                        route, repository_info["repository"]
                    )
                else:
                    answer_kwargs.update(
                        context_chunks=retrieved_chunks,
                        context_warnings=retrieval_warnings,
                        effective_retrieval_flags=effective_flags,
                    )
                    answer_result, chunks = answer(
                        payload.question,
                        repository_info["repository"],
                        **answer_kwargs,
                    )
            if debug_trace is not None:
                if route in {"greeting", "off_topic"}:
                    debug_trace["retrieval_flags"] = retrieval_flags
                    debug_trace["effective_retrieval_flags"] = retrieval_flags
                if answer_result.get("status") == "rejected":
                    validation = debug_trace.get("validation")
                    if isinstance(validation, dict):
                        reason = validation.get("reason")
                        if isinstance(reason, str):
                            debug_trace["rejection_reason"] = reason
                debug_trace["final_answer"] = answer_result["answer"]
        except ValueError as error:
            raise HTTPException(status_code=400, detail=_public_error(str(error))) from error
        except Exception as error:
            LOGGER.exception("question answering failed")
            raise HTTPException(status_code=500, detail="question answering failed") from error

        safe_chunks = [
            _retrieved_chunk(chunk, repository_info["repository"], repository_info["commit"])
            for chunk in chunks
        ]
        safe_chunks_by_id = {chunk["id"]: chunk for chunk in safe_chunks}
        citations = []
        cited_ids = set()
        for citation in answer_result.get("citations", []):
            chunk_id = citation.get("chunk_id")
            chunk = safe_chunks_by_id.get(chunk_id)
            if chunk is None:
                raise RuntimeError("answer citation does not match a retrieved chunk")
            cited_ids.add(chunk_id)
            citations.append(
                {
                    "id": chunk_id,
                    "marker": citation["id"],
                    "file": chunk["file"],
                    "start": chunk["start"],
                    "end": chunk["end"],
                    "auto_attached": bool(citation.get("auto_attached")),
                    "status": (
                        "valid" if chunk["file"] != "<unknown>" else "invalid_file"
                    ),
                }
            )
        cited_chunks = []
        seen_cited_ids = set()
        for chunk in safe_chunks:
            chunk_id = chunk["id"]
            if chunk_id in cited_ids and chunk_id not in seen_cited_ids:
                cited_chunks.append(chunk)
                seen_cited_ids.add(chunk_id)
        also_retrieved = [chunk for chunk in safe_chunks if chunk["id"] not in cited_ids]
        has_valid_overview_citation = any(
            citation["status"] == "valid" for citation in citations
        )
        if route == "overview":
            if debug_trace is not None:
                debug_trace["citation_validation"] = {
                    "performed": True,
                    "changed_answer": not has_valid_overview_citation,
                    "reason": (
                        None
                        if has_valid_overview_citation
                        else "overview answer has no citation mapped to a valid indexed file"
                    ),
                }
            if not has_valid_overview_citation:
                rejection_reason = (
                    "overview answer has no citation mapped to a valid indexed file"
                )
                if debug_trace is not None:
                    debug_trace["rejection_reason"] = rejection_reason
                answer_result["answer"] = (
                    "I couldn't build a summary from the retrieved files."
                )
                answer_result["status"] = "rejected"
        if debug_trace is not None:
            debug_trace["final_answer"] = answer_result["answer"]
        return {
            "answer": answer_result["answer"],
            "status": answer_result.get("status", "supported"),
            "route": route,
            "warnings": answer_result.get("warnings", []),
            "citations": citations,
            "retrieved_chunks": cited_chunks,
            "also_retrieved": also_retrieved,
            "stage_timings": {"ask_ms": round((time.perf_counter() - started) * 1000, 3)},
        }
    finally:
        _save_debug_trace(debug_trace)
