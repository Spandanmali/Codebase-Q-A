"""Streamlit UI for repository indexing and codebase questions."""

from __future__ import annotations

import json
import os
import time
from pathlib import PurePosixPath
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

API_URL = os.environ.get("CODEBASE_QNA_API_URL", "http://127.0.0.1:8000").rstrip("/")
POLL_INTERVAL_SECONDS = 1.0
POLL_TIMEOUT_SECONDS = 30 * 60

RETRIEVAL_MODES = {
    "Vector": "vector",
    "Hybrid": "hybrid",
    "Hybrid + rerank": "hybrid+rerank",
}

RETRIEVAL_MODE_HELP = {
    "Vector": "Dense semantic search over repository chunks.",
    "Hybrid": "Combines vector search with BM25 keyword search.",
    "Hybrid + rerank": "Combines hybrid search, then reranks the candidates.",
}


class APIError(RuntimeError):
    """Raised when the FastAPI backend cannot complete a request."""


def _request(
    method: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    request_headers = {"Accept": "application/json", **(headers or {})}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request_headers["Content-Type"] = "application/json"

    request = Request(
        f"{API_URL}{path}",
        data=data,
        headers=request_headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=180) as response:
            raw = response.read()
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(detail)
            detail = str(parsed.get("detail", detail))
        except json.JSONDecodeError:
            detail = detail.strip() or error.reason
        raise APIError(f"Backend returned HTTP {error.code}: {detail}") from error
    except (OSError, URLError, TimeoutError) as error:
        raise APIError(f"Could not reach the FastAPI backend at {API_URL}: {error}") from error

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as error:
        raise APIError("The backend returned invalid JSON.") from error
    if not isinstance(result, dict):
        raise APIError("The backend returned an unexpected response.")
    return result


def start_indexing(repository_url: str) -> str:
    """Start indexing and return the server-issued job identifier."""
    response = _request("POST", "/index", payload={"url": repository_url})
    job_id = response.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        raise APIError("The backend did not return an indexing job ID.")
    return job_id


def get_index_status(job_id: str) -> dict[str, Any]:
    """Read the current status for an indexing job."""
    return _request("GET", f"/status/{job_id}")


def ask_backend(repo_id: str, question: str, retrieval_mode: str) -> dict[str, Any]:
    """Ask the backend while preserving compatibility with its current schema."""
    return _request(
        "POST",
        "/ask",
        payload={"repo_id": repo_id, "question": question},
        headers={"X-Retrieval-Mode": retrieval_mode},
    )


def _language_for(file_path: str) -> str:
    suffix = PurePosixPath(file_path).suffix.lower()
    return {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "jsx",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".java": "java",
        ".go": "go",
        ".rs": "rust",
        ".c": "c",
        ".h": "c",
        ".cpp": "cpp",
        ".cs": "csharp",
        ".json": "json",
        ".md": "markdown",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".html": "html",
        ".css": "css",
        ".sql": "sql",
    }.get(suffix, "text")


def _citation_chunks(response: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    citations = response.get("citations")
    chunks = response.get("retrieved_chunks")
    if not isinstance(citations, list) or not isinstance(chunks, list):
        return []
    chunks_by_id = {
        chunk.get("id"): chunk
        for chunk in chunks
        if isinstance(chunk, dict) and isinstance(chunk.get("id"), str)
    }
    result: list[tuple[dict[str, Any], dict[str, Any]]] = []
    result_indexes: dict[str, int] = {}
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        chunk = chunks_by_id.get(citation.get("chunk_id", citation.get("id")))
        if chunk is None:
            continue
        chunk_id = chunk["id"]
        result_index = result_indexes.get(chunk_id)
        if result_index is None:
            result_indexes[chunk_id] = len(result)
            result.append((citation, chunk))
        else:
            existing_citation, _ = result[result_index]
            if (
                existing_citation.get("auto_attached") is True
                and citation.get("auto_attached") is not True
            ):
                result[result_index] = (citation, chunk)
    return result


def _render_citations(response: dict[str, Any], st: Any) -> None:
    citation_chunks = _citation_chunks(response)
    if not citation_chunks:
        return
    st.subheader("Cited chunks")
    for index, (citation, chunk) in enumerate(citation_chunks, start=1):
        file_path = str(citation.get("file") or chunk.get("file") or "<unknown>")
        start = citation.get("start", "?")
        end = citation.get("end", start)
        marker = citation.get("marker", citation.get("id", index))
        auto_attached = citation.get("auto_attached") is True
        label = (
            f"{file_path}:{start}-{end}"
            if auto_attached
            else f"[{marker}] {file_path}:{start}-{end}"
        )
        with st.expander(label):
            if auto_attached:
                st.caption("auto-attached")
            text = chunk.get("text")
            st.code(
                text if isinstance(text, str) else "",
                language=_language_for(file_path),
                line_numbers=True,
            )


def _render_also_retrieved(response: dict[str, Any], st: Any) -> None:
    chunks = response.get("also_retrieved")
    if not isinstance(chunks, list) or not chunks:
        return
    with st.expander(f"Also retrieved ({len(chunks)})", expanded=False):
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            file_path = str(chunk.get("file") or "<unknown>")
            start = chunk.get("start", "?")
            end = chunk.get("end", start)
            st.markdown(f"**{file_path}:{start}-{end}**")
            text = chunk.get("text")
            st.code(
                text if isinstance(text, str) else "",
                language=_language_for(file_path),
                line_numbers=True,
            )


def _render_answer_status(response: dict[str, Any], st: Any) -> None:
    status = response.get("status")
    if response.get("route") in {"greeting", "off_topic"}:
        return
    if isinstance(status, str):
        st.caption(f"Status: {status}")
    warnings = response.get("warnings")
    if isinstance(warnings, list) and warnings:
        st.warning("Some claims have no citation")
        for warning in warnings:
            if isinstance(warning, str):
                st.caption(warning)


def _index_repository(repository_url: str, st: Any) -> None:
    job_id = start_indexing(repository_url)
    progress = st.progress(0, text="Queued for indexing...")
    status_area = st.empty()
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status = get_index_status(job_id)
        state = status.get("status")
        if state == "completed":
            progress.progress(100, text="Indexing complete")
            stats = status.get("stats")
            if isinstance(stats, dict):
                status_area.success(f"Indexed {repository_url} ({status.get('commit', '')[:12]})")
                st.session_state.repo_id = status.get("repo_id", job_id)
                st.session_state.index_stats = stats
            else:
                status_area.success("Indexing complete.")
                st.session_state.repo_id = status.get("repo_id", job_id)
            return
        if state == "failed":
            progress.empty()
            error = status.get("error", "indexing failed")
            raise APIError(str(error))
        progress.progress(
            10 if state == "queued" else 60,
            text=f"Indexing ({state or 'unknown'})...",
        )
        time.sleep(POLL_INTERVAL_SECONDS)
    raise APIError("Indexing timed out while waiting for the backend.")


def main() -> None:
    """Render the Streamlit application."""
    import streamlit as st

    st.set_page_config(page_title="Codebase Q&A", page_icon="🔎", layout="wide")
    st.title("Codebase Q&A")
    st.caption(f"FastAPI backend: `{API_URL}`")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "repo_id" not in st.session_state:
        st.session_state.repo_id = None

    with st.sidebar:
        st.header("Retrieval")
        with st.expander("Advanced: retrieval mode", expanded=False):
            mode_label = st.radio(
                "Retrieval mode",
                list(RETRIEVAL_MODES),
                index=0,
                help=(
                    "The selected mode is sent as X-Retrieval-Mode for backend "
                    "implementations that support it."
                ),
            )
            for label, help_text in RETRIEVAL_MODE_HELP.items():
                st.caption(f"{label}: {help_text}")
        retrieval_mode = RETRIEVAL_MODES[mode_label]
        st.divider()
        st.header("Repository")
        st.caption("Index a public GitHub repository before asking questions.")
        repository_url = st.text_input(
            "GitHub URL",
            placeholder="https://github.com/owner/repository",
        )
        if st.button("Index repository", type="primary", disabled=not repository_url.strip()):
            try:
                _index_repository(repository_url.strip(), st)
                st.session_state.messages = []
            except APIError as error:
                st.error(str(error))

        if st.session_state.repo_id:
            st.success(f"Ready: `{st.session_state.repo_id}`")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                _render_answer_status(message["response"], st)
                _render_citations(message["response"], st)
                _render_also_retrieved(message["response"], st)

    question = st.chat_input(
        "Ask about the indexed repository...",
        disabled=not bool(st.session_state.repo_id),
    )
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner(f"Searching with {mode_label}..."):
                try:
                    response = ask_backend(
                        st.session_state.repo_id,
                        question,
                        retrieval_mode,
                    )
                except APIError as error:
                    st.error(str(error))
                else:
                    answer = response.get("answer")
                    if not isinstance(answer, str):
                        st.error("The backend response did not contain an answer.")
                    else:
                        st.markdown(answer)
                        _render_answer_status(response, st)
                        _render_citations(response, st)
                        _render_also_retrieved(response, st)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer, "response": response}
                        )


if __name__ == "__main__":
    main()
