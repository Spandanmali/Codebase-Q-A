"""Deterministic validation of answer citations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any


def _citation_location(citation: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    return citation.get("file"), citation.get("start"), citation.get("end")


def _chunk_location(chunk: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    metadata = chunk.get("metadata")
    if not isinstance(metadata, Mapping):
        return None, None, None
    return (
        metadata.get("file_path"),
        metadata.get("start_line"),
        metadata.get("end_line"),
    )


def _repository_identity(value: Mapping[str, Any]) -> tuple[Any, Any]:
    metadata = value.get("metadata")
    source = metadata if isinstance(metadata, Mapping) else value
    return (
        source.get("repo", source.get("repository")),
        source.get("commit"),
    )


def _normalise_file_path(file_path: str) -> str:
    return PurePosixPath(file_path.replace("\\", "/")).as_posix()


def _path_inside_repository(repo: Path, file_path: str) -> Path | None:
    if not file_path or Path(file_path).is_absolute():
        return None
    candidate = (repo / Path(file_path)).resolve()
    try:
        candidate.relative_to(repo)
    except ValueError:
        return None
    return candidate


def validate_citations(
    answer_json: Mapping[str, Any],
    repo_path: str | Path,
    retrieved_chunks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return status for every citation and the percentage that is valid.

    ``repo_path`` must be the checkout matching the repository and commit from
    which ``retrieved_chunks`` were created. Citation validity is limited to
    file existence, line bounds, and overlap with retrieved context; it does
    not assess whether the cited code supports the answer.
    """
    repo = Path(repo_path).resolve()
    citations = answer_json.get("citations", [])
    if not isinstance(citations, list):
        citations = [citations]

    chunk_locations: list[tuple[str, int, int, tuple[Any, Any]]] = []
    for chunk in retrieved_chunks:
        if not isinstance(chunk, Mapping):
            continue
        file_path, start, end = _chunk_location(chunk)
        if (
            isinstance(file_path, str)
            and isinstance(start, int)
            and not isinstance(start, bool)
            and isinstance(end, int)
            and not isinstance(end, bool)
        ):
            chunk_locations.append(
                (_normalise_file_path(file_path), start, end, _repository_identity(chunk))
            )

    results: list[dict[str, Any]] = []
    valid_count = 0
    for citation in citations:
        if not isinstance(citation, Mapping):
            results.append({"citation": citation, "status": "invalid_range"})
            continue

        file_path, start, end = _citation_location(citation)
        status = "invalid_range"
        resolved_file = (
            _path_inside_repository(repo, file_path) if isinstance(file_path, str) else None
        )
        if resolved_file is None or not resolved_file.is_file():
            status = "invalid_file"
        elif (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start < 1
            or end < start
        ):
            status = "invalid_range"
        else:
            line_count = len(resolved_file.read_text(encoding="utf-8").splitlines())
            if end > line_count:
                status = "invalid_range"
            else:
                citation_identity = _repository_identity(citation)
                normalized_file = _normalise_file_path(file_path)
                matching_chunks = [
                    (chunk_start, chunk_end, chunk_identity)
                    for chunk_file, chunk_start, chunk_end, chunk_identity in chunk_locations
                    if chunk_file == normalized_file
                    and chunk_start <= end
                    and start <= chunk_end
                ]
                if matching_chunks and all(
                    (
                        not citation_identity[0]
                        or not chunk_identity[0]
                        or citation_identity[0] == chunk_identity[0]
                    )
                    and (
                        not citation_identity[1]
                        or not chunk_identity[1]
                        or citation_identity[1] == chunk_identity[1]
                    )
                    for _, _, chunk_identity in matching_chunks
                ):
                    status = "valid"
                else:
                    status = "not_in_context"

        result = dict(citation)
        result["status"] = status
        results.append(result)
        if status == "valid":
            valid_count += 1

    validity_percentage = (valid_count / len(results) * 100) if results else 100.0
    return {
        "citations": results,
        "validity_percentage": validity_percentage,
    }


__all__ = ["validate_citations"]
