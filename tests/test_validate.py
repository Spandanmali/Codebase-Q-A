from pathlib import Path

from generation.validate import validate_citations


def _chunks() -> list[dict[str, object]]:
    return [
        {
            "metadata": {
                "file_path": "src/example.py",
                "start_line": 2,
                "end_line": 4,
            }
        }
    ]


def _answer(*citations: dict[str, object]) -> dict[str, object]:
    return {"answer": "answer", "citations": list(citations)}


def test_validate_citations_accepts_existing_overlapping_range(tmp_path: Path) -> None:
    source = tmp_path / "src" / "example.py"
    source.parent.mkdir()
    source.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    result = validate_citations(
        _answer({"file": "src/example.py", "start": 3, "end": 4}), tmp_path, _chunks()
    )

    assert result["citations"][0]["status"] == "valid"
    assert result["validity_percentage"] == 100.0


def test_validate_citations_reports_missing_file(tmp_path: Path) -> None:
    result = validate_citations(
        _answer({"file": "missing.py", "start": 1, "end": 1}), tmp_path, _chunks()
    )

    assert result["citations"][0]["status"] == "invalid_file"


def test_validate_citations_reports_invalid_range(tmp_path: Path) -> None:
    source = tmp_path / "src" / "example.py"
    source.parent.mkdir()
    source.write_text("one\ntwo\n", encoding="utf-8")

    result = validate_citations(
        _answer({"file": "src/example.py", "start": 2, "end": 3}), tmp_path, _chunks()
    )

    assert result["citations"][0]["status"] == "invalid_range"


def test_validate_citations_reports_range_outside_context(tmp_path: Path) -> None:
    source = tmp_path / "src" / "example.py"
    source.parent.mkdir()
    source.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    result = validate_citations(
        _answer({"file": "src/example.py", "start": 1, "end": 1}), tmp_path, _chunks()
    )

    assert result["citations"][0]["status"] == "not_in_context"


def test_validate_citations_rejects_path_traversal(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.py"
    outside.write_text("secret\n", encoding="utf-8")

    result = validate_citations(
        _answer({"file": "../outside.py", "start": 1, "end": 1}), tmp_path, _chunks()
    )

    assert result["citations"][0]["status"] == "invalid_file"


def test_validate_citations_rejects_citation_from_another_repo(tmp_path: Path) -> None:
    source = tmp_path / "src" / "example.py"
    source.parent.mkdir()
    source.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    chunks = [
        {
            "metadata": {
                "file_path": "src/example.py",
                "start_line": 2,
                "end_line": 4,
                "repo": "owner/repository",
                "commit": "a" * 40,
            }
        }
    ]
    result = validate_citations(
        _answer(
            {
                "file": "src/example.py",
                "start": 2,
                "end": 2,
                "repo": "other/repository",
                "commit": "b" * 40,
            }
        ),
        tmp_path,
        chunks,
    )

    assert result["citations"][0]["status"] == "not_in_context"
