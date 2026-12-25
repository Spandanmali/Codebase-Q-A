import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.chunking.ast_chunker import (
    _merge_short_adjacent_chunks,
    chunk_file,
    chunk_javascript,
    chunk_python,
)
from src.chunking.fixed import chunk_fixed
from src.chunking.models import Chunk
from src.app.api import _retrieved_chunk

REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNK_FILE_SCRIPT = """
import sys
from pathlib import Path
from chunking import chunk_file

for path in map(Path, sys.argv[1:]):
    chunks = chunk_file(path, path.read_text(encoding="utf-8"))
    assert chunks
"""


def _run_chunk_file_in_subprocess(*file_paths: Path) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(REPO_ROOT / "src"), environment.get("PYTHONPATH")))
    )
    return subprocess.run(
        [sys.executable, "-c", CHUNK_FILE_SCRIPT, *(str(path) for path in file_paths)],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_chunk_fixed_empty_file_returns_no_chunks(tmp_path: Path) -> None:
    assert chunk_fixed(tmp_path / "empty.py", "") == []


def test_chunk_fixed_shorter_than_window_returns_one_chunk(tmp_path: Path) -> None:
    file_path = tmp_path / "short.py"
    chunks = chunk_fixed(file_path, "one\ntwo\n", lines=60, overlap=10)

    assert chunks == [
        Chunk(
            id=f"fixed:{file_path}:1-2",
            file_path=str(file_path),
            start_line=1,
            end_line=2,
            text="one\ntwo\n",
            language=None,
            chunker="fixed",
            symbol_name=None,
            symbol_type=None,
            parent_class=None,
            docstring=None,
        )
    ]


def test_chunk_fixed_large_overlap_still_makes_progress() -> None:
    content = "".join(f"line {number}\n" for number in range(1, 6))

    chunks = chunk_fixed("example.py", content, lines=3, overlap=3)

    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == [
        (1, 3),
        (2, 4),
        (3, 5),
    ]


def test_chunk_fixed_ids_are_unique_and_stable() -> None:
    content = "".join(f"line {number}\n" for number in range(1, 7))

    chunks = chunk_fixed("src/example.py", content, lines=3, overlap=1)

    assert [chunk.id for chunk in chunks] == [
        "fixed:src/example.py:1-3",
        "fixed:src/example.py:3-5",
        "fixed:src/example.py:5-6",
    ]
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_chunk_fixed_rejects_invalid_window_values() -> None:
    with pytest.raises(ValueError, match="lines"):
        chunk_fixed("example.py", "content", lines=0)
    with pytest.raises(ValueError, match="overlap"):
        chunk_fixed("example.py", "content", overlap=-1)


def test_chunk_python_preserves_lines_and_structural_metadata() -> None:
    content = '''import os

@decorator
async def top_level():
    \"\"\"top docstring\"\"\"
    def nested():
        return 1
    return nested()

class Outer:
    \"\"\"class docstring\"\"\"
    CONSTANT = 1

    @decorator
    async def method(self):
        return 2

    class Inner:
        VALUE = 3

    def second(self):
        return 4
'''
    chunks = chunk_python("sample.py", content)
    source_lines = content.splitlines()
    covered = [
        line_number
        for chunk in chunks
        for line_number in range(chunk.start_line, chunk.end_line + 1)
        if source_lines[line_number - 1].strip()
    ]
    non_blank = {
        line_number
        for line_number, line in enumerate(source_lines, start=1)
        if line.strip()
    }

    assert set(covered) == non_blank
    assert len(covered) == len(set(covered))
    assert all(chunk.chunker == "ast" for chunk in chunks)
    assert next(chunk for chunk in chunks if chunk.symbol_name == "top_level").start_line == 3
    method = next(chunk for chunk in chunks if chunk.symbol_name == "method")
    assert method.symbol_type == "method"
    assert method.parent_class == "Outer"
    assert method.start_line == 14
    assert method.docstring is None
    outer = next(chunk for chunk in chunks if chunk.symbol_name == "Outer")
    assert outer.end_line == 11
    assert outer.docstring == '"""class docstring"""'
    assert any(chunk.symbol_type == "class_body" for chunk in chunks)
    assert not any(chunk.symbol_name == "nested" for chunk in chunks)


def test_chunk_python_syntax_errors_fall_back_to_fixed(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        chunks = chunk_python("broken.py", "def broken(:\n    pass\n")

    assert chunks
    assert all(chunk.chunker == "fixed" for chunk in chunks)
    assert "Could not parse Python file" in caplog.text


def test_chunk_python_splits_large_symbols_at_statement_boundaries() -> None:
    content = "def large():\n" + "".join(
        f"    value_{number} = {number:030d}\n" for number in range(200)
    )

    chunks = chunk_python("large.py", content)
    large_chunks = [chunk for chunk in chunks if chunk.symbol_name == "large"]

    assert len(large_chunks) > 1
    assert "".join(
        chunk.text.removeprefix(f"{chunk.context_header}\n")
        for chunk in large_chunks
    ) == content
    assert all(len(chunk.text) / 4 <= 400 for chunk in large_chunks)
    assert all(chunk.context == "def large():" for chunk in large_chunks)
    assert len({chunk.id for chunk in large_chunks}) == len(large_chunks)
    assert all(chunk.context_header for chunk in large_chunks)
    assert all(
        content.splitlines(keepends=True)[chunk.start_line - 1].startswith("    value_")
        or chunk.start_line == 1
        for chunk in large_chunks
    )


def test_chunk_python_splits_large_statement_by_lines() -> None:
    content = "def large_list():\n    values = [\n" + "".join(
        f"        {number:030d},\n" for number in range(200)
    ) + "    ]\n"

    chunks = chunk_python("large-list.py", content)
    large_chunks = [chunk for chunk in chunks if chunk.symbol_name == "large_list"]

    assert len(large_chunks) > 1
    assert "".join(
        chunk.text.removeprefix(f"{chunk.context_header}\n")
        for chunk in large_chunks
    ) == content
    assert [chunk.start_line for chunk in large_chunks] == sorted(
        chunk.start_line for chunk in large_chunks
    )


def test_chunk_python_keeps_30_line_function_together() -> None:
    content = "def short():\n" + "".join(
        f"    value_{number} = {number}\n" for number in range(29)
    )

    chunks = chunk_python(
        "sample.py", content, chunk_max_lines=45, chunk_max_tokens=400
    )
    function_chunks = [chunk for chunk in chunks if chunk.symbol_name == "short"]

    assert len(function_chunks) == 1
    assert function_chunks[0].start_line == 1
    assert function_chunks[0].end_line == 30
    assert function_chunks[0].text == content
    assert ":part" not in function_chunks[0].id


def test_chunk_python_splits_122_line_function_with_headers_and_real_lines() -> None:
    content = (
        "def long_function():\n"
        '    """The docstring remains with the function signature."""\n'
        + "".join(
            f"    value_{number:03d} = {number}\n" for number in range(120)
        )
    )
    source_lines = content.splitlines(keepends=True)

    chunks = chunk_python(
        "src/example.py",
        content,
        chunk_max_lines=45,
        chunk_max_tokens=400,
    )
    function_chunks = [chunk for chunk in chunks if chunk.symbol_name == "long_function"]

    assert len(source_lines) == 122
    assert len(function_chunks) > 1
    assert len({chunk.id for chunk in function_chunks}) == len(function_chunks)
    assert function_chunks[0].start_line == 1
    assert function_chunks[0].end_line >= 2
    assert '"""The docstring remains with the function signature."""' in (
        function_chunks[0].text
    )
    for index, chunk in enumerate(function_chunks, start=1):
        assert chunk.context_header == (
            f"# src/example.py :: long_function "
            f"(part {index} of {len(function_chunks)})"
        )
        assert chunk.text.startswith(f"{chunk.context_header}\n")
        assert len(chunk.text) / 4 <= 400
        assert chunk.end_line - chunk.start_line + 1 <= 45
        assert chunk.text.removeprefix(f"{chunk.context_header}\n") == "".join(
            source_lines[chunk.start_line - 1 : chunk.end_line]
        )
    assert "".join(
        chunk.text.removeprefix(f"{chunk.context_header}\n")
        for chunk in function_chunks
    ) == content


def _assert_function_chunks_cover_source(
    chunks: list[Chunk],
    content: str,
    max_lines: int = 45,
    max_tokens: int = 400,
) -> None:
    source_lines = content.splitlines(keepends=True)
    function_chunks = [chunk for chunk in chunks if chunk.symbol_name]

    assert function_chunks
    assert "".join(
        chunk.text.removeprefix(f"{chunk.context_header}\n")
        for chunk in function_chunks
    ) == content
    assert {
        line_number
        for chunk in function_chunks
        for line_number in range(chunk.start_line, chunk.end_line + 1)
    } == set(range(1, len(source_lines) + 1))
    for index, chunk in enumerate(function_chunks, start=1):
        assert chunk.context_header == (
            f"# {chunk.file_path} :: {chunk.symbol_name} "
            f"(part {index} of {len(function_chunks)})"
        )
        assert chunk.text.startswith(f"{chunk.context_header}\n")
        assert chunk.end_line - chunk.start_line + 1 <= max_lines
        assert len(chunk.text) / 4 <= max_tokens


def test_chunk_python_splits_docstring_larger_than_token_limit() -> None:
    docstring_lines = "".join(
        f"    Documentation line {number:03d} with several words here.\n"
        for number in range(100)
    )
    content = (
        "def documented():\n"
        '    """\n'
        + docstring_lines
        + '    """\n'
        "    return 1\n"
    )
    docstring = content.split('"""', 2)[1]
    assert len(docstring) / 4 > 400

    chunks = chunk_python(
        "documented.py", content, chunk_max_lines=45, chunk_max_tokens=400
    )

    _assert_function_chunks_cover_source(chunks, content)
    function_chunks = [chunk for chunk in chunks if chunk.symbol_name == "documented"]
    assert function_chunks[0].context == "def documented():"


def test_chunk_python_splits_100_line_function_signature() -> None:
    parameters = "".join(
        f"    parameter_{number:03d}: int,\n" for number in range(100)
    )
    content = (
        "def long_signature(\n"
        + parameters
        + "):\n"
        "    return parameter_000\n"
    )
    signature = content[: content.index("):") + 2]

    chunks = chunk_python(
        "long-signature.py", content, chunk_max_lines=45, chunk_max_tokens=400
    )

    _assert_function_chunks_cover_source(chunks, content)
    function_chunks = [
        chunk for chunk in chunks if chunk.symbol_name == "long_signature"
    ]
    assert function_chunks[0].context == signature


def test_chunk_python_splits_single_line_longer_than_token_limit() -> None:
    content = 'def long_line():\n    value = "' + ("x" * 3000) + '"\n'

    chunks = chunk_python(
        "long-line.py", content, chunk_max_lines=45, chunk_max_tokens=400
    )

    _assert_function_chunks_cover_source(chunks, content)
    function_chunks = [chunk for chunk in chunks if chunk.symbol_name == "long_line"]
    assert len(function_chunks) > 1
    assert {chunk.start_line for chunk in function_chunks if chunk.start_line == 2} == {
        2
    }


def test_chunk_python_adds_context_headers_without_shifting_source_lines() -> None:
    content = "def large():\n" + "".join(
        f"    value_{number} = {number}\n" for number in range(299)
    )
    source_lines = content.splitlines(keepends=True)

    chunks = chunk_python(
        "src/sessions.py", content, chunk_max_lines=45, chunk_max_tokens=400
    )
    function_chunks = [chunk for chunk in chunks if chunk.symbol_name == "large"]

    assert len(function_chunks) > 1
    assert len({chunk.id for chunk in function_chunks}) == len(function_chunks)
    for index, chunk in enumerate(function_chunks, start=1):
        assert chunk.context_header == (
            f"# src/sessions.py :: large (part {index} of {len(function_chunks)})"
        )
        assert chunk.text.startswith(f"{chunk.context_header}\n")
        assert chunk.text.removeprefix(f"{chunk.context_header}\n") == "".join(
            source_lines[chunk.start_line - 1 : chunk.end_line]
        )
        assert 1 <= chunk.start_line <= chunk.end_line <= len(source_lines)


def test_retrieved_citation_code_excludes_context_header() -> None:
    source = (
        "class SessionRedirectMixin:\n"
        "    def resolve(self):\n"
        + "".join(f"        value_{number} = {number}\n" for number in range(30))
    )
    generated_chunk = next(
        candidate
        for candidate in chunk_python(
            "src/sessions.py",
            source,
            chunk_max_lines=5,
            chunk_max_tokens=400,
        )
        if candidate.symbol_name == "resolve" and candidate.context_header
    )
    header = generated_chunk.context_header
    assert header is not None
    assert header.startswith(
        "# src/sessions.py :: SessionRedirectMixin.resolve (part "
    )
    stored_chunk = {
        "id": generated_chunk.id,
        "document": generated_chunk.text,
        "metadata": {
            "file_path": generated_chunk.file_path,
            "start_line": generated_chunk.start_line,
            "end_line": generated_chunk.end_line,
            "context_header": header,
        },
    }

    displayed = _retrieved_chunk(stored_chunk, "psf/requests", "commit")

    assert displayed["text"] == generated_chunk.text.removeprefix(f"{header}\n")
    assert displayed["text"] == "".join(
        source.splitlines(keepends=True)[displayed["start"] - 1 : displayed["end"]]
    )
    assert displayed["start"] == generated_chunk.start_line
    assert displayed["end"] == generated_chunk.end_line


def test_chunk_file_uses_fixed_chunking_for_documents() -> None:
    chunks = chunk_file("README.md", "# title\n\ntext\n")

    assert len(chunks) == 1
    assert chunks[0].chunker == "fixed"


def test_chunk_javascript_functions_exports_classes_and_module_assignments() -> None:
    content = '''import React from "react";

export const load = async (id) => {
  return id;
};

async function refresh() {
  return load("current");
}

function Card() {
  return <div />;
}

export default function App() {
  return <Card />;
}

class Service {
  constructor(value) {
    this.value = value;
  }

  run() {
    return this.value;
  }

  stop() {
    return true;
  }
}

module.exports = function createService() {
  return new Service(1);
};
exports.refresh = async function () {
  return refresh();
};
'''
    chunks = chunk_javascript("src/sample.jsx", content)

    assert all(chunk.chunker == "ast" for chunk in chunks)
    assert {chunk.symbol_name for chunk in chunks if chunk.symbol_name} >= {
        "load",
        "refresh",
        "Card",
        "App",
        "Service",
        "run",
        "stop",
        "module.exports",
        "exports.refresh",
    }
    assert next(chunk for chunk in chunks if chunk.symbol_name == "load").symbol_type == "function"
    assert next(chunk for chunk in chunks if chunk.symbol_name == "Card").language == "javascript"
    method = next(chunk for chunk in chunks if chunk.symbol_name == "run")
    assert method.symbol_type == "method"
    assert method.parent_class == "Service"
    assert method.context_header == "# src/sample.jsx :: Service.run"
    assert all(
        chunk.end_line - chunk.start_line + 1 <= 45
        and len(chunk.text) / 4 <= 400
        for chunk in chunks
    )
    assert "constructor(value)" in next(
        chunk for chunk in chunks if chunk.symbol_name == "Service"
    ).text
    assert any("async function refresh()" in chunk.text for chunk in chunks)


def test_chunk_javascript_groups_top_level_module_header_statements() -> None:
    content = "".join(
        f"const dependency_{number} = require('dependency-{number}');\n"
        for number in range(13)
    ) + "class Service {\n  run() {}\n}\n"

    chunks = chunk_javascript("command.js", content)
    header_chunks = [chunk for chunk in chunks if chunk.symbol_type == "module"]

    assert len(header_chunks) == 1
    assert (header_chunks[0].start_line, header_chunks[0].end_line) == (1, 13)
    assert header_chunks[0].text == "".join(content.splitlines(keepends=True)[:13])


def test_chunk_javascript_attaches_jsdoc_to_functions_and_methods() -> None:
    content = '''/**
 * Public operation.
 */
function operation() {
  return true;
}

class Service {
  /**
   * Executes a method.
   */
  execute() {
    return operation();
  }
}
'''

    chunks = chunk_javascript("documented.js", content)
    function = next(chunk for chunk in chunks if chunk.symbol_name == "operation")
    method = next(chunk for chunk in chunks if chunk.symbol_name == "execute")

    assert function.start_line == 1
    assert "/**\n * Public operation.\n */" in function.text
    assert method.start_line == 9
    assert "/**\n   * Executes a method.\n   */" in method.text


def test_merge_adjacent_two_line_module_chunks() -> None:
    first = Chunk(
        id="ast:sample.js:module:anonymous:1-2",
        file_path="sample.js",
        start_line=1,
        end_line=2,
        text="const first = 1;\nconst second = 2;\n",
        language="javascript",
        chunker="ast",
        symbol_type="module",
    )
    second = Chunk(
        id="ast:sample.js:module:anonymous:3-4",
        file_path="sample.js",
        start_line=3,
        end_line=4,
        text="const third = 3;\nconst fourth = 4;\n",
        language="javascript",
        chunker="ast",
        symbol_type="module",
    )

    merged = _merge_short_adjacent_chunks([first, second], 45, 400)

    assert len(merged) == 1
    assert (merged[0].start_line, merged[0].end_line) == (1, 4)
    assert merged[0].text == first.text + second.text


def test_chunk_javascript_splits_150_line_function_with_headers_and_real_lines() -> None:
    content = "function large() {\n" + "".join(
        f"  const value_{number:03d} = {number};\n" for number in range(148)
    ) + "}\n"
    source_lines = content.splitlines(keepends=True)

    chunks = chunk_javascript(
        "src/large.js",
        content,
        chunk_max_lines=45,
        chunk_max_tokens=400,
    )
    function_chunks = [chunk for chunk in chunks if chunk.symbol_name == "large"]

    assert len(source_lines) == 150
    assert len(function_chunks) > 1
    assert len({chunk.id for chunk in function_chunks}) == len(function_chunks)
    for index, chunk in enumerate(function_chunks, start=1):
        assert chunk.context_header == (
            f"# src/large.js :: large (part {index} of {len(function_chunks)})"
        )
        assert chunk.text.startswith(f"{chunk.context_header}\n")
        assert chunk.text.removeprefix(f"{chunk.context_header}\n") == "".join(
            source_lines[chunk.start_line - 1 : chunk.end_line]
        )
        assert chunk.end_line - chunk.start_line + 1 <= 45
        assert len(chunk.text) / 4 <= 400
    assert "".join(
        chunk.text.removeprefix(f"{chunk.context_header}\n")
        for chunk in function_chunks
    ) == content


def test_chunk_javascript_covers_every_source_line_once() -> None:
    content = '''import { helper } from "./helper.js";

const value = 1;

export function first() {
  return helper(value);
}

class Service {
  constructor() {}
  run() {
    return value;
  }
}

const after = true;
'''
    chunks = chunk_javascript("coverage.js", content)
    line_coverage = [
        line
        for chunk in chunks
        for line in range(chunk.start_line, chunk.end_line + 1)
    ]

    assert sorted(line_coverage) == list(range(1, len(content.splitlines()) + 1))
    assert len(line_coverage) == len(set(line_coverage))


def test_chunk_javascript_syntax_errors_fall_back_to_fixed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        chunks = chunk_javascript("broken.js", "function broken( {\n")

    assert chunks
    assert all(chunk.chunker == "fixed" for chunk in chunks)
    assert "Could not parse JavaScript/TypeScript file" in caplog.text


def test_chunk_file_on_sample_javascript_fixture_in_subprocess() -> None:
    fixture_root = Path(__file__).parent / "fixtures" / "sample_js_repo"
    files = sorted(
        path
        for path in fixture_root.rglob("*")
        if path.suffix.lower() in {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}
    )

    for path in files:
        chunks = chunk_file(path, path.read_text(encoding="utf-8"))
        expected_chunker = "fixed" if path.name == "broken.js" else "ast"
        assert all(chunk.chunker == expected_chunker for chunk in chunks)
        if expected_chunker == "ast":
            expected_language = (
                "typescript" if path.suffix.lower() in {".ts", ".tsx"} else "javascript"
            )
            assert all(chunk.language == expected_language for chunk in chunks)

    result = _run_chunk_file_in_subprocess(*files)

    assert result.returncode == 0, (
        f"subprocess exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_chunk_file_on_large_javascript_in_subprocess(tmp_path: Path) -> None:
    file_path = tmp_path / "large.js"
    file_path.write_text(
        "function large() {\n"
        + "".join(f"  const value_{number} = {number};\n" for number in range(5000))
        + "}\n",
        encoding="utf-8",
    )

    result = _run_chunk_file_in_subprocess(file_path)

    assert result.returncode == 0, (
        f"subprocess exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_chunk_file_with_decorated_methods_and_nested_functions_in_subprocess() -> None:
    fixture_path = Path(__file__).parent / "fixtures" / "ast_chunking_lifetime.py"

    result = _run_chunk_file_in_subprocess(fixture_path)

    assert result.returncode == 0, (
        f"subprocess exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


SESSION_SOURCE_PATH = (
    REPO_ROOT
    / "data"
    / "source"
    / "repo-sob342nd"
    / "src"
    / "requests"
    / "sessions.py"
)


@pytest.mark.skipif(
    not SESSION_SOURCE_PATH.is_file(),
    reason="cloned psf/requests source is not available",
)
def test_chunk_file_on_requests_sessions_in_subprocess() -> None:
    result = _run_chunk_file_in_subprocess(SESSION_SOURCE_PATH)

    assert result.returncode == 0, (
        f"subprocess exited {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
