import logging
from dataclasses import dataclass
from pathlib import Path

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from config import load_settings

from .fixed import chunk_fixed
from .models import Chunk

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    symbol_name: str | None
    symbol_type: str
    parent_class: str | None = None
    docstring: str | None = None
    context: str | None = None


@dataclass(frozen=True)
class _Part:
    start: int
    end: int
    text: str


def _definition(node: Node) -> Node:
    if node.type == "decorated_definition":
        for child in node.named_children:
            if child.type in {"function_definition", "class_definition"}:
                return child
    return node


def _name(node: Node, source: bytes) -> str | None:
    name = node.child_by_field_name("name")
    return source[name.start_byte:name.end_byte].decode("utf-8") if name else None


def _docstring(node: Node, source: bytes) -> tuple[int, str] | None:
    body = node.child_by_field_name("body")
    if not body or not body.named_children:
        return None
    first = body.named_children[0]
    if first.type != "expression_statement" or not first.named_children:
        return None
    expression = first.named_children[0]
    if expression.type != "string":
        return None
    return first.end_point.row + 1, source[expression.start_byte:expression.end_byte].decode(
        "utf-8"
    )


def _line_span(node: Node, start: int | None = None, end: int | None = None) -> tuple[int, int]:
    return (
        start if start is not None else node.start_point.row + 1,
        end if end is not None else node.end_point.row + 1,
    )


def _signature(node: Node, source: bytes) -> str:
    definition = _definition(node)
    body = definition.child_by_field_name("body")
    if not body:
        return ""
    start_line = definition.start_point.row
    end_line = body.start_point.row
    return b"".join(source.splitlines(keepends=True)[start_line:end_line]).decode(
        "utf-8"
    ).rstrip()


def _method_span(node: Node, source: bytes, parent_class: str) -> _Span:
    definition = _definition(node)
    start, end = _line_span(node)
    return _Span(
        start,
        end,
        _name(definition, source),
        "method",
        parent_class,
        _docstring(definition, source)[1] if _docstring(definition, source) else None,
        context=_signature(node, source),
    )


def _class_spans(node: Node, source: bytes, parent_class: str | None = None) -> list[_Span]:
    definition = _definition(node)
    class_name = _name(definition, source)
    start, end = _line_span(node)
    body = definition.child_by_field_name("body")
    children = list(body.named_children) if body else []
    if not children:
        return [
            _Span(
                start,
                end,
                class_name,
                "class",
                parent_class=parent_class,
                context=_signature(node, source),
            ),
        ]

    spans: list[_Span] = []
    first_child_start = children[0].start_point.row + 1
    docstring = _docstring(definition, source)
    header_end = docstring[0] if docstring else max(start, first_child_start - 1)
    spans.append(
        _Span(
            start,
            header_end,
            class_name,
            "class",
            parent_class,
            docstring[1] if docstring else None,
            context=_signature(node, source),
        )
    )

    for child in children:
        child_definition = _definition(child)
        if (
            child.type in {"function_definition", "decorated_definition"}
            and child_definition.type == "function_definition"
        ):
            spans.append(_method_span(child, source, class_name or parent_class or ""))
        elif (
            child.type in {"class_definition", "decorated_definition"}
            and child_definition.type == "class_definition"
        ):
            spans.extend(_class_spans(child, source, class_name))

    return _fill_gaps(spans, start, end, "class_body", class_name)


def _fill_gaps(
    spans: list[_Span],
    start: int,
    end: int,
    gap_type: str,
    parent_class: str | None = None,
) -> list[_Span]:
    ordered = sorted(spans, key=lambda span: (span.start, span.end))
    result: list[_Span] = []
    cursor = start
    for span in ordered:
        if span.start > cursor:
            result.append(_Span(cursor, span.start - 1, None, gap_type, parent_class))
        if span.end >= cursor:
            result.append(span)
            cursor = span.end + 1
    if cursor <= end:
        result.append(_Span(cursor, end, None, gap_type, parent_class))
    return result


def _python_spans(root: Node, source: bytes, line_count: int) -> list[_Span]:
    spans: list[_Span] = []
    for node in root.named_children:
        definition = _definition(node)
        if definition.type == "function_definition":
            docstring = _docstring(definition, source)
            start, end = _line_span(node)
            spans.append(
                _Span(
                    start,
                    end,
                    _name(definition, source),
                    "function",
                    docstring=docstring[1] if docstring else None,
                    context=_signature(node, source),
                )
            )
        elif definition.type == "class_definition":
            spans.extend(_class_spans(node, source))
        else:
            start, end = _line_span(node)
            spans.append(_Span(start, end, None, "module"))
    return _fill_gaps(spans, 1, line_count, "module")


def _split_lines(
    start: int,
    end: int,
    lines: list[str],
    max_lines: int | None = None,
    max_tokens: int = 512,
    context_header: str | None = None,
) -> list[_Part]:
    parts: list[_Part] = []
    pending_start: int | None = None
    pending_end: int | None = None
    pending_text = ""
    header_length = len(context_header) + 1 if context_header else 0
    max_text_length = max_tokens * 4 - header_length

    def fits(text: str, part_start: int, part_end: int) -> bool:
        if context_header:
            text = f"{context_header}\n{text}"
        return (
            (max_lines is None or part_end - part_start + 1 <= max_lines)
            and len(text) / 4 <= max_tokens
        )

    def flush_pending() -> None:
        nonlocal pending_start, pending_end, pending_text
        if pending_start is not None and pending_end is not None:
            parts.append(_Part(pending_start, pending_end, pending_text))
        pending_start = pending_end = None
        pending_text = ""

    if max_text_length <= 0:
        raise ValueError("chunk context header exceeds CHUNK_MAX_TOKENS")

    for line_number in range(start, end + 1):
        source_line = lines[line_number - 1]
        if pending_start is not None and pending_end is not None:
            candidate = pending_text + source_line
            if fits(candidate, pending_start, line_number):
                pending_end = line_number
                pending_text = candidate
                continue
            flush_pending()

        if fits(source_line, line_number, line_number):
            pending_start = pending_end = line_number
            pending_text = source_line
            continue

        flush_pending()
        fragment_start = 0
        while fragment_start < len(source_line):
            fragment_end = min(
                fragment_start + max_text_length,
                len(source_line),
            )
            fragment = source_line[fragment_start:fragment_end]
            parts.append(_Part(line_number, line_number, fragment))
            fragment_start = fragment_end

    flush_pending()
    return parts


def _part_context_header(chunk: Chunk, part: int, total: int) -> str:
    symbol_name = chunk.symbol_name or "<anonymous>"
    qualified_name = (
        f"{chunk.parent_class}.{symbol_name}" if chunk.parent_class else symbol_name
    )
    return (
        f"# {chunk.file_path} :: {qualified_name} "
        f"(part {part} of {total})"
    )


def _post_process(
    chunks: list[Chunk],
    spans: list[_Span],
    lines: list[str],
    chunk_max_lines: int,
    chunk_max_tokens: int,
) -> list[Chunk]:
    result: list[Chunk] = []
    for chunk, span in zip(chunks, spans):
        is_function = span.symbol_type in {"function", "method"}
        line_count = chunk.end_line - chunk.start_line + 1
        if (
            is_function
            and line_count <= chunk_max_lines
            and len(chunk.text) / 4 <= chunk_max_tokens
        ):
            result.append(chunk)
            continue
        if not is_function and len(chunk.text) / 4 <= 512:
            result.append(chunk)
            continue
        header_for_limits = None
        if is_function:
            maximum_parts = max(1, len("".join(lines)))
            header_for_limits = _part_context_header(
                chunk, maximum_parts, maximum_parts
            )
        parts = _split_lines(
            span.start,
            span.end,
            lines,
            max_lines=chunk_max_lines if is_function else None,
            max_tokens=chunk_max_tokens if is_function else 512,
            context_header=header_for_limits,
        )
        for index, part in enumerate(parts, start=1):
            context_header = (
                _part_context_header(chunk, index, len(parts))
                if is_function
                else None
            )
            result.append(
                Chunk(
                    id=f"{chunk.id}:part{index}",
                    file_path=chunk.file_path,
                    start_line=part.start,
                    end_line=part.end,
                    text=(
                        f"{context_header}\n{part.text}"
                        if context_header
                        else part.text
                    ),
                    language=chunk.language,
                    chunker=chunk.chunker,
                    symbol_name=chunk.symbol_name,
                    symbol_type=chunk.symbol_type,
                    parent_class=chunk.parent_class,
                    docstring=chunk.docstring,
                    context=span.context,
                    context_header=context_header,
                )
            )
    return result


def chunk_python(
    file_path: str | Path,
    content: str,
    *,
    chunk_max_lines: int | None = None,
    chunk_max_tokens: int | None = None,
) -> list[Chunk]:
    """Split valid Python source into non-overlapping AST-aware chunks."""
    settings = load_settings()
    chunk_max_lines = (
        settings.chunk_max_lines if chunk_max_lines is None else chunk_max_lines
    )
    chunk_max_tokens = (
        settings.chunk_max_tokens if chunk_max_tokens is None else chunk_max_tokens
    )
    if chunk_max_lines <= 0:
        raise ValueError("chunk_max_lines must be greater than zero")
    if chunk_max_tokens <= 0:
        raise ValueError("chunk_max_tokens must be greater than zero")

    path = str(file_path)
    source = content.encode("utf-8")
    lines = content.splitlines(keepends=True)
    if not lines:
        LOGGER.warning("Python file %s is empty; using fixed chunking", path)
        return chunk_fixed(path, content)

    # Keep the native owners and source bytes alive until node traversal finishes.
    language = Language(tree_sitter_python.language())
    parser = Parser(language)
    tree = parser.parse(source)
    root = tree.root_node
    if root.has_error:
        LOGGER.warning("Could not parse Python file %s; using fixed chunking", path)
        return chunk_fixed(path, content)

    spans = _python_spans(root, source, len(lines))
    usable = [
        span
        for span in spans
        if any(line.strip() for line in lines[span.start - 1 : span.end])
    ]
    if not usable:
        LOGGER.warning("Python file %s has no usable AST chunks; using fixed chunking", path)
        return chunk_fixed(path, content)

    chunks = [
        Chunk(
            id=f"ast:{path}:{span.start}-{span.end}",
            file_path=path,
            start_line=span.start,
            end_line=span.end,
            text="".join(lines[span.start - 1 : span.end]),
            language="python",
            chunker="ast",
            symbol_name=span.symbol_name,
            symbol_type=span.symbol_type,
            parent_class=span.parent_class,
            docstring=span.docstring,
        )
        for span in spans
        if any(line.strip() for line in lines[span.start - 1 : span.end])
    ]
    return _post_process(
        chunks,
        usable,
        lines,
        chunk_max_lines,
        chunk_max_tokens,
    )


def chunk_file(
    file_path: str | Path,
    content: str,
    *,
    chunk_max_lines: int | None = None,
    chunk_max_tokens: int | None = None,
) -> list[Chunk]:
    """Use AST chunking for Python and fixed chunking for supported documents."""
    if Path(file_path).suffix.lower() == ".py":
        return chunk_python(
            file_path,
            content,
            chunk_max_lines=chunk_max_lines,
            chunk_max_tokens=chunk_max_tokens,
        )
    return chunk_fixed(file_path, content)
