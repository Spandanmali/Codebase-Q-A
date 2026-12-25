import logging
from dataclasses import dataclass
from pathlib import Path

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from config import load_settings

try:
    from graph.parsers import get_parser
except ModuleNotFoundError:
    from ..graph.parsers import get_parser

from .fixed import chunk_fixed
from .models import Chunk

LOGGER = logging.getLogger(__name__)

_JAVASCRIPT_EXTENSIONS = {".js", ".jsx", ".mjs", ".cjs"}
_TYPESCRIPT_EXTENSIONS = {".ts", ".tsx"}
_FUNCTION_NODE_TYPES = {"arrow_function", "function_expression"}
_JS_METHOD_NODE_TYPES = {
    "method_definition",
    "method_signature",
    "abstract_method_signature",
}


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


def _js_name(node: Node, source: bytes) -> str | None:
    name = node.child_by_field_name("name")
    return source[name.start_byte:name.end_byte].decode("utf-8") if name else None


def _js_candidate(node: Node) -> Node:
    if node.type == "export_statement":
        return (
            node.child_by_field_name("declaration")
            or node.child_by_field_name("value")
            or node
        )
    return node


def _js_function_unit(node: Node, source: bytes) -> bool:
    candidate = _js_candidate(node)
    return (
        candidate.type
        in {"function_declaration", "function_expression", "arrow_function"}
        or _js_variable_function(candidate) is not None
        or _js_assignment_function(candidate, source) is not None
    )


def _js_leading_comments(
    nodes: list[Node],
    index: int,
    lines: list[str],
) -> tuple[int, list[int]] | None:
    target_start = nodes[index].start_point.row + 1
    cursor_start = target_start
    comment_indexes: list[int] = []
    for previous_index in range(index - 1, -1, -1):
        comment = nodes[previous_index]
        if comment.type != "comment":
            break
        comment_start, comment_end = _line_span(comment)
        prefix = lines[comment_start - 1].encode("utf-8")[
            :comment.start_point.column
        ]
        if prefix.strip() or any(
            line.strip() for line in lines[comment_end:cursor_start - 1]
        ):
            break
        comment_indexes.append(previous_index)
        cursor_start = comment_start
    if not comment_indexes:
        return None
    return cursor_start, comment_indexes


def _js_signature(node: Node, definition: Node, source: bytes) -> str:
    body = definition.child_by_field_name("body")
    if not body:
        return ""
    return source[node.start_byte:body.start_byte].decode("utf-8").rstrip()


def _js_function_value(node: Node) -> Node | None:
    if node.type in _FUNCTION_NODE_TYPES:
        return node
    value = node.child_by_field_name("value")
    if value and value.type in _FUNCTION_NODE_TYPES:
        return value
    return None


def _js_variable_function(node: Node) -> tuple[Node, Node] | None:
    declaration_types = {"lexical_declaration", "variable_declaration"}
    declarations = (
        [node]
        if node.type in declaration_types
        else [
            child
            for child in node.named_children
            if child.type in declaration_types
        ]
    )
    for declaration in declarations:
        for declarator in declaration.named_children:
            if declarator.type != "variable_declarator":
                continue
            function = _js_function_value(declarator)
            name_node = declarator.child_by_field_name("name")
            if function and name_node:
                return function, name_node
    return None


def _js_assignment_function(node: Node, source: bytes) -> tuple[Node, str] | None:
    assignment = (
        node
        if node.type == "assignment_expression"
        else next(
            (
                child
                for child in node.named_children
                if child.type == "assignment_expression"
            ),
            None,
        )
    )
    if not assignment:
        return None
    left = assignment.child_by_field_name("left")
    right = assignment.child_by_field_name("right")
    if not left or not right or right.type not in _FUNCTION_NODE_TYPES:
        return None

    symbol_name: str | None = None
    if left.type == "member_expression":
        object_node = left.child_by_field_name("object")
        property_node = left.child_by_field_name("property")
        if object_node and property_node:
            object_name = source[
                object_node.start_byte:object_node.end_byte
            ].decode("utf-8")
            property_name = source[
                property_node.start_byte:property_node.end_byte
            ].decode("utf-8")
            if object_name == "module" and property_name == "exports":
                symbol_name = "module.exports"
            elif object_name == "exports":
                symbol_name = f"exports.{property_name}"
    return (right, symbol_name) if symbol_name else None


def _js_method_span(
    node: Node,
    source: bytes,
    parent_class: str,
    start_line: int | None = None,
) -> _Span:
    name_node = node.child_by_field_name("name")
    name = (
        source[name_node.start_byte:name_node.end_byte].decode("utf-8")
        if name_node
        else "<anonymous>"
    )
    start, end = _line_span(node, start=start_line)
    return _Span(
        start,
        end,
        name,
        "method",
        parent_class,
        context=_js_signature(node, node, source),
    )


def _js_class_spans(node: Node, source: bytes, wrapper: Node) -> list[_Span]:
    lines = source.decode("utf-8").splitlines(keepends=True)
    class_name = _js_name(node, source) or "default"
    start, end = _line_span(wrapper)
    body = node.child_by_field_name("body")
    members = list(body.named_children) if body else []
    method_entries = [
        (index, member)
        for index, member in enumerate(members)
        if member.type in _JS_METHOD_NODE_TYPES
    ]
    methods = [member for _, member in method_entries]
    method_starts = {
        index: leading[0]
        for index, _ in method_entries
        if (leading := _js_leading_comments(members, index, lines))
    }
    constructor = next(
        (
            method
            for method in methods
            if _js_name(method, source) == "constructor"
        ),
        None,
    )
    constructor_is_first = constructor is not None and all(
        member.type == "comment"
        for member in members[:members.index(constructor)]
    )
    if constructor and constructor_is_first:
        header_end = _line_span(constructor)[1]
    elif methods:
        first_method_index = method_entries[0][0]
        method_start = method_starts.get(
            first_method_index, _line_span(methods[0])[0]
        )
        header_end = max(start, method_start - 1)
    else:
        header_end = end

    spans = [
        _Span(
            start,
            header_end,
            class_name,
            "class",
            context=_js_signature(wrapper, node, source),
        )
    ]
    for method_index, method in method_entries:
        if method is constructor and header_end >= _line_span(method)[1]:
            continue
        spans.append(
            _js_method_span(
                method,
                source,
                class_name,
                method_starts.get(method_index),
            )
        )
    return _fill_gaps(spans, start, end, "class_body", class_name)


def _javascript_spans(root: Node, source: bytes, line_count: int) -> list[_Span]:
    nodes = list(root.named_children)
    lines = source.decode("utf-8").splitlines(keepends=True)
    leading_comments: dict[int, int] = {}
    owned_comments: set[int] = set()
    for index, node in enumerate(nodes):
        if not _js_function_unit(node, source):
            continue
        comments = _js_leading_comments(nodes, index, lines)
        if comments:
            leading_comments[index] = comments[0]
            owned_comments.update(comments[1])

    spans: list[_Span] = []
    for index, node in enumerate(nodes):
        if index in owned_comments:
            continue
        wrapper = node
        candidate = _js_candidate(node)

        if candidate.type in {
            "function_declaration",
            "function_expression",
            "arrow_function",
        }:
            name = _js_name(candidate, source) or "default"
            start, end = _line_span(
                wrapper, start=leading_comments.get(index)
            )
            spans.append(
                _Span(
                    start,
                    end,
                    name,
                    "function",
                    context=_js_signature(wrapper, candidate, source),
                )
            )
        elif candidate.type == "class_declaration":
            spans.extend(_js_class_spans(candidate, source, wrapper))
        else:
            variable_function = _js_variable_function(candidate)
            if variable_function:
                function, name_node = variable_function
                name = source[name_node.start_byte:name_node.end_byte].decode("utf-8")
                start, end = _line_span(
                    wrapper, start=leading_comments.get(index)
                )
                spans.append(
                    _Span(
                        start,
                        end,
                        name,
                        "function",
                        context=_js_signature(wrapper, function, source),
                    )
                )
            else:
                assignment_function = _js_assignment_function(candidate, source)
                if assignment_function:
                    function, name = assignment_function
                    start, end = _line_span(
                        wrapper, start=leading_comments.get(index)
                    )
                    spans.append(
                        _Span(
                            start,
                            end,
                            name,
                            "function",
                            context=_js_signature(wrapper, function, source),
                        )
                    )
                else:
                    start, end = _line_span(node)
                    spans.append(_Span(start, end, None, "module"))
    filled = _fill_gaps(spans, 1, line_count, "module")
    grouped: list[_Span] = []
    for span in filled:
        if (
            grouped
            and grouped[-1].symbol_type == "module"
            and span.symbol_type == "module"
            and grouped[-1].end + 1 == span.start
        ):
            previous = grouped[-1]
            grouped[-1] = _Span(previous.start, span.end, None, "module")
        else:
            grouped.append(span)
    return grouped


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


def _post_process_javascript(
    file_path: str,
    spans: list[_Span],
    lines: list[str],
    chunk_max_lines: int,
    chunk_max_tokens: int,
    language: str,
) -> list[Chunk]:
    result: list[Chunk] = []
    for span in spans:
        chunk_id = (
            f"ast:{file_path}:{span.symbol_type}:"
            f"{span.symbol_name or 'anonymous'}:{span.start}-{span.end}"
        )
        raw_text = "".join(lines[span.start - 1 : span.end])
        is_function = span.symbol_type in {"function", "method"}
        qualified_name = (
            f"{span.parent_class}.{span.symbol_name}"
            if span.parent_class
            else span.symbol_name or "<anonymous>"
        )
        base_header = f"# {file_path} :: {qualified_name}" if is_function else None
        if (
            span.end - span.start + 1 <= chunk_max_lines
            and len((f"{base_header}\n" if base_header else "") + raw_text) / 4
            <= chunk_max_tokens
        ):
            result.append(
                Chunk(
                    id=chunk_id,
                    file_path=file_path,
                    start_line=span.start,
                    end_line=span.end,
                    text=f"{base_header}\n{raw_text}" if base_header else raw_text,
                    language=language,
                    chunker="ast",
                    symbol_name=span.symbol_name,
                    symbol_type=span.symbol_type,
                    parent_class=span.parent_class,
                    context=span.context,
                    context_header=base_header,
                )
            )
            continue

        estimated_header = (
            f"{base_header} (part {len(lines)} of {len(lines)})"
            if base_header
            else None
        )
        parts = _split_lines(
            span.start,
            span.end,
            lines,
            max_lines=chunk_max_lines,
            max_tokens=chunk_max_tokens,
            context_header=estimated_header,
        )
        for index, part in enumerate(parts, start=1):
            context_header = (
                f"{base_header} (part {index} of {len(parts)})"
                if base_header
                else None
            )
            result.append(
                Chunk(
                    id=f"{chunk_id}:part{index}",
                    file_path=file_path,
                    start_line=part.start,
                    end_line=part.end,
                    text=(
                        f"{context_header}\n{part.text}"
                        if context_header
                        else part.text
                    ),
                    language=language,
                    chunker="ast",
                    symbol_name=span.symbol_name,
                    symbol_type=span.symbol_type,
                    parent_class=span.parent_class,
                    context=span.context,
                    context_header=context_header,
                )
            )
    return _merge_short_adjacent_chunks(
        result,
        chunk_max_lines,
        chunk_max_tokens,
    )


def _merge_short_adjacent_chunks(
    chunks: list[Chunk],
    chunk_max_lines: int,
    chunk_max_tokens: int,
) -> list[Chunk]:
    merged: list[Chunk] = []
    for chunk in chunks:
        if merged:
            previous = merged[-1]
            previous_lines = previous.end_line - previous.start_line + 1
            chunk_lines = chunk.end_line - chunk.start_line + 1
            adjacent = (
                previous.file_path == chunk.file_path
                and previous.end_line + 1 == chunk.start_line
            )
            compatible = (
                previous.symbol_type == chunk.symbol_type
                and previous.symbol_name == chunk.symbol_name
                and previous.parent_class == chunk.parent_class
                and previous.context == chunk.context
                and previous.context_header == chunk.context_header
            )
            if adjacent and min(previous_lines, chunk_lines) < 4:
                previous_source = (
                    previous.text.removeprefix(
                        f"{previous.context_header}\n"
                    )
                    if previous.context_header
                    else previous.text
                )
                chunk_source = (
                    chunk.text.removeprefix(f"{chunk.context_header}\n")
                    if chunk.context_header
                    else chunk.text
                )
                whitespace_before_method = (
                    previous.symbol_type == "class_body"
                    and chunk.symbol_type == "method"
                    and previous.parent_class == chunk.parent_class
                    and not previous_source.strip()
                    and not chunk_source.lstrip().startswith(("/**", "/*", "//"))
                )
                whitespace_after_method = (
                    previous.symbol_type == "method"
                    and chunk.symbol_type == "class_body"
                    and previous.parent_class == chunk.parent_class
                    and not chunk_source.strip()
                )
                class_close_after_method = (
                    previous.symbol_type == "method"
                    and chunk.symbol_type == "class_body"
                    and previous.parent_class == chunk.parent_class
                    and chunk_source.strip() == "}"
                )
                whitespace_in_class_header = (
                    previous.symbol_type == "class_body"
                    and chunk.symbol_type == "class"
                    and previous.parent_class == chunk.symbol_name
                    and not previous_source.strip()
                )
                whitespace_after_class_header = (
                    previous.symbol_type == "class"
                    and chunk.symbol_type == "class_body"
                    and chunk.parent_class == previous.symbol_name
                    and not chunk_source.strip()
                )
                whitespace_after_definition = (
                    previous.symbol_type in {"function", "method", "class"}
                    and chunk.symbol_type == "module"
                    and not chunk_source.strip()
                )
                gap_merge = (
                    whitespace_before_method
                    or whitespace_after_method
                    or class_close_after_method
                    or whitespace_in_class_header
                    or whitespace_after_class_header
                    or whitespace_after_definition
                )
                if compatible or gap_merge:
                    primary = (
                        chunk
                        if whitespace_before_method or whitespace_in_class_header
                        else previous
                    )
                    raw_text = previous_source + chunk_source
                    combined_text = (
                        f"{primary.context_header}\n{raw_text}"
                        if primary.context_header
                        else raw_text
                    )
                    if (
                        chunk.end_line - previous.start_line + 1 <= chunk_max_lines
                        and len(combined_text) / 4 <= chunk_max_tokens
                    ):
                        merged[-1] = Chunk(
                            id=(
                                f"ast:{chunk.file_path}:{primary.symbol_type}:"
                                f"{primary.symbol_name or 'anonymous'}:"
                                f"{previous.start_line}-{chunk.end_line}"
                            ),
                            file_path=chunk.file_path,
                            start_line=previous.start_line,
                            end_line=chunk.end_line,
                            text=combined_text,
                            language=primary.language,
                            chunker=primary.chunker,
                            symbol_name=primary.symbol_name,
                            symbol_type=primary.symbol_type,
                            parent_class=primary.parent_class,
                            docstring=primary.docstring,
                            context=primary.context,
                            context_header=primary.context_header,
                        )
                        continue
        merged.append(chunk)
    return merged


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


def chunk_javascript(
    file_path: str | Path,
    content: str,
    *,
    chunk_max_lines: int | None = None,
    chunk_max_tokens: int | None = None,
) -> list[Chunk]:
    """Split valid JavaScript or TypeScript source into AST-aware chunks."""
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
    lines = content.splitlines(keepends=True)
    if not lines:
        LOGGER.warning("JavaScript/TypeScript file %s is empty; using fixed chunking", path)
        return chunk_fixed(path, content)

    try:
        parser = get_parser(file_path)
        if parser is None:
            LOGGER.warning(
                "Unsupported JavaScript/TypeScript file %s; using fixed chunking", path
            )
            return chunk_fixed(path, content)
        source = content.encode("utf-8")
        tree = parser.parse(source)
        root = tree.root_node
        if root.has_error:
            LOGGER.warning(
                "Could not parse JavaScript/TypeScript file %s; using fixed chunking",
                path,
            )
            return chunk_fixed(path, content)

        spans = _javascript_spans(root, source, len(lines))
        extension = Path(file_path).suffix.lower()
        language = (
            "javascript" if extension in _JAVASCRIPT_EXTENSIONS else "typescript"
        )
        return _post_process_javascript(
            path,
            spans,
            lines,
            chunk_max_lines,
            chunk_max_tokens,
            language,
        )
    except Exception as error:
        LOGGER.warning(
            "Could not chunk JavaScript/TypeScript file %s; using fixed chunking: %s",
            path,
            error,
        )
        return chunk_fixed(path, content)


def chunk_file(
    file_path: str | Path,
    content: str,
    *,
    chunk_max_lines: int | None = None,
    chunk_max_tokens: int | None = None,
) -> list[Chunk]:
    """Use AST chunking for Python, JavaScript and TypeScript."""
    extension = Path(file_path).suffix.lower()
    if extension == ".py":
        return chunk_python(
            file_path,
            content,
            chunk_max_lines=chunk_max_lines,
            chunk_max_tokens=chunk_max_tokens,
        )
    if extension in _JAVASCRIPT_EXTENSIONS | _TYPESCRIPT_EXTENSIONS:
        return chunk_javascript(
            file_path,
            content,
            chunk_max_lines=chunk_max_lines,
            chunk_max_tokens=chunk_max_tokens,
        )
    return chunk_fixed(file_path, content)
