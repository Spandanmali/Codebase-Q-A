from pathlib import Path

import pytest

from chunking.models import Chunk
from indexing.store import VectorStore
from retrieval.bm25 import BM25Index


def make_chunk(chunk_id: str, text: str = "text") -> Chunk:
    return Chunk(
        id=chunk_id,
        file_path="example.py",
        start_line=1,
        end_line=1,
        text=text,
        language="python",
        chunker="fixed",
    )


def make_store(path: Path, commit: str = "commit-1") -> VectorStore:
    return VectorStore(path, "owner/repo", commit, "fixed", "test-model")


def test_duplicate_add_upserts_by_chunk_id(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    chunk = make_chunk("chunk-1", "first")

    store.add_chunks([chunk], [[1.0, 0.0]])
    store.add_chunks([make_chunk("chunk-1", "updated")], [[0.0, 1.0]])

    assert store.count() == 1
    assert store.query([0.0, 1.0], 1)[0]["document"] == "updated"


def test_empty_collection_returns_no_results(tmp_path: Path) -> None:
    store = make_store(tmp_path)

    assert store.query([1.0, 0.0], 5) == []


def test_query_file_header_returns_earliest_chunk(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    later = Chunk(
        id="later",
        file_path="example.py",
        start_line=51,
        end_line=110,
        text="later chunk",
        chunker="fixed",
    )
    first = Chunk(
        id="first",
        file_path="example.py",
        start_line=1,
        end_line=50,
        text="header chunk",
        chunker="fixed",
    )
    store.add_chunks([later, first], [[1.0, 0.0], [0.0, 1.0]])

    header = store.query_file_header("example.py")

    assert header is not None
    assert header["id"] == "first"
    assert header["document"] == "header chunk"
    assert header["metadata"]["start_line"] == 1


def test_query_file_header_can_select_another_commit(tmp_path: Path) -> None:
    first_store = make_store(tmp_path, "commit-1")
    second_store = make_store(tmp_path, "commit-2")
    first_store.add_chunks(
        [
            Chunk(
                id="first",
                file_path="example.py",
                start_line=1,
                end_line=1,
                text="first commit header",
                chunker="fixed",
            )
        ],
        [[1.0, 0.0]],
    )
    second_store.add_chunks(
        [
            Chunk(
                id="second",
                file_path="example.py",
                start_line=1,
                end_line=1,
                text="second commit header",
                chunker="fixed",
            )
        ],
        [[0.0, 1.0]],
    )

    assert first_store.query_file_header("example.py", commit="commit-2") == {
        "id": "second",
        "document": "second commit header",
        "metadata": second_store.query_file_header("example.py")["metadata"],
    }


def test_dimension_mismatch_is_rejected(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.add_chunks([make_chunk("chunk-1")], [[1.0, 0.0]])

    with pytest.raises(ValueError, match="dimension"):
        store.add_chunks([make_chunk("chunk-2")], [[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="dimension"):
        store.query([1.0, 0.0, 0.0], 1)


def test_nonempty_collection_without_marker_is_incomplete(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    store.add_chunks([make_chunk("chunk-1")], [[1.0, 0.0]])
    bm25 = BM25Index(tmp_path, "owner/repo", "commit-1", "fixed")
    bm25.build([make_chunk("chunk-1")])

    assert not store.is_indexed(bm25.path)


def test_index_requires_marker_and_bm25_file(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    bm25 = BM25Index(tmp_path, "owner/repo", "commit-1", "fixed")

    bm25.build([])
    assert not store.is_indexed(bm25.path)

    store.mark_indexed()
    assert store.is_indexed(bm25.path)

    bm25.delete()
    assert not store.is_indexed(bm25.path)


def test_index_requires_current_index_version(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    bm25 = BM25Index(tmp_path, "owner/repo", "commit-1", "fixed")
    bm25.build([])
    store.mark_indexed()

    metadata = dict(store._collection.metadata)
    metadata["index_version"] = 2
    store._collection.modify(metadata=metadata)

    assert not store.is_indexed(bm25.path)


def test_commits_use_separate_collections(tmp_path: Path) -> None:
    first = make_store(tmp_path, "commit-1")
    second = make_store(tmp_path, "commit-2")
    first.add_chunks([make_chunk("same-id", "first commit")], [[1.0, 0.0]])

    assert first.count() == 1
    assert second.count() == 0
    assert second.query([1.0, 0.0], 1) == []
