"""Persistent Chroma vector storage for repository chunks."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb

try:
    from chunking.models import Chunk
except ModuleNotFoundError:
    from ..chunking.models import Chunk


INDEX_VERSION = 3


class VectorStore:
    """Store and search chunks in a commit-specific Chroma collection."""

    def __init__(
        self,
        persist_dir: str | Path,
        repo: str,
        commit: str,
        chunker: str,
        embedding_model: str,
    ) -> None:
        if not embedding_model.strip():
            raise ValueError("embedding_model must not be empty")
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._repo = repo
        self._commit = commit
        self._chunker = chunker
        self._embedding_model = embedding_model
        self._collection_name = self._build_collection_name(
            repo, commit, chunker, embedding_model
        )
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={
                "repo": repo,
                "commit": commit,
                "chunker": chunker,
                "embedding_model": embedding_model,
                "index_version": INDEX_VERSION,
                "hnsw:space": "cosine",
            },
        )

    @staticmethod
    def _build_collection_name(
        repo: str, commit: str, chunker: str, embedding_model: str
    ) -> str:
        identity = "\0".join((repo, commit, chunker, embedding_model))
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
        readable = re.sub(r"[^A-Za-z0-9_-]+", "-", repo).strip("-_") or "repo"
        return f"vs-{readable[:42]}-{digest}"

    @staticmethod
    def _metadata(chunk: Chunk) -> dict[str, str | int | float | bool]:
        values = {
            key: value
            for key, value in vars(chunk).items()
            if value is not None
        }
        metadata: dict[str, str | int | float | bool] = {}
        for key, value in values.items():
            if isinstance(value, (str, int, float, bool)):
                metadata[key] = value
            else:
                metadata[key] = json.dumps(value, sort_keys=True)
        return metadata

    @staticmethod
    def _dimension(vector: Sequence[float]) -> int:
        dimension = len(vector)
        if dimension == 0:
            raise ValueError("vectors must not be empty")
        return dimension

    def _stored_dimension(self) -> int | None:
        dimension = self._collection.metadata.get("dimension")
        return dimension if isinstance(dimension, int) and not isinstance(dimension, bool) else None

    def _validate_vectors(self, vectors: Sequence[Sequence[float]]) -> int | None:
        if not vectors:
            return None
        dimensions = {self._dimension(vector) for vector in vectors}
        if len(dimensions) != 1:
            raise ValueError("all vectors must have the same dimension")
        dimension = dimensions.pop()
        stored_dimension = self._stored_dimension()
        if stored_dimension is not None and dimension != stored_dimension:
            raise ValueError(
                f"vector dimension {dimension} does not match collection dimension "
                f"{stored_dimension}"
            )
        return dimension

    def add_chunks(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Upsert chunks and their embeddings by stable chunk ID."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        dimension = self._validate_vectors(vectors)
        if not chunks:
            return
        if dimension is not None and self._stored_dimension() is None:
            metadata = {
                key: value
                for key, value in self._collection.metadata.items()
                if key != "hnsw:space"
            }
            self._collection.modify(
                metadata={**metadata, "dimension": dimension}
            )
        self._collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=[list(vector) for vector in vectors],
            documents=[chunk.text for chunk in chunks],
            metadatas=[self._metadata(chunk) for chunk in chunks],
        )

    def query(
        self,
        vector: Sequence[float],
        k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return nearest chunks, optionally constrained by Chroma metadata filters."""
        if k <= 0:
            raise ValueError("k must be greater than zero")
        stored_dimension = self._stored_dimension()
        if stored_dimension is not None and len(vector) != stored_dimension:
            raise ValueError(
                f"vector dimension {len(vector)} does not match collection dimension "
                f"{stored_dimension}"
            )
        if self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[list(vector)],
            n_results=k,
            where=filters,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {
                "id": result["ids"][0][index],
                "document": result["documents"][0][index],
                "metadata": result["metadatas"][0][index],
                "distance": result["distances"][0][index],
            }
            for index in range(len(result["ids"][0]))
        ]

    def get_chunks(self) -> list[dict[str, Any]]:
        """Return every stored chunk in this commit-specific collection."""
        result = self._collection.get(include=["documents", "metadatas"])
        return [
            {
                "id": result["ids"][index],
                "document": result["documents"][index],
                "metadata": result["metadatas"][index],
            }
            for index in range(len(result["ids"]))
        ]

    def query_file_header(
        self, file_path: str, *, commit: str | None = None
    ) -> dict[str, Any] | None:
        """Return the earliest stored chunk for a file in the selected commit."""
        if not file_path.strip():
            raise ValueError("file_path must not be empty")
        collection = self._collection
        if commit is not None and commit != self._commit:
            collection_name = self._build_collection_name(
                self._repo, commit, self._chunker, self._embedding_model
            )
            collection = self._client.get_collection(name=collection_name)

        result = collection.get(
            where={"file_path": file_path},
            include=["documents", "metadatas"],
        )
        entries = [
            (metadata["start_line"], chunk_id, document, metadata)
            for chunk_id, document, metadata in zip(
                result["ids"], result["documents"], result["metadatas"]
            )
            if isinstance(metadata.get("start_line"), int)
        ]
        if not entries:
            return None
        _, chunk_id, document, metadata = min(entries, key=lambda entry: entry[0])
        return {"id": chunk_id, "document": document, "metadata": metadata}

    def query_repository(
        self,
        repo: str,
        vector: Sequence[float],
        k: int,
    ) -> list[dict[str, Any]]:
        """Search all indexed commits for a repository and return nearest chunks."""
        if not repo.strip():
            raise ValueError("repo must not be empty")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        matches: list[dict[str, Any]] = []
        for collection_summary in self._client.list_collections():
            metadata = collection_summary.metadata or {}
            if (
                metadata.get("repo") != repo
                or metadata.get("embedding_model") != self._embedding_model
            ):
                continue
            collection = self._client.get_collection(collection_summary.name)
            if collection.count() == 0:
                continue
            result = collection.query(
                query_embeddings=[list(vector)],
                n_results=min(k, collection.count()),
                include=["documents", "metadatas", "distances"],
            )
            matches.extend(
                {
                    "id": result["ids"][0][index],
                    "document": result["documents"][0][index],
                    "metadata": result["metadatas"][0][index],
                    "distance": result["distances"][0][index],
                    "commit": metadata.get("commit"),
                }
                for index in range(len(result["ids"][0]))
            )
        matches.sort(key=lambda item: item["distance"])
        return matches[:k]

    def count(self) -> int:
        """Return the number of stored chunks."""
        return self._collection.count()

    def is_indexed(self, bm25_path: str | Path) -> bool:
        """Return whether this repository/chunker combination completed indexing."""
        return (
            self._collection.metadata.get("indexed") is True
            and self._collection.metadata.get("index_version") == INDEX_VERSION
            and Path(bm25_path).is_file()
        )

    def clear_indexed(self) -> None:
        """Remove the completion marker before rebuilding this collection."""
        metadata = {
            key: value
            for key, value in self._collection.metadata.items()
            if key not in {"hnsw:space", "indexed"}
        }
        self._collection.modify(metadata=metadata)

    def mark_indexed(self) -> None:
        """Mark the collection complete after all files have been processed."""
        metadata = {
            key: value
            for key, value in self._collection.metadata.items()
            if key != "hnsw:space"
        }
        metadata["indexed"] = True
        self._collection.modify(metadata=metadata)

    def delete(self) -> None:
        """Delete this commit-specific collection."""
        self._client.delete_collection(self._collection_name)

    def delete_repo(self) -> None:
        """Delete every collection belonging to this repository."""
        for collection in self._client.list_collections():
            metadata = collection.metadata or {}
            if metadata.get("repo") == self._repo:
                self._client.delete_collection(collection.name)
