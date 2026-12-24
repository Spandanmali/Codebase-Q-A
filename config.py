"""Project settings loaded from a local .env file and environment variables."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def _read_dotenv(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE entries without requiring a dotenv dependency."""
    if not path.is_file():
        return {}

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def _setting(values: dict[str, str], name: str, default: str) -> str:
    """Use the process environment before the local .env file."""
    return os.environ.get(name, values.get(name, default))


def _integer(values: dict[str, str], name: str, default: int) -> int:
    raw_value = _setting(values, name, str(default))
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw_value!r}") from error
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _float(values: dict[str, str], name: str, default: float) -> float:
    raw_value = _setting(values, name, str(default))
    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {raw_value!r}") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value}")
    return value


def _boolean(values: dict[str, str], name: str, default: bool) -> bool:
    raw_value = _setting(values, name, str(default)).strip().lower()
    if raw_value in {"true", "1", "yes", "on"}:
        return True
    if raw_value in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw_value!r}")


@dataclass(frozen=True)
class Settings:
    """Configuration shared by the local ingestion and Q&A pipeline."""

    embedding_model: str
    generation_model: str
    chunk_size: int
    chunk_overlap: int
    data_dir: Path
    source_dir: Path
    index_dir: Path
    evaluation_dir: Path
    clone_timeout_seconds: int
    clone_max_size_bytes: int
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_score_threshold: float = 0.0
    include_file_header_chunk: bool = True
    generation_temperature: float = 0.0
    generation_seed: int = 42
    generation_timeout_seconds: int = 180
    retrieval_candidates: int = 40
    rerank_pool: int = 40
    retrieval_top_k: int = 8
    hybrid_vector_weight: float = 1.0
    hybrid_bm25_weight: float = 0.4
    off_topic_distance: float = 0.50
    chunk_max_lines: int = 45
    chunk_max_tokens: int = 400
    context_min_chunk_lines: int = 4
    source_preference: bool = True
    answer_constraints: bool = True
    normalize_snippet_citations: bool = True
    require_validated_citations: bool = True


def load_settings(dotenv_path: Path | None = None) -> Settings:
    """Load settings, allowing environment variables to override `.env` values."""
    env_path = dotenv_path or PROJECT_ROOT / ".env"
    values = _read_dotenv(env_path)

    data_dir = Path(_setting(values, "DATA_DIR", "data"))
    source_dir = Path(_setting(values, "SOURCE_DIR", str(data_dir / "source")))
    index_dir = Path(_setting(values, "INDEX_DIR", str(data_dir / "index")))
    evaluation_dir = Path(
        _setting(values, "EVALUATION_DIR", str(data_dir / "evaluation"))
    )

    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    if not source_dir.is_absolute():
        source_dir = PROJECT_ROOT / source_dir
    if not index_dir.is_absolute():
        index_dir = PROJECT_ROOT / index_dir
    if not evaluation_dir.is_absolute():
        evaluation_dir = PROJECT_ROOT / evaluation_dir

    settings = Settings(
        embedding_model=_setting(
    values, "EMBEDDING_MODEL", "nomic-embed-text"
),
        generation_model=_setting(values, "GENERATION_MODEL", "qwen2.5-coder:7b"),
        chunk_size=_integer(values, "CHUNK_SIZE", 800),
        chunk_overlap=_integer(values, "CHUNK_OVERLAP", 120),
        data_dir=data_dir,
        source_dir=source_dir,
        index_dir=index_dir,
        evaluation_dir=evaluation_dir,
        clone_timeout_seconds=_integer(values, "CLONE_TIMEOUT_SECONDS", 120),
        clone_max_size_bytes=_integer(
            values, "CLONE_MAX_SIZE_BYTES", 200 * 1024 * 1024
        ),
        reranker_model=_setting(
            values,
            "RERANKER_MODEL",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        ),
        reranker_score_threshold=_float(values, "RERANKER_SCORE_THRESHOLD", 0.0),
        include_file_header_chunk=_boolean(
            values, "INCLUDE_FILE_HEADER_CHUNK", True
        ),
        generation_temperature=_float(values, "GENERATION_TEMPERATURE", 0.0),
        generation_seed=_integer(values, "GENERATION_SEED", 42),
        generation_timeout_seconds=_integer(
            values, "GENERATION_TIMEOUT_SECONDS", 180
        ),
        retrieval_candidates=_integer(values, "RETRIEVAL_CANDIDATES", 40),
        rerank_pool=_integer(values, "RERANK_POOL", 40),
        retrieval_top_k=_integer(values, "RETRIEVAL_TOP_K", 8),
        hybrid_vector_weight=_float(values, "HYBRID_VECTOR_WEIGHT", 1.0),
        hybrid_bm25_weight=_float(values, "HYBRID_BM25_WEIGHT", 0.4),
        off_topic_distance=_float(values, "OFF_TOPIC_DISTANCE", 0.50),
        chunk_max_lines=_integer(values, "CHUNK_MAX_LINES", 45),
        chunk_max_tokens=_integer(values, "CHUNK_MAX_TOKENS", 400),
        context_min_chunk_lines=_integer(values, "CONTEXT_MIN_CHUNK_LINES", 4),
        source_preference=_boolean(values, "SOURCE_PREFERENCE", True),
        answer_constraints=_boolean(values, "ANSWER_CONSTRAINTS", True),
        normalize_snippet_citations=_boolean(
            values, "NORMALIZE_SNIPPET_CITATIONS", True
        ),
        require_validated_citations=_boolean(
            values, "REQUIRE_VALIDATED_CITATIONS", True
        ),
    )
    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    if settings.retrieval_candidates == 0:
        raise ValueError("RETRIEVAL_CANDIDATES must be greater than zero")
    if settings.rerank_pool == 0:
        raise ValueError("RERANK_POOL must be greater than zero")
    if settings.retrieval_top_k == 0:
        raise ValueError("RETRIEVAL_TOP_K must be greater than zero")
    if settings.chunk_max_lines == 0:
        raise ValueError("CHUNK_MAX_LINES must be greater than zero")
    if settings.chunk_max_tokens == 0:
        raise ValueError("CHUNK_MAX_TOKENS must be greater than zero")
    return settings


settings = load_settings()


if __name__ == "__main__":
    for name, value in vars(settings).items():
        print(f"{name}={value}")
