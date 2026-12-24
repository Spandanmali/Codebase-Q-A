from pathlib import Path

import pytest

from config import load_settings


def test_defaults_are_local_and_project_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GENERATION_TEMPERATURE", raising=False)
    monkeypatch.delenv("GENERATION_SEED", raising=False)
    monkeypatch.delenv("RETRIEVAL_CANDIDATES", raising=False)
    monkeypatch.delenv("RERANK_POOL", raising=False)
    monkeypatch.delenv("RETRIEVAL_TOP_K", raising=False)
    monkeypatch.delenv("HYBRID_VECTOR_WEIGHT", raising=False)
    monkeypatch.delenv("HYBRID_BM25_WEIGHT", raising=False)
    monkeypatch.delenv("CHUNK_MAX_LINES", raising=False)
    monkeypatch.delenv("CHUNK_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OFF_TOPIC_DISTANCE", raising=False)
    settings = load_settings(tmp_path / "missing.env")

    assert settings.embedding_model == "nomic-embed-text"
    assert settings.generation_model == "qwen2.5-coder:7b"
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 120
    assert settings.include_file_header_chunk is True
    assert settings.generation_temperature == 0.0
    assert settings.generation_seed == 42
    assert settings.retrieval_candidates == 40
    assert settings.rerank_pool == 40
    assert settings.retrieval_top_k == 8
    assert settings.hybrid_vector_weight == 1.0
    assert settings.hybrid_bm25_weight == 0.4
    assert settings.chunk_max_lines == 45
    assert settings.chunk_max_tokens == 400
    assert settings.off_topic_distance == 0.50
    assert settings.data_dir.name == "data"


def test_include_file_header_chunk_defaults_to_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INCLUDE_FILE_HEADER_CHUNK", raising=False)
    settings = load_settings(tmp_path / "missing.env")

    assert settings.include_file_header_chunk is True


def test_dotenv_values_are_loaded_and_environment_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "CHUNK_SIZE=500\nCHUNK_OVERLAP=50\nGENERATION_MODEL='local-model'\n"
        "INCLUDE_FILE_HEADER_CHUNK=false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CHUNK_SIZE", "600")

    settings = load_settings(dotenv_path)

    assert settings.chunk_size == 600
    assert settings.chunk_overlap == 50
    assert settings.generation_model == "local-model"
    assert settings.include_file_header_chunk is False


def test_retrieval_settings_are_loaded_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RETRIEVAL_CANDIDATES", "55")
    monkeypatch.setenv("RERANK_POOL", "17")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "12")
    monkeypatch.setenv("HYBRID_VECTOR_WEIGHT", "1.5")
    monkeypatch.setenv("HYBRID_BM25_WEIGHT", "0.25")

    settings = load_settings(tmp_path / "missing.env")

    assert settings.retrieval_candidates == 55
    assert settings.rerank_pool == 17
    assert settings.retrieval_top_k == 12
    assert settings.hybrid_vector_weight == 1.5
    assert settings.hybrid_bm25_weight == 0.25


def test_chunk_settings_are_loaded_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNK_MAX_LINES", "80")
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "550")

    settings = load_settings(tmp_path / "missing.env")

    assert settings.chunk_max_lines == 80
    assert settings.chunk_max_tokens == 550


def test_off_topic_distance_is_loaded_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OFF_TOPIC_DISTANCE", "0.91")

    settings = load_settings(tmp_path / "missing.env")

    assert settings.off_topic_distance == 0.91


def test_chunk_max_lines_must_be_positive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNK_MAX_LINES", "0")

    with pytest.raises(ValueError, match="CHUNK_MAX_LINES"):
        load_settings(tmp_path / "missing.env")


def test_chunk_max_tokens_must_be_positive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "0")

    with pytest.raises(ValueError, match="CHUNK_MAX_TOKENS"):
        load_settings(tmp_path / "missing.env")


def test_invalid_chunk_relationship_is_rejected(tmp_path: Path) -> None:
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text("CHUNK_SIZE=10\nCHUNK_OVERLAP=10\n", encoding="utf-8")

    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        load_settings(dotenv_path)
