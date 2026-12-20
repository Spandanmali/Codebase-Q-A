import sys
from types import SimpleNamespace

import chromadb
import pytest

import config
from retrieval.bm25 import BM25Index
from scripts import delete_index


@pytest.mark.parametrize(("confirmation", "deleted"), [("n", False), ("yes", True)])
def test_delete_index_requires_confirmation_and_scopes_to_repository(
    tmp_path, monkeypatch, capsys, confirmation, deleted
) -> None:
    chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection(
        "target", metadata={"repo": "psf/requests", "commit": "abc", "chunker": "ast"}
    )
    chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection(
        "other", metadata={"repo": "owner/other", "commit": "def", "chunker": "ast"}
    )
    target_bm25 = BM25Index(tmp_path, "psf/requests", "abc", "ast")
    other_bm25 = BM25Index(tmp_path, "owner/other", "def", "ast")
    target_bm25.build([])
    other_bm25.build([])

    prompts = []
    monkeypatch.setattr(config, "load_settings", lambda: SimpleNamespace(index_dir=tmp_path))
    monkeypatch.setattr(
        "builtins.input",
        lambda prompt: prompts.append(prompt) or confirmation,
    )
    monkeypatch.setattr(sys, "argv", ["delete_index.py", "--repo", "psf/requests"])

    delete_index.main()

    output = capsys.readouterr().out
    assert "target" in output
    assert target_bm25.path.name in output
    assert prompts == ["Delete these indexes? [y/N] "]
    collections = {
        collection.name
        for collection in chromadb.PersistentClient(path=str(tmp_path)).list_collections()
    }
    assert ("target" not in collections) is deleted
    assert ("other" in collections) is True
    assert target_bm25.path.exists() is (not deleted)
    assert other_bm25.path.is_file()
