"""Measure vector-distance separation between repository and unrelated questions.

Usage:
    python scripts/tune_off_topic.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any

IN_REPO_QUESTIONS = (
    "What does this repository do?",
    "What are its main features?",
    "Which technologies does it use?",
    "What dependencies does it declare?",
    "How is the source code organized?",
    "What tests are included?",
    "How do I install this project?",
    "How do I run the application?",
    "What configuration can be changed?",
    "How does it handle errors?",
    "What is this?",
    "How does login work?",
    "Where is the database?",
    "Where is user authentication implemented?",
    "How are errors reported?",
)
OFF_TOPIC_QUESTIONS = (
    "What's the weather today?",
    "Tell me a joke.",
    "Who is the current president?",
    "Give me a recipe for pancakes.",
    "What was the latest football score?",
    "Translate a sentence into French.",
    "What is the current stock price?",
    "Recommend a movie to watch.",
    "Write a poem about the ocean.",
    "What is 19 times 23?",
    "What is the capital of France?",
    "What is my horoscope today?",
    "How are you doing?",
    "What is love?",
    "Tell me about cats.",
)


def _encode_questions(model_name: str, questions: list[str], settings: Any) -> list[list[float]]:
    if model_name.startswith("sentence-transformers/"):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, local_files_only=True)
        vectors = model.encode(questions, convert_to_numpy=True)
        return vectors.tolist()

    from indexing.embedder import Embedder

    return Embedder(model_name=model_name, settings=settings).embed(questions)


def _best_distance(client: Any, collections: list[Any], vector: list[float], top_k: int) -> float:
    distances: list[float] = []
    for collection_summary in collections:
        collection = client.get_collection(collection_summary.name)
        count = collection.count()
        if count == 0:
            continue
        result = collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, count),
            include=["distances"],
        )
        distances.extend(result["distances"][0])
    if not distances:
        raise RuntimeError("an indexed repository has no searchable chunks")
    return min(distances)


def _is_local_repository_name(repository: str) -> bool:
    return Path(repository).is_absolute() or PureWindowsPath(repository).is_absolute()


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    sys.path.insert(1, str(project_root / "src"))

    import chromadb

    from config import load_settings
    from generation.router import classify_question

    settings = load_settings()
    client = chromadb.PersistentClient(path=str(settings.index_dir))
    all_groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for collection in client.list_collections():
        metadata = collection.metadata or {}
        repo = metadata.get("repo")
        model_name = metadata.get("embedding_model")
        if (
            metadata.get("indexed") is True
            and isinstance(repo, str)
            and isinstance(model_name, str)
        ):
            all_groups[(repo, model_name)].append(collection)

    groups: dict[tuple[str, str], list[Any]] = {}
    for key, collections in all_groups.items():
        repo, _ = key
        if _is_local_repository_name(repo):
            continue
        searchable = [
            collection
            for collection in collections
            if client.get_collection(collection.name).count() > 0
        ]
        if searchable:
            groups[key] = searchable
    if not groups:
        raise RuntimeError(f"No indexed repositories found in {settings.index_dir}")

    print(f"Index directory: {settings.index_dir}")
    print(f"Repository/model groups with searchable chunks: {len(groups)}")

    for (repo, model_name), collections in sorted(groups.items()):
        questions = list(IN_REPO_QUESTIONS + OFF_TOPIC_QUESTIONS)
        vectors = _encode_questions(model_name, questions, settings)
        if len(vectors) != len(questions):
            raise RuntimeError(f"{model_name} returned an unexpected number of embeddings")
        in_repo_distances = [
            _best_distance(client, collections, vector, settings.retrieval_top_k)
            for vector in vectors[: len(IN_REPO_QUESTIONS)]
        ]
        off_topic_distances = [
            _best_distance(client, collections, vector, settings.retrieval_top_k)
            for vector in vectors[len(IN_REPO_QUESTIONS) :]
        ]

        print(f"\nRepository: {repo} [{model_name}]")
        misrouted: list[str] = []
        correct_count = 0
        question_routes = [
            *zip(IN_REPO_QUESTIONS, in_repo_distances),
            *zip(OFF_TOPIC_QUESTIONS, off_topic_distances),
        ]
        for index, (question, distance) in enumerate(question_routes):
            route = classify_question(
                question,
                distance,
                off_topic_distance=settings.off_topic_distance,
                repository_name=repo,
            )
            expected = (
                {"repo_question", "overview"}
                if index < len(IN_REPO_QUESTIONS)
                else {"off_topic"}
            )
            correct = route in expected
            correct_count += int(correct)
            label = "IN_REPO" if index < len(IN_REPO_QUESTIONS) else "OFF_TOPIC"
            print(f"  {label:8} {distance:.6f}  route={route}  {question}")
            if not correct:
                misrouted.append(f"{label}: {question} -> {route}")

        print(f"  Correct routes: {correct_count}/{len(question_routes)}")
        print("  Misrouted questions:")
        if misrouted:
            for item in misrouted:
                print(f"    - {item}")
        else:
            print("    (none)")


if __name__ == "__main__":
    main()
