import pytest

from generation.router import classify_question


@pytest.mark.parametrize(
    "question",
    [
        "hi",
        "HELLO!!!",
        "hey...",
        "Good morning!",
        "thanks",
        "Thank you!!!",
        "Thanks a lot!",
        "bye.",
        "Bye for now!",
        "How are you?",
        "Hi there!",
        "Good morning, how are you?",
    ],
)
def test_greeting_variants_are_routed_before_distance_check(question: str) -> None:
    assert classify_question(question, 1.5, off_topic_distance=0.8) == "greeting"


@pytest.mark.parametrize(
    "question",
    [
        "What is this project?",
        "What is the Codebase Q&A repository?",
        "What is this app?",
        "Summarize this repository",
        "Give me a summary of the repo",
        "Overview",
        "What does this project do?",
        "What can it do?",
        "Explain this repo",
        "Tell me about this project",
    ],
)
def test_overview_phrases_route_to_overview(question: str) -> None:
    assert classify_question(question, 1.5, off_topic_distance=0.8) == "overview"


@pytest.mark.parametrize(
    "question",
    [
        "what is DevRoom?",
        "what is dev room?",
        "tell me about devroom",
    ],
)
def test_selected_repository_name_routes_to_overview(question: str) -> None:
    assert (
        classify_question(question, 1.5, repository_name="owner/DevRoom")
        == "overview"
    )


def test_repository_name_variants_route_to_overview() -> None:
    assert (
        classify_question(
            "What's code base qa?",
            1.5,
            repository_name="owner/code-base-qa",
        )
        == "overview"
    )


@pytest.mark.parametrize(
    "question",
    [
        "What is the weather today?",
        "Write a poem about the ocean",
        "Who is the president?",
        "Give me a recipe for pancakes",
        "Tell me a joke",
        "What is 19 times 23?",
        "What is the football score?",
        "Recommend a movie",
        "Translate a sentence into French",
        "What is the stock price?",
    ],
)
def test_high_distance_non_code_questions_are_off_topic(question: str) -> None:
    assert classify_question(question, 0.9, off_topic_distance=0.8) == "off_topic"


@pytest.mark.parametrize(
    "question",
    [
        "What is Socket.IO?",
        "How does get_user_id work?",
        "Where is createUser defined?",
        "Explain `src/app.py`",
    ],
)
def test_code_like_questions_remain_repository_questions(question: str) -> None:
    assert classify_question(question, 1.5, off_topic_distance=0.8) == "repo_question"


def test_low_or_missing_distance_does_not_route_off_topic() -> None:
    assert classify_question("Tell me a joke", 0.8, off_topic_distance=0.8) == "off_topic"
    assert classify_question("Tell me a joke", None, off_topic_distance=0.8) == "off_topic"


def test_default_distance_routes_weather_question_off_topic(monkeypatch) -> None:
    monkeypatch.setattr(
        "generation.router.load_settings",
        lambda: type("SettingsStub", (), {"off_topic_distance": 0.50})(),
    )
    assert classify_question("what's the weather today?", 0.49) == "off_topic"


def test_low_distance_login_question_remains_repository_question() -> None:
    assert classify_question("how does login work?", 0.45) == "repo_question"


@pytest.mark.parametrize(
    "question",
    ["what are its main features?", "what is this?"],
)
def test_repository_references_are_not_off_topic_above_distance_threshold(
    question: str,
) -> None:
    assert classify_question(question, 0.525) in {"repo_question", "overview"}


def test_chit_chat_routes_off_topic_independent_of_distance() -> None:
    assert classify_question("tell me a joke", 0.1) == "off_topic"


def test_backticked_name_is_never_off_topic() -> None:
    assert classify_question("tell me a joke about `cats`", 0.9) == "repo_question"


def test_selected_repository_name_prevents_off_topic_routing() -> None:
    assert (
        classify_question(
            "Is sample weather nice?",
            0.9,
            repository_name="owner/sample",
        )
        == "repo_question"
    )
