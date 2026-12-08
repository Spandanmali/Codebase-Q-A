import json

from generation.support import check_support


def test_check_support_maps_yes_from_mock_llm() -> None:
    def mock_llm(prompt: str) -> str:
        assert "CLAIM:" in prompt
        assert "CITED CODE:" in prompt
        return json.dumps({"verdict": "yes"})

    assert check_support("returns the user's name", "return user.name", llm=mock_llm) == (
        "likely_supported",
        1.0,
    )


def test_check_support_maps_partial_from_mock_llm() -> None:
    assert check_support(
        "returns the user's name and email",
        "return user.name",
        llm=lambda _prompt: '{"verdict":"partial"}',
    ) == ("unclear", 0.5)


def test_check_support_uses_lexical_fallback_for_malformed_llm_output() -> None:
    label, score = check_support(
        "returns the user's name",
        "return user.name",
        llm=lambda _prompt: "not json",
    )

    assert label == "unclear"
    assert score == 0.5


def test_check_support_marks_irrelevant_citation_unsupported() -> None:
    assert check_support(
        "deletes the account",
        "def format_date(value): return value.isoformat()",
        llm=lambda _prompt: '{"verdict":"malformed"}',
    ) == ("unsupported", 0.0)
