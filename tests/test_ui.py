from contextlib import contextmanager

from app.ui import (
    RETRIEVAL_MODES,
    RETRIEVAL_MODE_HELP,
    _citation_chunks,
    _render_also_retrieved,
    _render_answer_status,
    _render_citations,
)


def test_retrieval_mode_options_default_to_vector_without_graph_option() -> None:
    assert RETRIEVAL_MODES == {
        "Vector": "vector",
        "Hybrid": "hybrid",
        "Hybrid + rerank": "hybrid+rerank",
    }
    assert RETRIEVAL_MODES[list(RETRIEVAL_MODES)[0]] == "vector"
    assert set(RETRIEVAL_MODE_HELP) == set(RETRIEVAL_MODES)


class FakeStreamlit:
    def __init__(self) -> None:
        self.expanders: list[tuple[str, dict[str, object]]] = []
        self.code_blocks: list[str] = []
        self.captions: list[str] = []

    @contextmanager
    def expander(self, label: str, **kwargs: object):
        self.expanders.append((label, kwargs))
        yield

    def subheader(self, _label: str) -> None:
        pass

    def code(self, text: str, **_kwargs: object) -> None:
        self.code_blocks.append(text)

    def markdown(self, _text: str) -> None:
        pass

    def caption(self, text: str) -> None:
        self.captions.append(text)


def test_ui_renders_cited_chunks_before_collapsed_also_retrieved_list() -> None:
    response = {
        "citations": [
            {
                "id": "cited",
                "marker": 2,
                "file": "src/cited.py",
                "start": 10,
                "end": 12,
            }
        ],
        "retrieved_chunks": [
            {
                "id": "cited",
                "file": "src/cited.py",
                "start": 10,
                "end": 12,
                "text": "cited snippet",
            }
        ],
        "also_retrieved": [
            {
                "id": "unused",
                "file": "src/unused.py",
                "start": 1,
                "end": 3,
                "text": "unused snippet",
            }
        ],
    }
    st = FakeStreamlit()

    assert _citation_chunks(response)[0][1]["id"] == "cited"
    _render_citations(response, st)
    _render_also_retrieved(response, st)

    assert st.expanders == [
        ("[2] src/cited.py:10-12", {}),
        ("Also retrieved (1)", {"expanded": False}),
    ]
    assert st.code_blocks == ["cited snippet", "unused snippet"]


def test_ui_labels_auto_attached_citation() -> None:
    response = {
        "citations": [
            {
                "id": "auto",
                "file": "src/provider.py",
                "start": 1,
                "end": 2,
                "auto_attached": True,
            }
        ],
        "retrieved_chunks": [
            {
                "id": "auto",
                "file": "src/provider.py",
                "start": 1,
                "end": 2,
                "text": "class WebsocketProvider: pass",
            }
        ],
    }
    st = FakeStreamlit()

    _render_citations(response, st)

    assert st.expanders == [("src/provider.py:1-2", {})]
    assert st.captions == ["auto-attached"]


def test_ui_deduplicates_cited_chunks_and_keeps_marker_label() -> None:
    chunk = {
        "id": "shared",
        "file": "src/shared.py",
        "start": 3,
        "end": 4,
        "text": "shared snippet",
    }
    response = {
        "citations": [
            {
                "id": "shared",
                "marker": 1,
                "auto_attached": True,
                "file": "src/shared.py",
                "start": 3,
                "end": 4,
            },
            {
                "id": "shared",
                "marker": 2,
                "file": "src/shared.py",
                "start": 3,
                "end": 4,
            },
        ],
        "retrieved_chunks": [chunk],
    }
    st = FakeStreamlit()

    citation_chunks = _citation_chunks(response)
    _render_citations(response, st)

    assert len(citation_chunks) == 1
    assert citation_chunks[0][0]["marker"] == 2
    assert st.expanders == [("[2] src/shared.py:3-4", {})]
    assert st.code_blocks == ["shared snippet"]


def test_greeting_and_off_topic_do_not_show_status_warnings() -> None:
    st = FakeStreamlit()

    _render_answer_status({"status": "supported", "route": "greeting"}, st)
    _render_answer_status({"status": "off_topic", "route": "off_topic"}, st)

    assert st.captions == []
