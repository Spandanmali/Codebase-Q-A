from contextlib import contextmanager

from app.ui import _citation_chunks, _render_also_retrieved, _render_citations


class FakeStreamlit:
    def __init__(self) -> None:
        self.expanders: list[tuple[str, dict[str, object]]] = []
        self.code_blocks: list[str] = []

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
