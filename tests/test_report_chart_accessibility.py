"""Every chart in a static report has a name and its numbers as a table."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

import polars as pl

from saturn.compare import compare_dataframes
from saturn.profilers import profile_dataframe
from saturn.report import assemble, render_compare_html, render_html


class _Figures(HTMLParser):
    """Collect, per <figure>, its caption text and whether it holds a chart and a table."""

    def __init__(self) -> None:
        super().__init__()
        self.figures: list[dict] = []
        self.loose_charts = 0
        self._depth = 0
        self._in_caption = False

    def handle_starttag(self, tag, attrs):
        classes = dict(attrs).get("class") or ""
        if tag == "figure":
            self._depth += 1
            self.figures.append({"caption": "", "chart": False, "table": False, "summary": False})
        elif tag == "figcaption" and self._depth:
            self._in_caption = True
        elif "plotly-graph-div" in classes:
            if self._depth:
                self.figures[-1]["chart"] = True
            else:
                self.loose_charts += 1
        elif tag == "table" and self._depth:
            self.figures[-1]["table"] = True
        elif tag == "summary" and self._depth:
            self.figures[-1]["summary"] = True

    def handle_endtag(self, tag):
        if tag == "figure":
            self._depth -= 1
        elif tag == "figcaption":
            self._in_caption = False

    def handle_data(self, data):
        if self._in_caption:
            self.figures[-1]["caption"] += data


def _figures(html: str) -> _Figures:
    parser = _Figures()
    parser.feed(html)
    return parser


def test_compare_charts_have_a_name_and_a_data_table(tmp_path: Path):
    left = pl.DataFrame({"score": [1.0, 2.0, 4.0, 8.0], "note": ["a b c d e f"] * 4})
    right = left.with_columns(pl.col("score") * 2)
    report = compare_dataframes(
        left, right, label_a="before", label_b="after", source_a="a", source_b="b",
        schema_a={"score": "numeric", "note": "text"},
        schema_b={"score": "numeric", "note": "text"},
    )
    html = render_compare_html(report, tmp_path / "compare.html").read_text(encoding="utf-8")
    parsed = _figures(html)

    assert parsed.loose_charts == 0
    assert len(parsed.figures) == 2
    for figure in parsed.figures:
        assert figure["chart"] and figure["table"] and figure["summary"]
        assert "before versus after" in figure["caption"]
    assert "Comparison chart for score" in parsed.figures[0]["caption"]
    assert "Show data table" in html
    # The table carries both sides' bins and the share the chart draws.
    assert '<th scope="col">side</th>' in html
    assert "<td>before</td>" in html and "<td>after</td>" in html
    assert "<td>25.0%</td>" in html


def test_profile_charts_are_named_and_the_overview_table_has_headers(tmp_path: Path):
    frame = pl.DataFrame(
        {
            "score": [1.0, 2.0, 3.0, 4.0],
            "other": [2.0, 1.0, 5.0, 3.0],
            "city": ["Maple", "Maple", "Cedar", "Oak"],
        }
    )
    schema = {"score": "numeric", "other": "numeric", "city": "categorical"}
    data = assemble(
        source="synthetic",
        row_count=4,
        sampled_rows=4,
        seed=1,
        schema=schema,
        results=profile_dataframe(frame, schema),
        correlation_frame=frame,
    )
    html = render_html(data, tmp_path / "report.html").read_text(encoding="utf-8")
    parsed = _figures(html)

    assert parsed.loose_charts == 0
    captions = [figure["caption"] for figure in parsed.figures]
    assert "Null rate by column" in captions
    assert "Chart for score" in captions and "Chart for city" in captions
    assert all(figure["chart"] and figure["caption"].strip() for figure in parsed.figures)

    overview = html[html.index('<table class="meta-table">') : html.index("</table>")]
    assert "<caption" in overview
    assert overview.count('<th scope="row">') == 5
