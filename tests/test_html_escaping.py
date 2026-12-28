"""Text from a data file must reach every HTML page as text, never as markup.

One payload is planted in every string a dataset, a compare label, or a
provider reply can supply. Each rendered page is then parsed: the payload may
appear escaped, but it must never produce an element or an attribute.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

import polars as pl
import pytest

from saturn.compare import compare_dataframes
from saturn.insights import Critique, Insight, InsightBundle
from saturn.profilers import Alert, profile_dataframe
from saturn.report import (
    assemble,
    render_compare_html,
    render_html,
    write_compare_findings,
    write_findings,
)


def payload(tag: str) -> str:
    """Breaks out of quoted attributes, raw-text elements, and element text."""
    return (
        f"x\" onmouseover=\"pwn('{tag}')\" y='z' onfocus='pwn(1)' "
        f"></script></title></style></textarea><svg onload=pwn('{tag}')>"
    )


RAW_MARKER = "<svg onload=pwn"
ESCAPED_MARKER = "&lt;svg onload=pwn"

NUM = payload("num-col")
TXT = payload("txt-col")
CAT = payload("cat-col")


class _Audit(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.problems: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "svg" and any(name == "onload" for name, _ in attrs):
            self.problems.append(f"<{tag}> element created from data")
        for name, value in attrs:
            if name.startswith("on") and "pwn" in (value or ""):
                self.problems.append(f"{name} handler on <{tag}>")
            if name in {"href", "src", "action"} and "pwn" in (value or "").split("#")[0]:
                self.problems.append(f"{name} on <{tag}> carries data")


def assert_inert(html: str, *, expect_payload: bool = True) -> None:
    assert RAW_MARKER not in html
    audit = _Audit()
    audit.feed(html)
    audit.close()
    assert audit.problems == []
    # Escaping must happen once, not twice.
    assert "&amp;lt;" not in html
    assert "&amp;quot;" not in html and "&amp;#34;" not in html
    if expect_payload:
        assert ESCAPED_MARKER in html, "the page never rendered the payload"


def _hostile_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            NUM: [1.0, 2.0, 3.0, 4.0, 50.0, 6.0],
            TXT: [payload(f"cell-{i}") + " long enough to be free text " * 3 for i in range(6)],
            CAT: [payload("cat-a"), payload("cat-a"), payload("cat-b"), "plain", "plain", "plain"],
        }
    )


def _hostile_bundle(scope_dataset: str, column: str) -> InsightBundle:
    critique = Critique(
        reviewer_model=payload("reviewer"),
        verdict=payload("verdict"),
        reason=payload("reason"),
    )
    return InsightBundle(
        providers=[payload("provider")],
        insights=[
            Insight(
                scope=scope_dataset,
                target="__global__",
                narrative=payload("narrative"),
                confidence=payload("confidence"),
                evidence_keys=[payload("evidence")],
                model=payload("model"),
                critiques=[critique],
                featured_charts=[
                    {"column": NUM, "kind": "numeric", "caption": payload("caption")},
                    {"column": CAT, "kind": "categorical", "caption": payload("caption")},
                ],
            ),
            Insight(
                scope="column",
                target=column,
                narrative=payload("col-narrative"),
                confidence=payload("col-confidence"),
                evidence_keys=[],
                model=payload("col-model"),
                critiques=[critique],
                role=payload("role"),
                treatment=payload("treatment"),
            ),
        ],
        total_usage={"input_tokens": 10, "output_tokens": 5},
        errors=[
            {"where": payload("where"), "type": payload("type"), "message": payload("message")}
        ],
    )


def _hostile_profile():
    frame = _hostile_frame()
    schema = {NUM: "numeric", TXT: "text", CAT: "categorical"}
    results = profile_dataframe(frame, schema)
    for result in results:
        result.alerts.append(
            Alert(level=payload("level"), code=payload("code"), message=payload("alert"))
        )
        result.stats[payload("stat-key")] = payload("stat-value")
    data = assemble(
        source=payload("source"),
        row_count=frame.height,
        sampled_rows=frame.height,
        seed=1,
        schema=schema,
        results=results,
        correlation_frame=frame.with_columns((pl.col(NUM) * 2).alias(payload("num2"))),
    )
    data.language_counts = {payload("lang"): 3, "en": 2}
    from saturn.charts import language_chart

    data.language_chart_html = language_chart(data.language_counts)
    data.insight_bundle = _hostile_bundle("dataset", TXT)
    return data


def _hostile_compare():
    frame = _hostile_frame()
    other = frame.with_columns(pl.col(NUM) * 3).rename({CAT: payload("only-b")})
    report = compare_dataframes(
        frame,
        other,
        label_a=payload("label-a"),
        label_b=payload("label-b"),
        source_a=payload("source-a"),
        source_b=payload("source-b"),
    )
    for column in report.columns:
        column.notes.append(payload("note"))
        for side in (column.a, column.b):
            if side is not None:
                side.alerts.append(
                    Alert(level=payload("level"), code=payload("code"), message=payload("alert"))
                )
    report.insight_bundle = _hostile_bundle("compare", TXT)
    return report


def test_profile_report_renders_hostile_text_inert(tmp_path: Path):
    html = render_html(_hostile_profile(), tmp_path / "report.html").read_text(encoding="utf-8")
    assert_inert(html)
    # The reported case: a column name and a cell, as element text.
    assert "<script>alert(1)</script>" not in html


def test_reported_script_and_image_payloads_are_escaped(tmp_path: Path):
    image = "<img src=x onerror=alert(1)>"
    script = "<script>alert(1)</script>"
    frame = pl.DataFrame({image: [script, "safe"]})
    schema = {image: "categorical"}
    data = assemble(
        source="synthetic",
        row_count=2,
        sampled_rows=2,
        seed=1,
        schema=schema,
        results=profile_dataframe(frame, schema),
    )
    html = render_html(data, tmp_path / "report.html").read_text(encoding="utf-8")

    assert script not in html
    assert image not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html


def test_compare_report_renders_hostile_text_inert(tmp_path: Path):
    html = render_compare_html(_hostile_compare(), tmp_path / "compare.html").read_text(
        encoding="utf-8"
    )
    assert_inert(html)
    # Labels reach <title>, where an unescaped </title> would end the element.
    title = html[html.index("<title>") : html.index("</title>")]
    assert ESCAPED_MARKER in title


@pytest.fixture
def hostile_viewer(tmp_path: Path):
    pytest.importorskip("flask")
    from saturn.viewer.app import create_app

    profile = _hostile_profile()
    write_findings(profile, tmp_path / "profile.json")
    render_html(profile, tmp_path / "profile.html")
    compare = _hostile_compare()
    write_compare_findings(compare, tmp_path / "compare.json")
    render_compare_html(compare, tmp_path / "compare.html")
    (tmp_path / "profile.notes.md").write_text(
        f"# note\n\n{payload('notes')}\n\n<script>pwn('notes')</script>\n\n"
        f"[link](javascript:pwn('notes'))\n",
        encoding="utf-8",
    )
    app = create_app(findings_dir=tmp_path, testing=True)
    return app.test_client()


@pytest.mark.parametrize(
    "url",
    [
        "/",
        "/view/profile",
        "/view/profile?view=notebook",
        "/view/compare",
        "/view/compare?view=notebook",
        "/view/profile.html",
        "/view/compare.html",
    ],
)
def test_viewer_pages_render_hostile_text_inert(hostile_viewer, url: str):
    response = hostile_viewer.get(url)
    assert response.status_code == 200
    assert_inert(response.get_data(as_text=True))


def test_viewer_notes_keep_their_sanitised_markup(hostile_viewer):
    html = hostile_viewer.get("/view/profile").get_data(as_text=True)
    notes = html[html.index('class="notes-body"') :][:2000]

    assert "<h1" in notes  # sanitised markdown is still markup, not escaped text
    assert "<script>pwn" not in html
    assert "javascript:pwn" not in html


def test_viewer_job_page_escapes_error_text(tmp_path: Path):
    pytest.importorskip("flask")
    from saturn.viewer import runner
    from saturn.viewer.app import create_app

    app = create_app(findings_dir=tmp_path, testing=True)
    job = runner.Job(
        id="hostilejob",
        kind=payload("job-kind"),
        status="error",
        message=payload("job-message"),
        error=payload("job-error"),
    )
    with runner._LOCK:
        runner._JOBS[job.id] = job
    try:
        response = app.test_client().get(f"/jobs/{job.id}")
    finally:
        with runner._LOCK:
            runner._JOBS.pop(job.id, None)

    assert response.status_code == 200
    assert_inert(response.get_data(as_text=True))


def test_viewer_batch_page_escapes_log_lines(tmp_path: Path, monkeypatch):
    pytest.importorskip("flask")
    from saturn.viewer.app import create_app

    log = tmp_path / "batch.log"
    log.write_text(
        "=== batch start: 2 candidates\n" + "✗ analyze failed " + payload("log") + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SATURN_BATCH_LOG", str(log))
    response = create_app(findings_dir=tmp_path, testing=True).test_client().get("/batch")

    assert response.status_code == 200
    assert_inert(response.get_data(as_text=True))


def test_static_reports_are_served_sandboxed(hostile_viewer):
    for url in ("/view/profile.html", "/view/compare.html"):
        policy = hostile_viewer.get(url).headers.get("Content-Security-Policy", "")
        assert policy.startswith("sandbox allow-scripts")
        assert "connect-src 'none'" in policy
