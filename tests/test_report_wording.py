"""The static report says which rows it was computed from."""

from __future__ import annotations

from pathlib import Path

from saturn.profilers import profile_columns
from saturn.report import assemble, render_html


def _render(tmp_path: Path, mode: str) -> str:
    rows = [{"score": 1.0}, {"score": 2.0}, {"score": 3.0}]
    data = assemble(
        source="synthetic",
        row_count=3 if mode == "full" else 900,
        sampled_rows=3,
        seed=1,
        schema={"score": "numeric"},
        results=profile_columns({"score": "numeric"}, rows),
        mode=mode,
    )
    return render_html(data, tmp_path / f"{mode}.html").read_text(encoding="utf-8")


def test_full_corpus_report_does_not_claim_to_be_a_sample(tmp_path: Path):
    html = _render(tmp_path, "full")
    body = html[html.index("<body>") :]

    assert "reservoir sample" not in body
    assert "Profiled sample" not in body
    assert "Report generated from the full corpus" in body
    assert "full corpus n=3" in body


def test_sampled_report_says_it_is_a_sample(tmp_path: Path):
    html = _render(tmp_path, "sample")
    body = html[html.index("<body>") :]

    assert "seeded reservoir sample of 3 rows" in body
    assert "Profiled sample" in body
    assert "full corpus" not in body
