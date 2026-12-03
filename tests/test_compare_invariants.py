"""Compare slices in both directions and verify their exported deltas."""

from __future__ import annotations

import json
import re
from html import unescape

import polars as pl
import pytest
from typer.testing import CliRunner

from saturn.cli import app
from saturn.compare import compare_dataframes
from saturn.report import render_compare_html, write_compare_findings
from saturn.viewer.loader import load_findings
from tests.html_resources import ReportResources


@pytest.fixture
def compare_frames(monkeypatch):
    english = "The blue train arrives early."
    spanish = "El tren azul llega temprano a la estación."
    french = "Le train bleu arrive tôt dans la matinée."

    def detect_languages(series):
        # Use known languages for these sentences to exercise overlap math.
        languages = {english: "en", spanish: "es", french: "fr"}
        return {languages[value]: series.to_list().count(value)
                for value in set(series.drop_nulls())}

    monkeypatch.setattr("saturn.profilers._detect_languages", detect_languages)
    left = pl.DataFrame({
        "amount": [1, 2, 5, 9, 11, 12],
        "caption": [english] * 4 + [spanish] * 2,
        "category": ["north"] * 4 + ["south"] * 2,
    })
    right = pl.DataFrame({
        "amount": [3, 5, 9, 10, 11, None],
        "caption": [english] * 3 + [french] * 2 + [None],
        "category": ["north", "south", "east", "east", "east", "east"],
    })
    return left, right


def _compare(left, right, schema=None):
    return compare_dataframes(
        left, right, label_a="Before", label_b="After", source_a="left", source_b="right",
        schema_a=schema, schema_b=schema,
    )


SCHEMA = {"amount": "numeric", "caption": "text", "category": "categorical"}


def test_identical_slices_have_zero_deltas_and_full_overlap(compare_frames):
    left, _ = compare_frames
    report = _compare(left, left, SCHEMA)
    for column in report.columns:
        signed = {key: value for key, value in column.delta.items() if key.endswith("_delta")}
        assert "null_rate_delta" in signed, column.column
        assert all(value == 0 for value in signed.values()), (column.column, signed)
    by_column = {column.column: column.delta for column in report.columns}
    assert by_column["category"]["top_value_jaccard"] == 1
    assert by_column["caption"]["top_value_jaccard"] == 1
    assert by_column["caption"]["language_jaccard"] == 1


def test_swapping_slices_flips_signed_deltas_and_preserves_overlap(compare_frames):
    left, right = compare_frames
    forward = _compare(left, right, SCHEMA)
    reverse = {column.column: column.delta for column in _compare(right, left, SCHEMA).columns}

    overlaps = {}
    signed = {}
    for column in forward.columns:
        for key, value in column.delta.items():
            if key.endswith("_delta"):
                assert reverse[column.column][key] == pytest.approx(-value), (column.column, key)
                signed[key] = value
            elif key.endswith("_jaccard"):
                assert reverse[column.column][key] == value, (column.column, key)
                overlaps[column.column, key] = value
    assert all(signed[key] != 0 for key in ("mean_delta", "len_mean_delta", "entropy_delta"))
    assert overlaps["caption", "language_jaccard"] == pytest.approx(1 / 3)
    assert overlaps["category", "top_value_jaccard"] == pytest.approx(2 / 3)


def test_divergence_increases_as_numeric_mean_moves_away():
    baseline = pl.DataFrame({"measure": [97, 98, 100, 102, 103]})
    scores = []
    for shift in (0, 10, 20, 40, 80):
        shifted = baseline.with_columns(pl.col("measure") + shift)
        entries = _compare(baseline, shifted).divergence_summary()
        scores.append(entries[0]["score"] if entries else 0)
    assert scores == sorted(scores)
    assert scores[0] == 0 < scores[-1]


# The visible metric names are the HTML interface. Map their labels to the
# machine-readable finding fields without using the renderer's delta filter.
METRICS = {
    "distinct": "n_unique_delta", "mean": "mean_delta", "median": "median_delta",
    "std": "std_delta", "q1": "q1_delta", "q3": "q3_delta", "min": "min_delta",
    "max": "max_delta", "outlier rate": "outlier_rate_delta", "skew": "skew_delta",
    "null rate": "null_rate_delta", "mean length": "len_mean_delta",
    "median length": "len_median_delta", "p95 length": "len_p95_delta",
    "mean words": "word_mean_delta", "duplicate rate": "duplicate_rate_delta",
    "vocab size (top-K)": "vocab_size_delta", "entropy": "entropy_delta",
    "top-value overlap": "top_value_jaccard", "top-word overlap": "top_word_jaccard",
    "language overlap": "language_jaccard", "languages only in a": "languages_only_a",
    "languages only in b": "languages_only_b",
}


def test_exported_compare_html_and_json_show_the_same_deltas(tmp_path, compare_frames):
    report = _compare(*compare_frames, SCHEMA)
    json_path = write_compare_findings(report, tmp_path / "pair.json")
    html_path = render_compare_html(report, tmp_path / "pair.html")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert load_findings(json_path).raw == payload
    html = html_path.read_text(encoding="utf-8")
    resources = ReportResources(html)
    assert not resources.assets
    assert not resources.external_urls
    assert "Plotly.newPlot" in html
    assert "Most divergent columns" in html

    for i, column in enumerate(payload["columns"], start=1):
        content = html.split(f'<section id="col-{i}">', 1)[1].split("</section>", 1)[0]
        rows = re.findall(r'<div class="delta-row">(.*?)\s*</div>\s*</div>', content, re.S)
        visible = set()
        for row in rows:
            label = unescape(re.search(r'<div class="key">(.*?)</div>', row)[1])
            json_key = METRICS[label]
            visible.add(json_key)
            expected = column["delta"][json_key]
            if isinstance(expected, list):
                assert ", ".join(expected) in row, (column["column"], label)
            else:
                displayed = re.search(r'<div class="d[^"]*">\s*(.*?)\s*</div>', row)[1]
                assert float(displayed.replace(",", "")) == pytest.approx(expected, abs=0.0005), (
                    column["column"], label
                )
        assert visible == {
            key for key in column["delta"]
            if key.endswith(("_delta", "_jaccard")) or key.startswith("languages_only_")
        }, column["column"]


def test_compare_by_filters_requested_slices_and_uses_labels(tmp_path):
    source = tmp_path / "slices.csv"
    source.write_text("slice,score\nleft,1\nleft,3\nright,8\nright,10\nother,99\n", encoding="utf-8")
    output = tmp_path / "comparison.html"
    findings = tmp_path / "comparison.json"
    result = CliRunner().invoke(app, [
        "compare", str(source), "--by", "slice", "--values", "left,right",
        "--label-a", "Baseline", "--label-b", "Candidate",
        "--out", str(output), "--findings", str(findings),
    ])

    assert result.exit_code == 0, (result.output, result.exception)
    assert "Baseline (2) vs Candidate (2)" in result.output
    data = json.loads(findings.read_text(encoding="utf-8"))
    assert (data["a"]["label"], data["b"]["label"]) == ("Baseline", "Candidate")
    assert (data["a"]["row_count"], data["b"]["row_count"]) == (2, 2)
    score = next(col for col in data["columns"] if col["column"] == "score")
    assert score["delta"]["mean_delta"] == 7
    assert "Candidate" in output.read_text(encoding="utf-8")
