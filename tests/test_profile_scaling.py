"""Test bounded text profiling, cardinality inference, and model provenance."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import polars as pl

from saturn import profilers
from saturn.ingestion import adapter_for
from saturn.report import assemble, render_html, write_findings


def test_large_low_relative_cardinality_is_categorical(tmp_path):
    # More distinct values than the absolute cutoff, with a small unique share.
    source = tmp_path / "authors.parquet"
    frame = pl.DataFrame({"author": [f"author-{i % 1100}" for i in range(120_000)]})
    frame.write_parquet(source)

    adapter = adapter_for(str(source))
    assert adapter.load_dataframe().height == frame.height
    assert adapter.schema().columns["author"] == "categorical"


def test_near_unique_text_omits_the_top_value_table():
    frame = pl.DataFrame({"description": [f"unique entry {i}" for i in range(2400)]})
    report, = profilers.profile_dataframe(frame, {"description": "text"})
    assert report.n_unique == frame.height
    assert not report.extras.get("top_values")


def test_vocabulary_has_row_and_character_limits():
    # The common token makes the exact number of tokenized rows observable.
    value = "anchor " + "abc " * 130 + "token_after_character_limit"
    frame = pl.DataFrame({"description": [value] * 20_005})
    report, = profilers.profile_dataframe(frame, {"description": "text"})

    words = dict(report.extras["top_words"])
    assert words["anchor"] == 20_000
    assert "token_after_character_limit" not in words


def test_json_blob_vocabulary_is_skipped():
    blob = json.dumps({"body": "descriptive text " * 200})
    frame = pl.DataFrame({"payload": [blob] * 5})
    report, = profilers.profile_dataframe(frame, {"payload": "text"})

    assert report.n == frame.height
    assert not report.extras.get("top_words")
    assert report.extras.get("vocab_skipped")


def test_present_language_model_is_used_and_attributed(tmp_path, monkeypatch):
    model = tmp_path / "lid.176.bin"
    model.write_bytes(b"test stub")
    monkeypatch.setenv("SATURN_FASTTEXT_LID", str(model))
    observed = []

    def predict(strings, *, k):
        observed.extend(strings)
        return [["__label__fr"] for _ in strings], [[1.0] for _ in strings]

    def load_model(path):
        assert path == str(model)
        return SimpleNamespace(predict=predict)

    monkeypatch.setitem(sys.modules, "fasttext", SimpleNamespace(load_model=load_model))
    value = "Le chat dort sur le canapé."
    frame = pl.DataFrame({"caption": [value] * 6})
    schema = {"caption": "text"}
    results = profilers.profile_dataframe(frame, schema)
    assert observed == [value] * 6
    report = assemble(source="local-test", row_count=6, sampled_rows=6, seed=42,
                      schema=schema, results=results)
    payload = json.loads(write_findings(report, tmp_path / "profile.json").read_text(encoding="utf-8"))
    assert payload["language_counts"] == {"fr": 6}
    assert payload["attributions"][0]["license"] == "CC-BY-SA-3.0"
    html = render_html(report, tmp_path / "profile.html").read_text(encoding="utf-8")
    footer = html.split("<footer", 1)[1].split("</footer>", 1)[0]
    assert "CC-BY-SA-3.0" in footer
    assert "fastText lid.176" in footer
