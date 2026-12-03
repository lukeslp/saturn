"""Seeded invariants for the full and streaming stats passes."""

from __future__ import annotations

import json
import random

import polars as pl
import pytest
from typer.testing import CliRunner

from saturn.cli import app
from saturn.ingestion import reservoir_sample
from saturn.profilers import profile_columns, profile_dataframe
from saturn.report import DatasetMeta, ReportData


CASES = 220
SCHEMA = {"amount": "numeric", "caption": "text", "group": "categorical"}
DTYPES = {"amount": pl.Int64, "caption": pl.String, "group": pl.String}


def _tables(seed):
    rng = random.Random(seed)
    for _ in range(CASES):
        yield [
            {"amount": rng.choice([None, None, -2, 0, 0, 3, 11]),
             "caption": rng.choice([None, None, "東京", "été", "café 🌙", "un mot"]),
             "group": rng.choice([None, "猫", "犬", "犬"])}
            for _ in range(rng.randint(1, 30))
        ]


def test_profile_counts_match_the_rows():
    seed = 19823
    for case, rows in enumerate(_tables(seed)):
        frame = pl.DataFrame(rows, schema=DTYPES)
        for path, results in (
            ("full", profile_dataframe(frame, SCHEMA, sample_seed=seed)),
            ("sample", profile_columns(SCHEMA, rows)),
        ):
            for result in results:
                context = f"seed={seed}, case={case}, path={path}, column={result.column}, input={rows!r}"
                non_null = [row[result.column] for row in rows if row[result.column] is not None]
                assert result.n == len(rows), context
                assert result.n_null == len(rows) - len(non_null), context
                assert 0 <= 100 * result.null_rate <= 100, context
                assert result.null_rate == pytest.approx(result.n_null / len(rows)), context
                if non_null or result.n_unique is not None:
                    assert result.n_unique == len(set(non_null)) <= len(non_null), context


def _findings(frame, seed):
    data = ReportData(
        meta=DatasetMeta(source="generated", row_count=frame.height,
                         sampled_rows=frame.height, seed=seed),
        schema=SCHEMA,
        results=profile_dataframe(frame, SCHEMA, sample_seed=seed),
    )
    payload = json.loads(json.dumps(data.to_findings(), allow_nan=False))
    payload["meta"].pop("generated_at")
    return payload


def test_full_profile_json_is_deterministic():
    seed = 39
    for case, rows in enumerate(_tables(seed)):
        frame = pl.DataFrame(rows, schema=DTYPES)
        assert _findings(frame, seed) == _findings(frame, seed), (
            f"seed={seed}, case={case}, input={rows!r}"
        )


def test_shuffling_rows_preserves_order_independent_stats():
    seed = 19983
    rng = random.Random(seed)
    for case, rows in enumerate(_tables(seed)):
        shuffled = rows.copy()
        rng.shuffle(shuffled)
        original = _findings(pl.DataFrame(rows, schema=DTYPES), seed)
        permuted = _findings(pl.DataFrame(shuffled, schema=DTYPES), seed)
        for first, second in zip(original["columns"], permuted["columns"]):
            context = f"seed={seed}, case={case}, column={first['column']}, input={rows!r}"
            for field in ("n", "n_null", "n_unique", "null_rate"):
                assert first[field] == second[field], f"{context}, field={field}"
            # A tied most frequent value and positional previews can vary.
            for key, value in first["stats"].items():
                if key != "top_value":
                    assert second["stats"][key] == pytest.approx(value), f"{context}, stat={key}"


def test_reservoir_respects_sample_limit_and_seed():
    seed = 90522
    rng = random.Random(seed)
    for case, rows in enumerate(_tables(seed)):
        limit = rng.randint(1, len(rows) + 5)
        batch_size = rng.randint(1, len(rows))
        batches = [rows[i:i + batch_size] for i in range(0, len(rows), batch_size)]
        sample, seen = reservoir_sample(iter(batches), n=limit, seed=seed)
        context = f"seed={seed}, case={case}, limit={limit}, batches={batches!r}"
        assert seen == len(rows), context
        assert len(sample) == min(seen, limit), context
        assert (sample, seen) == reservoir_sample(iter(batches), n=limit, seed=seed), context


@pytest.mark.parametrize("limit", [1, 13, 80])
def test_analyze_sample_option_is_seeded_and_bounded(tmp_path, limit):
    seed = 164
    rng = random.Random(seed)
    values = rng.sample(range(1000), 47)
    source = tmp_path / "data.parquet"
    pl.DataFrame({"value": values}).write_parquet(source)
    path = tmp_path / "sample.json"
    html = tmp_path / "sample.html"
    cli = CliRunner()
    options = ["analyze", str(source), "--sample", str(limit), "--seed", str(seed),
               "--findings", str(path), "--out", str(html)]
    context = f"seed={seed}, limit={limit}, input={values!r}"
    findings = []
    for _ in range(2):
        result = cli.invoke(app, options)
        assert result.exit_code == 0, f"{context}\n{result.output}\n{result.exception!r}"
        assert "sample mode" in result.output, context
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["meta"]["seed"] == seed, context
        assert payload["meta"]["row_count"] == len(values), context
        assert payload["meta"]["sampled_rows"] == min(len(values), limit), context
        assert payload["columns"][0]["n"] == min(len(values), limit), context
        assert html.is_file(), context
        payload["meta"].pop("generated_at")
        findings.append(payload)
    assert findings[0] == findings[1], context
