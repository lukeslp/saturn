import math

import polars as pl
import pytest

from saturn.ingestion import FileAdapter, reservoir_sample
from saturn.profilers import profile_columns, profile_dataframe


@pytest.mark.parametrize("format,writer", [
    ("csv", "write_csv"),
    ("tsv", "write_csv"),
    ("json", "write_json"),
    ("jsonl", "write_ndjson"),
    ("ndjson", "write_ndjson"),
    ("parquet", "write_parquet"),
])
def test_sampled_and_full_profiles_agree_on_missing_values(tmp_path, format, writer):
    path = tmp_path / f"data.{format}"
    frame = pl.DataFrame({
        "name": ["Maple", None, "Cedar"],
        "id": [1, None, 3],
        "amount": [1.25, math.nan, None],
        "literal": ["nan", "Fir", "nan"],
    })
    kwargs = {"separator": "\t"} if format == "tsv" else {}
    getattr(frame, writer)(path, **kwargs)
    sampled = FileAdapter(path)
    full = FileAdapter(path)
    records, seen = reservoir_sample(sampled.iter_batches(), n=3)
    sampled_results = {
        result.column: result for result in profile_columns(sampled.schema().columns, records)
    }
    full_frame = full.load_dataframe()
    full_results = {
        result.column: result for result in profile_dataframe(full_frame, full.schema().columns)
    }

    assert seen == 3
    for column, nulls, unique in [("name", 1, 2), ("id", 1, 2), ("amount", 2, 1)]:
        for result in (sampled_results[column], full_results[column]):
            assert (result.n_null, result.null_rate, result.n_unique) == (nulls, nulls / 3, unique)
    assert dict(sampled_results["name"].extras["top_values"]) == {"Maple": 1, "Cedar": 1}
    assert [row["name"] for row in records] == ["Maple", None, "Cedar"]
    assert [row["id"] for row in records] == [1, None, 3]
    assert type(records[0]["id"]) is int
    assert type(records[0]["amount"]) is float
    assert records[0]["amount"] == 1.25
    assert [row["literal"] for row in records] == ["nan", "Fir", "nan"]
    if format != "tsv":  # TSV uses Polars directly, where NaN remains a float.
        assert [row["amount"] for row in records] == [1.25, None, None]
