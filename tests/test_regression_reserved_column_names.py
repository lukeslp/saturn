import polars as pl
import pytest

from saturn.compare import split_dataframe
from saturn.profilers import profile_columns, profile_dataframe


@pytest.mark.parametrize("column", ["count", "len", "n", "counts", "name", "column", "tree"])
def test_categorical_profile_accepts_generated_column_names(column):
    frame = pl.DataFrame({column: ["A", "B"]})
    schema = {column: "categorical"}
    for result in (
        profile_dataframe(frame, schema)[0],
        profile_columns(schema, frame.to_dicts())[0],
    ):
        assert result.column == column
        assert result.n_unique == 2
        assert dict(result.extras["top_values"]) == {"A": 1, "B": 1}


@pytest.mark.parametrize("column", ["count", "tree"])
@pytest.mark.parametrize("repeats", [1, 2], ids=["unique", "repeated"])
def test_text_profile_counts_duplicate_values_and_words(column, repeats):
    frame = pl.DataFrame({column: ["maple leaf"] * repeats + ["cedar"]})
    schema = {column: "text"}
    [full] = profile_dataframe(frame, schema)
    [sampled] = profile_columns(schema, frame.to_dicts())
    expected = {"maple leaf": repeats, "cedar": 1}
    assert dict(full.extras["top_values"]) == (expected if repeats > 1 else {})
    assert dict(sampled.extras["top_values"]) == expected
    for result in (full, sampled):
        assert dict(result.extras["top_words"]) == {"maple": repeats, "leaf": repeats, "cedar": 1}


@pytest.mark.parametrize("column", ["count", "len", "n", "counts", "name", "column", "tree"])
def test_split_accepts_generated_column_names(column):
    frame = pl.DataFrame({column: [1, 1, 2]})

    splits = split_dataframe(frame, column)

    assert [(label, part[column].to_list()) for label, part in splits] == [
        ("1", [1, 1]), ("2", [2]),
    ]
