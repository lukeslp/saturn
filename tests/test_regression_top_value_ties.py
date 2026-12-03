import polars as pl
import pytest

from saturn.compare import compare_dataframes
from saturn.profilers import profile_columns, profile_dataframe


@pytest.mark.parametrize("order", ["self", "reverse", "shuffle"])
def test_tied_categories_have_stable_top_values_and_no_divergence(order):
    values = [str(i) for i in range(100)]
    frame = pl.DataFrame({"x": values})
    other = {"self": frame, "reverse": frame.reverse(),
             "shuffle": frame.sample(fraction=1, shuffle=True, seed=42)}[order]

    report = compare_dataframes(frame, other, label_a="A", label_b="B", source_a="a", source_b="b")

    expected = [(value, 1) for value in sorted(values)[:20]]
    column = report.columns[0]
    assert column.a.extras["top_values"] == column.b.extras["top_values"] == expected
    assert column.delta["top_value_jaccard"] == 1.0
    assert report.divergence_summary() == []
    for data in (frame, other):
        [profile] = profile_columns({"x": "categorical"}, data.to_dicts())
        assert profile.extras["top_values"] == expected


@pytest.mark.parametrize("long_text", [False, True], ids=["short", "vocab-skipped"])
def test_text_top_values_break_ties_by_string_and_keep_frequency_first(long_text):
    prefix = "x" * 601 if long_text else ""
    tied = [prefix + f"{i:02d}" for i in range(30, 0, -1)]
    frequent = prefix + "99"
    frame = pl.DataFrame({"x": tied * 2 + [frequent] * 3})
    schema = {"x": "text"}
    expected = [(frequent, 3), *((value, 2) for value in sorted(tied))]

    for ordered in (frame, frame.reverse(), frame.sample(fraction=1, shuffle=True, seed=42)):
        full = profile_dataframe(ordered, schema)[0]
        sampled = profile_columns(schema, ordered.to_dicts())[0]
        assert full.extras["top_values"] == expected[:20]
        assert sampled.extras["top_values"] == expected[:10]
        if not long_text:
            assert full.extras["top_words"] == sampled.extras["top_words"] == expected[:25]
