"""Type guesses and statistics that must not depend on nulls, mode, or script."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from saturn.ingestion import FileAdapter, _schema_from_dataframe, reservoir_sample
from saturn.profilers import profile_columns, profile_dataframe


def test_a_null_does_not_count_toward_the_categorical_cap():
    values = [f"c{i}" for i in range(1000)]

    without_null = _schema_from_dataframe(pl.DataFrame({"city": values}))
    with_null = _schema_from_dataframe(pl.DataFrame({"city": [*values, None]}))
    over_cap = _schema_from_dataframe(pl.DataFrame({"city": [*values, "c1000", None]}))

    assert without_null.columns["city"] == "categorical"
    assert with_null.columns["city"] == "categorical"
    assert over_cap.columns["city"] == "text"


def _both_paths(values: list, kind: str = "numeric"):
    full = profile_dataframe(pl.DataFrame({"n": values}), {"n": kind})[0]
    sampled = profile_columns({"n": kind}, [{"n": v} for v in values])[0]
    return full, sampled


def test_integers_past_2_to_the_53_keep_their_own_min_max_and_count():
    values = [2**53 + 1, 2**53 + 3, 2**60 + 7, None]

    for result in _both_paths(values):
        assert result.n_unique == 3
        assert result.stats["min"] == 2**53 + 1
        assert result.stats["max"] == 2**60 + 7
        assert isinstance(result.stats["min"], int)


def test_integers_past_2_to_the_53_have_an_exact_mean_and_median():
    values = [2**53, 2**53 + 1, 2**53 + 2]

    for result in _both_paths(values):
        assert result.n_unique == 3
        assert result.stats["mean"] == 2**53 + 1
        assert result.stats["median"] == 2**53 + 1
        assert result.stats["q1"] == 2**53 + 0.5
        assert result.stats["iqr"] == 1


def test_negative_and_unsigned_extremes_are_exact():
    negative = [-(2**62) - 1, -(2**53) - 1, 5]
    unsigned = pl.Series("n", [2**64 - 1, 2**64 - 2, 1], dtype=pl.UInt64)

    for result in _both_paths(negative):
        assert result.stats["min"] == -(2**62) - 1
        assert result.n_unique == 3
    result = profile_dataframe(unsigned.to_frame(), {"n": "numeric"})[0]
    assert result.stats["max"] == 2**64 - 1
    assert result.n_unique == 3


def test_ordinary_integers_report_the_same_stats_as_before():
    import numpy as np

    values = [1, 2, 2, 7, 40, 41, 1000, None]
    clean = np.asarray([v for v in values if v is not None], dtype=float)

    for result in _both_paths(values):
        assert result.n_unique == 6
        assert result.stats["min"] == 1.0 and isinstance(result.stats["min"], float)
        assert result.stats["mean"] == pytest.approx(clean.mean())
        assert result.stats["median"] == pytest.approx(np.median(clean))
        assert result.stats["q1"] == pytest.approx(np.quantile(clean, 0.25))
        assert result.stats["q3"] == pytest.approx(np.quantile(clean, 0.75))


def test_exact_integer_quartiles_match_numpy_on_small_values():
    import numpy as np

    from saturn.profilers import _exact_integer_stats

    rng = np.random.default_rng(7)
    for size in (1, 2, 3, 4, 5, 10, 101):
        values = [int(v) for v in rng.integers(-1000, 1000, size=size)]
        exact = _exact_integer_stats(values)
        arr = np.asarray(values, dtype=float)
        q1, q3 = np.quantile(arr, [0.25, 0.75])
        assert exact["q1"] == pytest.approx(q1)
        assert exact["q3"] == pytest.approx(q3)
        assert exact["median"] == pytest.approx(np.median(arr))
        assert exact["mean"] == pytest.approx(arr.mean())
        assert exact["iqr"] == pytest.approx(q3 - q1)


@pytest.mark.parametrize("kind", ["text", "categorical"])
def test_empty_and_blank_strings_are_values_in_both_paths(kind: str):
    values = ["Maple", None, " ", "", "Cedar"]

    full, sampled = _both_paths(values, kind)

    for result in (full, sampled):
        assert result.n_null == 1
        assert result.n_unique == 4
    if kind == "text":
        assert full.stats["n_empty"] == sampled.stats["n_empty"] == 1
        assert full.stats["len_min"] == sampled.stats["len_min"] == 0
        assert full.stats["len_mean"] == sampled.stats["len_mean"]


def test_quoted_empty_string_in_a_csv_is_not_missing_in_either_mode(tmp_path: Path):
    path = tmp_path / "empties.csv"
    path.write_text('name\nMaple\n\n" "\n""\nCedar\n', encoding="utf-8")

    full = FileAdapter(path)
    full_result = profile_dataframe(full.load_dataframe(), full.schema().columns)[0]
    sampled = FileAdapter(path)
    records, seen = reservoir_sample(sampled.iter_batches(), n=10)
    sampled_result = profile_columns(sampled.schema().columns, records)[0]

    assert seen == 5
    assert (full_result.n_null, full_result.n_unique) == (1, 4)
    assert (sampled_result.n_null, sampled_result.n_unique) == (1, 4)


def test_duplicate_rate_counts_surplus_copies_in_both_paths():
    full, sampled = _both_paths(["a", "a", "a", "b", None], "text")

    for result in (full, sampled):
        assert result.stats["n_duplicates"] == 2
        assert result.stats["duplicate_rate"] == 0.5


@pytest.mark.parametrize(
    "rows",
    [
        ["alpha  beta", "alpha  beta"],
        ["alpha\tbeta gamma", "alpha\tbeta gamma"],
        ["line one\nline two", "  padded  both  ends  "],
        ["one", "two words", "three little words"],
    ],
)
def test_word_counts_split_on_any_whitespace_in_both_paths(rows: list[str]):
    expected = sum(len(row.split()) for row in rows) / len(rows)

    full, sampled = _both_paths(rows, "text")

    assert full.stats["word_mean"] == expected
    assert sampled.stats["word_mean"] == expected
    assert full.extras["word_histogram"]["counts"] == sampled.extras["word_histogram"]["counts"]


def _allcaps(rows: list[str]):
    result = profile_dataframe(pl.DataFrame({"t": rows}), {"t": "text"})[0]
    return result.stats["allcaps_rate"], {alert.code for alert in result.alerts}


@pytest.mark.parametrize(
    "rows",
    [
        ["日本語です", "你好世界", "カタカナ"],
        ["مرحبا بالعالم", "שלום עולם", "नमस्ते दुनिया"],
        ["12345", "2026-12-27", "+1 (555) 010-0000"],
    ],
)
def test_text_without_case_is_not_all_caps(rows: list[str]):
    rate, codes = _allcaps(rows)

    assert rate == 0.0
    assert "allcaps" not in codes


@pytest.mark.parametrize("row", ["LOUD NOISES", "МОСКВА", "ΑΘΗΝΑ", "東京 TOKYO", "ROOM 101"])
def test_uppercase_text_in_cased_scripts_is_still_all_caps(row: str):
    rate, _ = _allcaps([row] * 4)

    assert rate == 1.0


def test_mixed_column_counts_only_the_shouted_rows():
    rate, _ = _allcaps(["HELLO THERE", "hello there", "日本語です", "Hello"])

    assert rate == 0.25


def test_sample_schema_keeps_free_text_as_text(tmp_path: Path):
    """The head-of-file schema must not adopt the full-corpus cardinality rule.

    With only 200 rows in view every string column has at most 200 distinct
    values, so "at most 1,000 distinct" would type all free text categorical.
    """
    path = tmp_path / "captions.csv"
    lines = [f"A photograph of scene number {i} with a long descriptive caption" for i in range(5_000)]
    path.write_text("caption\n" + "\n".join(lines) + "\n", encoding="utf-8")

    assert FileAdapter(path).schema().columns["caption"] == "text"


def test_sample_schema_types_short_repeated_strings_as_categorical(tmp_path: Path):
    path = tmp_path / "cities.csv"
    path.write_text(
        "city\n" + "\n".join(f"city{i % 40}" for i in range(5_000)) + "\n", encoding="utf-8"
    )

    assert FileAdapter(path).schema().columns["city"] == "categorical"
