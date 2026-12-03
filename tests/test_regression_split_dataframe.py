import polars as pl
import pytest

from saturn.compare import split_dataframe


@pytest.mark.parametrize("values,expected", [
    ([True, True, False], [("True", [True, True]), ("False", [False])]),
    ([1, 1, 2], [("1", [1, 1]), ("2", [2])]),
    ([1.5, 1.5, 2.5], [("1.5", [1.5, 1.5]), ("2.5", [2.5])]),
    ([1e-7, 1e-7, 2.5], [("1e-07", [1e-7, 1e-7]), ("2.5", [2.5])]),
    (["A", None, None, "A", None, "B"], [("A", ["A", "A"]), ("B", ["B"])]),
    (["Maple", "Maple", "Cedar"], [("Maple", ["Maple", "Maple"]), ("Cedar", ["Cedar"])]),
])
def test_automatic_slices_select_populated_non_null_groups(values, expected):
    parts = split_dataframe(pl.DataFrame({"x": values}), "x")

    assert [(label, part["x"].to_list()) for label, part in parts] == expected


@pytest.mark.parametrize("values,distinct", [(["A", None, None], 1), ([None, None], 0)])
def test_automatic_slices_require_two_non_null_values(values, distinct):
    with pytest.raises(ValueError, match=rf"only {distinct} distinct value\(s\)"):
        split_dataframe(pl.DataFrame({"x": values}), "x")


def test_explicit_slices_still_match_string_values():
    parts = split_dataframe(pl.DataFrame({"x": [True, True, False, None]}), "x", ["false", "true", "True"])

    assert [(label, part["x"].to_list()) for label, part in parts] == [
        ("false", [False]), ("true", [True, True]), ("True", []),
    ]
