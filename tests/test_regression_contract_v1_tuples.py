import polars as pl
import pytest

from saturn.compare import compare_dataframes
from saturn.core import validate_contract
from saturn.profilers import profile_dataframe
from saturn.report import DatasetMeta, ReportData


@pytest.mark.parametrize("kind,values,expected", [
    ("categorical", ["A", "B"], [["A", 1], ["B", 1]]),
    ("text", ["red maple", "red maple", "cedar"], [["red maple", 2], ["cedar", 1]]),
])
def test_profile_contract_normalizes_top_value_tuples(kind, values, expected):
    frame = pl.DataFrame({"x": values, "amount": list(range(len(values)))})
    schema = {"x": kind, "amount": "numeric"}
    report = ReportData(
        meta=DatasetMeta("data", frame.height, frame.height, 42),
        schema=schema,
        results=profile_dataframe(frame, schema),
    )

    contract = report.to_contract_v1()

    validate_contract(contract)
    columns = {column["name"]: column for column in contract["columns"]}
    assert sorted(columns["x"]["details"]["top_values"]) == sorted(expected)
    assert columns["amount"]["stats"]["max"] == len(values) - 1
    assert isinstance(report.to_findings()["columns"][0]["extras"]["top_values"][0], tuple)


@pytest.mark.parametrize("kind,values,expected", [
    ("categorical", ["A", "B"], [["A", 1], ["B", 1]]),
    ("text", ["red maple", "red maple", "cedar"], [["red maple", 2], ["cedar", 1]]),
])
def test_comparison_contract_normalizes_both_sides(kind, values, expected):
    frame = pl.DataFrame({"x": values, "amount": list(range(len(values)))})
    schema = {"x": kind, "amount": "numeric"}
    report = compare_dataframes(
        frame, frame, label_a="A", label_b="B", source_a="data", source_b="data",
        schema_a=schema, schema_b=schema,
    )

    contract = report.to_contract_v1()

    validate_contract(contract)
    columns = {column["name"]: column for column in contract["columns"]}
    for side in ("a", "b"):
        assert sorted(columns["x"]["profiles"][side]["details"]["top_values"]) == sorted(expected)
        assert columns["amount"]["profiles"][side]["stats"]["max"] == len(values) - 1
