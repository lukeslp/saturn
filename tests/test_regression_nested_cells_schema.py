import pytest

from saturn.ingestion import HFAdapter


@pytest.mark.parametrize("nested", [[1, 2], {"a": 1}, []], ids=["list", "dict", "empty-list"])
def test_streaming_schema_marks_nested_cell_unknown(monkeypatch, nested):
    adapter = HFAdapter("demo/nested", split="train")
    rows = [{"x": nested}]
    monkeypatch.setattr(adapter, "_load_streaming", lambda: iter(rows))

    assert adapter.schema().columns == {"x": "unknown"}


def test_streaming_schema_continues_past_nested_cells(monkeypatch):
    adapter = HFAdapter("demo/nested", split="train")
    rows = [
        {"mixed": "text first", "number": 1, "name": "Maple"},
        {"mixed": {"list": [1, 2]}, "number": 2, "name": "Cedar"},
        {"mixed": None, "number": 3, "name": "Maple"},
    ]
    monkeypatch.setattr(adapter, "_load_streaming", lambda: iter(rows))

    assert adapter.schema().columns == {"mixed": "unknown", "number": "numeric", "name": "categorical"}
