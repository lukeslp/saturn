"""Files that are slightly wrong: ragged rows, late keys, other encodings, no bytes."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from saturn.ingestion import FileAdapter, refine_unknown_kinds, reservoir_sample


def _sampled(path: Path, n: int = 100_000) -> tuple[FileAdapter, list[dict]]:
    adapter = FileAdapter(path)
    records, _ = reservoir_sample(adapter.iter_batches(batch_size=1_000), n=n)
    return adapter, records


def test_ragged_csv_keeps_header_columns(tmp_path: Path):
    path = tmp_path / "ragged.csv"
    path.write_text("a,b\n1,2\n3,4,5\n6\n", encoding="utf-8")

    adapter = FileAdapter(path)
    frame = adapter.load_dataframe()

    assert frame.columns == ["a", "b"]
    assert frame["a"].to_list() == [1, 3, 6]
    assert frame["b"].to_list() == [2, 4, None]
    assert len(adapter.warnings) == 1
    assert "extra fields were dropped" in adapter.warnings[0]


def test_ragged_csv_reads_the_same_table_in_sample_mode(tmp_path: Path):
    path = tmp_path / "ragged.csv"
    path.write_text("a,b\n1,2\n3,4,5\n6\n", encoding="utf-8")

    adapter, records = _sampled(path)

    assert list(adapter.schema().columns) == ["a", "b"]
    assert records == [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 6, "b": None}]
    assert adapter.row_count() == 3
    assert adapter.warnings


def test_ragged_line_deep_in_a_csv_does_not_lose_rows_in_sample_mode(tmp_path: Path):
    lines = ["a,b"] + [f"{i},{i * 2}" for i in range(6_000)]
    lines.insert(3_500, "7,8,9")
    path = tmp_path / "deep.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    frame = FileAdapter(path).load_dataframe()
    adapter, records = _sampled(path)

    assert frame.height == 6_001
    assert len(records) == 6_001
    assert [r["a"] for r in records] == frame["a"].to_list()
    assert set(adapter.schema().columns) == {"a", "b"}


def test_well_formed_csv_reports_no_warnings(tmp_path: Path):
    path = tmp_path / "fine.csv"
    path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    adapter = FileAdapter(path)
    adapter.load_dataframe()
    sampled, records = _sampled(path)

    assert adapter.warnings == []
    assert sampled.warnings == []
    assert len(records) == 2


def test_single_column_csv_with_a_comma_in_its_quoted_header(tmp_path: Path):
    path = tmp_path / "one.csv"
    path.write_text('"last, first"\n"Maple, A"\n"Cedar, B"\n', encoding="utf-8")

    adapter, records = _sampled(path)

    assert list(adapter.schema().columns) == ["last, first"]
    assert [r["last, first"] for r in records] == ["Maple, A", "Cedar, B"]
    assert adapter.warnings == []


def test_cli_says_when_a_csv_was_repaired(tmp_path: Path):
    from typer.testing import CliRunner

    from saturn.cli import app

    path = tmp_path / "ragged.csv"
    path.write_text("a,b\n1,2\n3,4,5\n6\n", encoding="utf-8")
    findings = tmp_path / "f.json"
    result = CliRunner().invoke(
        app,
        ["analyze", str(path), "--out", str(tmp_path / "r.html"), "--findings", str(findings)],
    )

    assert result.exit_code == 0, result.output
    assert "extra fields were dropped" in " ".join(result.output.split())
    payload = json.loads(findings.read_text(encoding="utf-8"))
    assert "extra fields were dropped" in json.dumps(payload)
    assert "extra fields were dropped" in (tmp_path / "r.html").read_text(encoding="utf-8")


def test_latin1_and_windows_1252_csv_are_decoded(tmp_path: Path):
    latin = tmp_path / "latin1.csv"
    latin.write_bytes("name\nCafé\n".encode("latin-1"))
    windows = tmp_path / "windows.csv"
    windows.write_bytes(b"note\nit\x92s fine\n")

    latin_adapter = FileAdapter(latin)
    windows_adapter = FileAdapter(windows)

    assert latin_adapter.load_dataframe()["name"].to_list() == ["Café"]
    assert windows_adapter.load_dataframe()["note"].to_list() == ["it\u2019s fine"]
    assert "Windows-1252" in latin_adapter.warnings[0]


def test_bytes_outside_windows_1252_fall_back_to_latin1(tmp_path: Path):
    path = tmp_path / "odd.csv"
    path.write_bytes(b"name\nA\x81B\n")

    adapter = FileAdapter(path)

    assert adapter.load_dataframe()["name"].to_list() == ["A\x81B"]
    assert "Latin-1" in adapter.warnings[0]


def test_utf8_csv_is_never_reinterpreted(tmp_path: Path):
    path = tmp_path / "utf8.csv"
    path.write_text("name\nCafé\n日本語\n", encoding="utf-8")

    adapter = FileAdapter(path)

    assert adapter.load_dataframe()["name"].to_list() == ["Café", "日本語"]
    assert adapter.warnings == []


def test_non_utf8_csv_reads_the_same_in_sample_mode(tmp_path: Path):
    path = tmp_path / "deep.csv"
    rows = [f"row{i}" for i in range(6_000)]
    rows[4_200] = "Café"
    path.write_bytes(("name\n" + "\n".join(rows) + "\n").encode("latin-1"))

    frame = FileAdapter(path).load_dataframe()
    adapter, records = _sampled(path)

    assert frame.height == 6_000
    assert [r["name"] for r in records] == frame["name"].to_list()
    assert records[4_200]["name"] == "Café"
    assert adapter.warnings


@pytest.mark.parametrize("first_row", [99, 100, 150, 30_000])
def test_jsonl_keeps_a_column_that_first_appears_late(tmp_path: Path, first_row: int):
    total = first_row + 80
    path = tmp_path / "late.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for i in range(total):
            row = {"id": i}
            if i >= first_row:
                row["late"] = "x"
            handle.write(json.dumps(row) + "\n")

    frame = FileAdapter(path).load_dataframe()
    adapter, records = _sampled(path)

    assert frame.height == total
    assert frame.filter(pl.col("late").is_not_null()).height == 80
    assert sum(1 for r in records if r.get("late") == "x") == 80
    schema = adapter.schema()
    refine_unknown_kinds(schema, records)
    assert schema.columns["late"] == "categorical"


@pytest.mark.parametrize("name", ["empty.csv", "empty.jsonl", "empty.json", "empty.tsv"])
def test_zero_byte_file_is_rejected(tmp_path: Path, name: str):
    path = tmp_path / name
    path.write_bytes(b"")

    with pytest.raises(ValueError, match="empty"):
        FileAdapter(path).load_dataframe()
    with pytest.raises(ValueError, match="empty"):
        FileAdapter(path).schema()
    with pytest.raises(ValueError, match="empty"):
        list(FileAdapter(path).iter_batches())


def test_header_only_csv_is_still_a_dataset(tmp_path: Path):
    path = tmp_path / "header.csv"
    path.write_text("a,b\n", encoding="utf-8")

    frame = FileAdapter(path).load_dataframe()

    assert frame.columns == ["a", "b"]
    assert frame.height == 0


def test_cli_exits_nonzero_on_an_empty_file(tmp_path: Path):
    from typer.testing import CliRunner

    from saturn.cli import app

    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    findings = tmp_path / "f.json"
    result = CliRunner().invoke(
        app,
        ["analyze", str(path), "--out", str(tmp_path / "r.html"), "--findings", str(findings)],
    )

    assert result.exit_code != 0
    assert not findings.exists()
