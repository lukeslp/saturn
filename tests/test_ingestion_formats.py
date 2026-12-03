"""Ingestion tests for the expanded file-format surface (XLSX/ODS/TSV/Feather)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from saturn.ingestion import FileAdapter, adapter_for


def _sample_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "label": ["alpha", "beta", "gamma", "delta", "epsilon"],
            "value": [1.1, 2.2, 3.3, 4.4, 5.5],
        }
    )


# ---------- XLSX -----------------------------------------------------------


def test_xlsx_round_trip(tmp_path):
    path = tmp_path / "sheet.xlsx"
    _sample_df().write_excel(path)

    adapter = adapter_for(str(path))
    assert isinstance(adapter, FileAdapter)
    df = adapter.load_dataframe()
    assert df.height == 5
    assert df.columns == ["id", "label", "value"]

    schema = adapter.schema()
    assert schema.columns["id"] in {"numeric", "categorical"}
    assert schema.columns["label"] in {"categorical", "text"}
    assert schema.columns["value"] == "numeric"


def test_xlsx_multi_sheet_takes_first(tmp_path):
    import xlsxwriter

    path = tmp_path / "multi.xlsx"
    with xlsxwriter.Workbook(str(path)) as wb:
        first = wb.add_worksheet("first")
        first.write_row(0, 0, ["x", "y"])
        first.write_row(1, 0, [1, 2])
        second = wb.add_worksheet("second")
        second.write_row(0, 0, ["p", "q"])
        second.write_row(1, 0, [3, 4])

    df = FileAdapter(path).load_dataframe()
    # Took the first sheet — columns should be x,y
    assert list(df.columns) == ["x", "y"]


def test_xlsx_iter_batches(tmp_path):
    path = tmp_path / "sheet.xlsx"
    _sample_df().write_excel(path)

    batches = list(FileAdapter(path).iter_batches(batch_size=2))
    assert sum(len(b) for b in batches) == 5
    assert batches[0][0]["label"] == "alpha"


# ---------- TSV ------------------------------------------------------------


def test_tsv_load(tmp_path):
    path = tmp_path / "demo.tsv"
    path.write_text("id\tlabel\tvalue\n1\talpha\t1.5\n2\tbeta\t2.5\n3\tgamma\t3.5\n")
    df = FileAdapter(path).load_dataframe()
    assert df.height == 3
    assert df.columns == ["id", "label", "value"]


def test_tsv_schema_and_row_count(tmp_path):
    path = tmp_path / "demo.tsv"
    path.write_text("id\tlabel\n1\ta\n2\tb\n3\tc\n")
    adapter = FileAdapter(path)
    schema = adapter.schema()
    assert "id" in schema.columns
    assert "label" in schema.columns
    assert adapter.row_count() == 3


# ---------- Feather / Arrow ------------------------------------------------


def test_feather_round_trip(tmp_path):
    path = tmp_path / "data.feather"
    _sample_df().write_ipc(path)
    df = FileAdapter(path).load_dataframe()
    assert df.height == 5
    assert "value" in df.columns


def test_arrow_round_trip(tmp_path):
    path = tmp_path / "data.arrow"
    _sample_df().write_ipc(path)
    df = FileAdapter(path).load_dataframe()
    assert df.height == 5


# ---------- adapter_for dispatch ------------------------------------------


@pytest.mark.parametrize("ext", ["xlsx", "tsv", "feather", "arrow"])
def test_adapter_for_returns_file_adapter(tmp_path, ext):
    path = tmp_path / f"file.{ext}"
    if ext == "xlsx":
        _sample_df().write_excel(path)
    elif ext == "tsv":
        path.write_text("a\tb\n1\tx\n")
    else:
        _sample_df().write_ipc(path)
    adapter = adapter_for(str(path))
    assert isinstance(adapter, FileAdapter)


# ---------- end-to-end via profile_columns (sanity) ------------------------


def test_xlsx_end_to_end_profile(tmp_path):
    """Profile an XLSX file via the streaming path (iter_batches + profile_columns)."""
    from saturn.ingestion import reservoir_sample
    from saturn.profilers import profile_columns

    path = tmp_path / "sheet.xlsx"
    _sample_df().write_excel(path)
    adapter = FileAdapter(path)
    schema = adapter.schema()
    sample, seen = reservoir_sample(adapter.iter_batches(batch_size=100), n=100, seed=42)
    assert seen == 5
    results = profile_columns(schema.columns, sample)
    assert len(results) == 3
    value_col = next(r for r in results if r.column == "value")
    assert value_col.kind == "numeric"
    assert value_col.stats["mean"] == pytest.approx(3.3, abs=0.01)


# ---------- SQLite handling regressions -------------------------------------


def test_sqlite_scan_sql_is_idempotent(tmp_path):
    """`_scan_sql()` is called by both schema() and load_dataframe();
    re-attaching `s` would crash. Verifying both succeed in sequence."""
    import sqlite3

    db = tmp_path / "demo.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE items (id INTEGER, name TEXT, qty INTEGER)")
    conn.executemany("INSERT INTO items VALUES (?, ?, ?)",
                     [(i, f"thing{i}", i * 3) for i in range(50)])
    conn.commit()
    conn.close()

    adapter = FileAdapter(db)
    schema = adapter.schema()
    assert schema.columns
    df = adapter.load_dataframe()
    assert df.height == 50
    assert "name" in df.columns


def test_sqlite_picks_largest_table_when_multiple(tmp_path):
    """Multi-table SQLite — the empty bookkeeping table mustn't win the picker."""
    import sqlite3

    db = tmp_path / "multi.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE empty_table (id INTEGER)")
    conn.execute("CREATE TABLE big_table (id INTEGER, label TEXT)")
    conn.executemany("INSERT INTO big_table VALUES (?, ?)",
                     [(i, f"l{i}") for i in range(100)])
    conn.commit()
    conn.close()

    df = FileAdapter(db).load_dataframe()
    assert df.height == 100  # picked big_table, not empty_table
    assert "label" in df.columns


def test_file_path_with_apostrophe_is_a_valid_duckdb_literal(tmp_path):
    path = tmp_path / "researcher's data.csv"
    path.write_text("id,label\n1,alpha\n2,beta\n")

    adapter = FileAdapter(path)
    result = adapter._conn().execute(adapter._scan_sql())
    to_arrow_table = getattr(result, "to_arrow_table", None) or result.fetch_arrow_table
    df = to_arrow_table()

    assert df.num_rows == 2
    assert df.column("label").to_pylist() == ["alpha", "beta"]


def test_sqlite_path_and_table_name_are_safely_quoted(tmp_path):
    import sqlite3

    db = tmp_path / "researcher's data.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute('CREATE TABLE "results""2026" (id INTEGER, label TEXT)')
    conn.execute('INSERT INTO "results""2026" VALUES (1, "complete")')
    conn.commit()
    conn.close()

    df = FileAdapter(db, table='results"2026').load_dataframe()

    assert df.height == 1
    assert df["label"].to_list() == ["complete"]


# ---------- multi-sheet XLSX picker -----------------------------------------


def _three_sheet_workbook(path):
    import xlsxwriter

    with xlsxwriter.Workbook(str(path)) as wb:
        first = wb.add_worksheet("summary")
        first.write_row(0, 0, ["a", "b"])
        first.write_row(1, 0, [1, 2])
        first.write_row(2, 0, [3, 4])
        second = wb.add_worksheet("details")
        second.write_row(0, 0, ["x", "y", "z"])
        for i in range(10):
            second.write_row(i + 1, 0, [i, i * 2, i * 3])
        third = wb.add_worksheet("notes")
        third.write_row(0, 0, ["txt"])
        third.write_row(1, 0, ["alpha"])


def test_xlsx_picks_first_sheet_by_default(tmp_path):
    path = tmp_path / "multi.xlsx"
    _three_sheet_workbook(path)
    df = FileAdapter(path).load_dataframe()
    # Default = sheet 0 = "summary"
    assert df.columns == ["a", "b"]
    assert df.height == 2


def test_xlsx_picks_named_sheet(tmp_path):
    path = tmp_path / "multi.xlsx"
    _three_sheet_workbook(path)
    df = FileAdapter(path, sheet="details").load_dataframe()
    assert df.columns == ["x", "y", "z"]
    assert df.height == 10


def test_xlsx_picks_sheet_by_1_based_index(tmp_path):
    path = tmp_path / "multi.xlsx"
    _three_sheet_workbook(path)
    df = FileAdapter(path, sheet=2).load_dataframe()
    assert df.columns == ["x", "y", "z"]


def test_xlsx_unknown_sheet_raises(tmp_path):
    path = tmp_path / "multi.xlsx"
    _three_sheet_workbook(path)
    with pytest.raises(ValueError, match="not found"):
        FileAdapter(path, sheet="phantom").load_dataframe()


def test_xlsx_sheet_index_out_of_range_raises(tmp_path):
    path = tmp_path / "multi.xlsx"
    _three_sheet_workbook(path)
    with pytest.raises(ValueError, match="out of range"):
        FileAdapter(path, sheet=99).load_dataframe()


def test_xlsx_list_sheets_after_load(tmp_path):
    path = tmp_path / "multi.xlsx"
    _three_sheet_workbook(path)
    a = FileAdapter(path)
    assert a.list_sheets() == ["summary", "details", "notes"]


def test_list_sheets_returns_none_for_csv(tmp_path):
    path = tmp_path / "demo.csv"
    path.write_text("a,b\n1,2\n")
    assert FileAdapter(path).list_sheets() is None


def test_xlsx_source_includes_chosen_sheet(tmp_path):
    path = tmp_path / "multi.xlsx"
    _three_sheet_workbook(path)
    a = FileAdapter(path, sheet="details")
    a.load_dataframe()
    assert a.source.endswith("#details")


# ---------- GeoJSON --------------------------------------------------------


def test_geojson_feature_collection_flattens_to_rows(tmp_path):
    import json
    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature",
             "properties": {"name": "A", "pop": 100, "tags": ["x", "y"]},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0]]]}},
            {"type": "Feature",
             "properties": {"name": "B", "pop": 200},
             "geometry": {"type": "Point", "coordinates": [1, 1]}},
        ],
    }
    path = tmp_path / "regions.geojson"
    path.write_text(json.dumps(fc))

    adapter = adapter_for(str(path))
    assert isinstance(adapter, FileAdapter)
    df = adapter.load_dataframe()
    assert df.height == 2
    # properties + synthetic geometry_type; nested list is JSON-stringified
    assert "name" in df.columns and "pop" in df.columns
    assert "geometry_type" in df.columns
    assert set(df["geometry_type"].to_list()) == {"Polygon", "Point"}
    schema = adapter.schema()
    assert "geometry_type" in schema.columns


# ---------- heterogeneous JSON array ---------------------------------------


def test_json_array_with_heterogeneous_keys(tmp_path):
    import json
    # Late record carries an extra key absent from the first records.
    records = [{"a": i, "b": "x"} for i in range(50)]
    records.append({"a": 51, "b": "y", "cargo": "extra"})
    path = tmp_path / "het.json"
    path.write_text(json.dumps(records))

    adapter = adapter_for(str(path))
    df = adapter.load_dataframe()
    assert df.height == 51
    assert "cargo" in df.columns
    schema = adapter.schema()
    assert "a" in schema.columns and "cargo" in schema.columns
