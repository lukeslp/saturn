"""Profile the documented local formats through their public entry points."""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from html import escape
from pathlib import Path
from zipfile import ZipFile

import polars as pl
import pytest
from typer.testing import CliRunner

from saturn.cli import app
from saturn.ingestion import adapter_for, reservoir_sample
from saturn.profilers import profile_columns, profile_dataframe
from saturn.report import ReportData
from saturn.viewer.loader import load_findings
from tests.html_resources import ReportResources


FORMATS = ("csv", "tsv", "jsonl", "json", "parquet", "feather", "arrow", "xlsx", "ods",
           "sqlite", "xls", "xlsb")


def _random_table(rng: random.Random) -> pl.DataFrame:
    choices = ["é", "東京", "a longer label", "mañana", "🌙"]
    # Keep an ID on every row and a typed value in each nullable column, so all
    # formats can represent the same table without a separate schema file.
    size = rng.randint(4, 22)
    return pl.DataFrame({
        "id": range(size),
        "value": [rng.randint(-5, 5)] + [rng.choice([None, -2, 0, 5]) for _ in range(size - 1)],
        "label": [rng.choice(choices)] + [rng.choice([None, *choices]) for _ in range(size - 1)],
    })


def _ods_cell(value):
    if value is None:
        return "<table:table-cell/>"
    if isinstance(value, int):
        return f'<table:table-cell office:value-type="float" office:value="{value}"/>'
    return ('<table:table-cell office:value-type="string">'
            f'<text:p>{escape(value)}</text:p></table:table-cell>')


def _write_ods(path: Path, sheets: dict[str, pl.DataFrame]) -> None:
    # A minimal OpenDocument spreadsheet package made with the standard library.
    content = [
        '<office:document-content office:version="1.2" '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        '<office:body><office:spreadsheet>'
    ]
    for name, frame in sheets.items():
        content.append(f'<table:table table:name="{escape(name)}">')
        for row in [frame.columns, *frame.rows()]:
            cells = "".join(_ods_cell(value) for value in row)
            content.append(f"<table:table-row>{cells}</table:table-row>")
        content.append("</table:table>")
    content.append("</office:spreadsheet></office:body></office:document-content>")
    mime = "application/vnd.oasis.opendocument.spreadsheet"
    with ZipFile(path, "w") as document:
        document.writestr("mimetype", mime)
        document.writestr("content.xml", "".join(content))
        document.writestr(
            "META-INF/manifest.xml",
            '<manifest:manifest manifest:version="1.2" '
            'xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
            f'<manifest:file-entry manifest:full-path="/" manifest:media-type="{mime}"/>'
            '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
            '</manifest:manifest>',
        )


def _write_workbook(path: Path, sheets: dict[str, pl.DataFrame]) -> None:
    if path.suffix == ".ods":
        _write_ods(path, sheets)
    elif path.suffix == ".xls":
        xlwt = pytest.importorskip("xlwt", reason="xlwt is needed to write a BIFF .xls fixture")
        book = xlwt.Workbook()
        for name, frame in sheets.items():
            sheet = book.add_sheet(name)
            for row_number, row in enumerate([frame.columns, *frame.rows()]):
                for column_number, value in enumerate(row):
                    if value is not None:
                        sheet.write(row_number, column_number, value)
        book.save(str(path))
    elif path.suffix == ".xlsb":
        pytest.skip("No XLSB workbook writer is installed")
    else:
        xlsxwriter = pytest.importorskip("xlsxwriter", reason="xlsxwriter is needed to write XLSX")
        with xlsxwriter.Workbook(path, {"in_memory": True}) as book:
            for name, frame in sheets.items():
                sheet = book.add_worksheet(name)
                sheet.write_row(0, 0, frame.columns)
                for row_number, row in enumerate(frame.iter_rows(), 1):
                    sheet.write_row(row_number, 0, row)


def _write_table(path: Path, table: pl.DataFrame) -> list[str]:
    format = path.suffix[1:]
    if format in {"csv", "tsv"}:
        table.write_csv(path, separator="\t" if format == "tsv" else ",")
    elif format == "jsonl":
        table.write_ndjson(path)
    elif format == "json":
        table.write_json(path)
    elif format == "parquet":
        table.write_parquet(path)
    elif format in {"arrow", "feather"}:
        table.write_ipc(path)
    elif format == "sqlite":
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE records (id INTEGER, value INTEGER, label TEXT)")
            db.executemany("INSERT INTO records VALUES (?, ?, ?)", table.iter_rows())
        # This exercises real SQLite ingestion via streaming, independently of
        # the already covered DuckDB full-load Arrow export compatibility issue.
        return ["--sample", str(table.height)]
    else:
        _write_workbook(path, {"Data": table})
    return []


def _counts(columns):
    return {column["column"]: (column["n"], column["null_rate"], column["n_unique"])
            for column in columns}


def _expected_counts(frame: pl.DataFrame):
    return {
        name: (frame.height, values.null_count() / frame.height, len(set(values.drop_nulls())))
        for name, values in zip(frame.columns, frame.get_columns())
    }


@pytest.mark.parametrize("format", FORMATS)
def test_analyze_local_formats(tmp_path, monkeypatch, format):
    seed = 8302
    table = _random_table(random.Random(seed))
    source = tmp_path / f"dataset.{format}"
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["analyze", source.name, *_write_table(source, table)])

    context = f"format={format}, seed={seed}, input={table.to_dicts()!r}"
    assert result.exit_code == 0, f"{context}\n{result.output}\n{result.exception!r}"
    assert f"{table.height} rows" in result.output, context
    assert all(field in result.output for field in ("kind", "null%", "unique", "alerts")), context
    path = tmp_path / "saturn_findings.json"
    findings = json.loads(path.read_text(encoding="utf-8"))
    assert findings["meta"]["row_count"] == table.height, context
    assert list(findings["schema"]) == table.columns, context
    assert _counts(findings["columns"]) == _expected_counts(table), context
    if format == "csv":
        assert load_findings(path).raw == findings
        assert ReportData.from_findings(findings).to_findings() == findings
        html = (tmp_path / "saturn_report.html").read_text(encoding="utf-8")
        resources = ReportResources(html)
        assert not resources.assets
        assert not resources.external_urls
        assert "Plotly.newPlot" in html
        assert all(f'href="#col-{i}"' in html for i in range(1, table.width + 1))
    assert (tmp_path / "saturn_report.html").is_file(), context
    assert {p.name for p in tmp_path.iterdir()} == {
        source.name, "saturn_report.html", "saturn_findings.json",
    }, context


def _check_profiles_agree(tmp_path, format):
    seed = 377612
    rng = random.Random(seed)
    # Each format sees the same 24 inputs. Together the format runs make over
    # 200 independent round-trip checks with the installed writers.
    for case in range(24):
        table = _random_table(rng)
        source = tmp_path / f"case-{case}.{format}"
        sample = _write_table(source, table)
        adapter = adapter_for(str(source))
        if sample:
            records, row_count = reservoir_sample(adapter.iter_batches(), n=table.height, seed=seed)
            schema = adapter.schema()
            profiles = profile_columns(schema.columns, records)
        else:
            loaded = adapter.load_dataframe()
            row_count = loaded.height
            schema = adapter.schema()
            profiles = profile_dataframe(loaded, schema.columns, sample_seed=seed)
        context = f"format={format}, seed={seed}, case={case}, input={table.to_dicts()!r}"
        assert row_count == table.height, context
        assert list(schema.columns) == table.columns, context
        assert _counts([p.to_dict() for p in profiles]) == _expected_counts(table), context


@pytest.mark.parametrize("format", [format for format in FORMATS if format != "sqlite"])
def test_profiles_agree_across_file_formats(tmp_path, format):
    _check_profiles_agree(tmp_path, format)


@pytest.mark.parametrize("format", ["xlsx", "ods", "xls", "xlsb"])
def test_sheet_option_selects_the_named_or_numbered_sheet(tmp_path, format):
    path = tmp_path / f"book.{format}"
    _write_workbook(path, {"First": pl.DataFrame({"first_col": [1]}),
                           "Second": pl.DataFrame({"second_col": [10, 20]})})
    cli = CliRunner()
    for selection in (None, "Second", "2"):
        findings = tmp_path / f"{selection}.json"
        args = ["analyze", str(path), "--findings", str(findings),
                "--out", str(tmp_path / "workbook.html")]
        if selection is not None:
            args += ["--sheet", selection]
        result = cli.invoke(app, args)
        assert result.exit_code == 0, (result.output, result.exception)
        data = json.loads(findings.read_text(encoding="utf-8"))
        if selection is None:
            assert "workbook has 2 sheets" in result.stderr
            assert list(data["schema"]) == ["first_col"]
            assert data["meta"]["row_count"] == 1
        else:
            assert list(data["schema"]) == ["second_col"]
            assert data["meta"]["row_count"] == 2
            assert data["meta"]["source"].endswith("#Second")
