import json
import sqlite3
from contextlib import closing

import pytest
from typer.testing import CliRunner

from saturn.cli import app
from saturn.ingestion import adapter_for
from tests.test_cli_file_formats import _check_profiles_agree, _counts


@pytest.mark.parametrize("format", ["sqlite"])
def test_profiles_agree_across_file_formats(tmp_path, format):
    _check_profiles_agree(tmp_path, format)


def test_analyze_sample_preserves_sqlite_text_nulls(tmp_path, monkeypatch):
    db = tmp_path / "tiny.sqlite"
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("CREATE TABLE records (id INTEGER, label TEXT)")
        connection.executemany("INSERT INTO records VALUES (?, ?)", [(1, "é"), (2, None)])

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["analyze", db.name, "--sample", "2"])

    assert result.exit_code == 0, (result.output, result.exception)
    findings = json.loads((tmp_path / "saturn_findings.json").read_text(encoding="utf-8"))
    assert _counts(findings["columns"])["label"] == (2, 0.5, 1)


def test_sqlite_batches_keep_empty_strings_distinct_from_nulls(tmp_path):
    db = tmp_path / "tiny.db"
    rows = [("", 0, None), (None, None, None)]
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("CREATE TABLE records (label TEXT, value INTEGER, empty TEXT)")
        connection.executemany("INSERT INTO records VALUES (?, ?, ?)", rows)

    adapter = adapter_for(str(db))
    assert adapter.schema().columns == {"label": "categorical", "value": "numeric", "empty": "unknown"}
    records = [row for batch in adapter.iter_batches() for row in batch]
    assert [tuple(row.values()) for row in records] == rows

