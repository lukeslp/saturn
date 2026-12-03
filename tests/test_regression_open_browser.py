import json

import pytest
from typer.testing import CliRunner

from saturn.cli import app
from tests.test_cli_huggingface import _check_compare_two_sources, hf_loads


@pytest.mark.parametrize("open_report", [True], ids=["open"])
def test_compare_two_huggingface_sources(tmp_path, monkeypatch, hf_loads, open_report):
    _check_compare_two_sources(tmp_path, monkeypatch, hf_loads, open_report)


@pytest.mark.parametrize("relative_report", [None, "custom report.html"])
def test_analyze_opens_relative_report_as_file_uri(tmp_path, monkeypatch, relative_report):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "data.csv"
    source.write_text("value\n2\n5\n", encoding="utf-8")
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    args = ["--out", relative_report] if relative_report else []

    result = CliRunner().invoke(app, ["analyze", source.name, "--open", *args])

    assert result.exit_code == 0, (result.output, result.exception)
    report = tmp_path / (relative_report or "saturn_report.html")
    assert report.is_file()
    assert (tmp_path / "saturn_findings.json").is_file()
    assert opened == [report.as_uri()]
