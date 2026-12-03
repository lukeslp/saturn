"""Exercise CLI routing for Hugging Face sources without HTTP requests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import polars as pl
import pytest
from typer.testing import CliRunner

from saturn.cli import app
from saturn.ingestion import HFAdapter


@pytest.fixture
def hf_loads(monkeypatch):
    calls = []

    def load(adapter):
        calls.append((adapter.repo_id, adapter.split, adapter.config))
        frame = pl.DataFrame({"score": [3, 4, 5] if adapter.repo_id.endswith("/a") else [8, 9]})
        return SimpleNamespace(data=SimpleNamespace(table=frame.to_arrow()))

    def unexpected_stream(adapter):
        pytest.fail(f"Unexpected streaming load for {adapter.repo_id}")

    monkeypatch.setattr(HFAdapter, "_load", load)
    monkeypatch.setattr(HFAdapter, "_load_streaming", unexpected_stream)
    return calls


@pytest.mark.parametrize("command,source", [
    ("huggingface", "owner/a"),
    ("analyze", "owner/a"),
    ("analyze", "hf://owner/a"),
])
def test_huggingface_cli_uses_hf_adapter(tmp_path, hf_loads, command, source):
    findings = tmp_path / "hf.json"
    report = tmp_path / "hf.html"
    result = CliRunner().invoke(app, [
        command, source, "--split", "validation", "--config", "subset",
        "--findings", str(findings), "--out", str(report),
    ])

    assert result.exit_code == 0, (result.output, result.exception)
    assert hf_loads == [("owner/a", "validation", "subset")]
    data = json.loads(findings.read_text(encoding="utf-8"))
    assert data["meta"]["source"] == "hf://owner/a:validation"
    assert data["meta"]["row_count"] == 3
    assert report.is_file()


def _check_compare_two_sources(tmp_path, monkeypatch, hf_loads, open_report):
    monkeypatch.chdir(tmp_path)
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    result = CliRunner().invoke(app, [
        "compare", "hf://owner/a", "hf://owner/b", "--split-a", "train",
        "--split-b", "test", *(["--open"] if open_report else []),
    ])

    assert result.exit_code == 0, (result.output, result.exception)
    assert set(hf_loads) == {("owner/a", "train", None), ("owner/b", "test", None)}
    findings = json.loads((tmp_path / "saturn_compare.json").read_text(encoding="utf-8"))
    assert (findings["a"]["row_count"], findings["b"]["row_count"]) == (3, 2)
    assert (findings["a"]["source"], findings["b"]["source"]) == (
        "hf://owner/a:train", "hf://owner/b:test",
    )
    assert findings["columns"][0]["delta"]["mean_delta"] == 4.5
    report = tmp_path / "saturn_compare.html"
    assert report.is_file()
    assert opened == ([report.as_uri()] if open_report else [])


@pytest.mark.parametrize("open_report", [False], ids=["default"])
def test_compare_two_huggingface_sources(tmp_path, monkeypatch, hf_loads, open_report):
    _check_compare_two_sources(tmp_path, monkeypatch, hf_loads, open_report)


def test_huggingface_profiles_all_splits_and_can_opt_in_to_llm(tmp_path, monkeypatch):
    import datasets

    def load_dataset(repo_id, config, **options):
        assert repo_id == "owner/all"
        assert options.get("split") is None
        assert not options.get("streaming")
        return datasets.DatasetDict({
            "train": datasets.Dataset.from_dict({"score": [2, 4]}),
            "validation": datasets.Dataset.from_dict({"score": [6, 8, 10]}),
        })

    models = []

    def complete(**kwargs):
        models.append(kwargs["model"])
        return SimpleNamespace(content=json.dumps({
            "narrative": "Both fixture splits are represented.",
            "confidence": "high",
            "evidence_keys": [],
        }))

    def unexpected_split_lookup(*args, **kwargs):
        pytest.fail("Bulk profiling should get all splits in one load")

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    monkeypatch.setattr(datasets, "get_dataset_split_names", unexpected_split_lookup)
    monkeypatch.setattr("saturn.llm.gateway._completion", complete)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-huggingface-provider-key")
    monkeypatch.setenv("SATURN_LLM_DISABLE_CONFIG_MANAGER", "1")
    path = tmp_path / "hf.json"
    report = tmp_path / "hf.html"
    result = CliRunner().invoke(app, [
        "huggingface", "owner/all", "--llm", "anthropic:fixture",
        "--findings", str(path), "--out", str(report),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    findings = json.loads(path.read_text(encoding="utf-8"))
    assert findings["meta"]["row_count"] == 5
    assert findings["columns"][0]["stats"]["mean"] == 6
    assert findings["insights"]["errors"] == []
    assert set(models) == {"anthropic/fixture"}
    assert "Both fixture splits are represented." in report.read_text(encoding="utf-8")


def test_compare_huggingface_uses_streaming_when_bulk_load_fails(tmp_path, monkeypatch):
    streamed = []

    def bulk_load(adapter):
        if adapter.repo_id == "owner/b":
            raise RuntimeError("fixture bulk-load failure")
        return SimpleNamespace(data=SimpleNamespace(table=pl.DataFrame({"score": [1, 3]}).to_arrow()))

    def streaming_load(adapter):
        streamed.append(adapter.repo_id)
        return iter([{"score": 5}, {"score": 7}, {"score": 9}])

    monkeypatch.setattr(HFAdapter, "_load", bulk_load)
    monkeypatch.setattr(HFAdapter, "_load_streaming", streaming_load)
    findings = tmp_path / "compare.json"
    result = CliRunner().invoke(app, [
        "compare", "hf://owner/a", "hf://owner/b",
        "--findings", str(findings), "--out", str(tmp_path / "compare.html"),
    ])

    assert result.exit_code == 0, (result.output, result.exception)
    assert streamed == ["owner/b"]
    data = json.loads(findings.read_text(encoding="utf-8"))
    assert (data["a"]["row_count"], data["b"]["row_count"]) == (2, 3)
    assert data["columns"][0]["delta"]["mean_delta"] == 5
