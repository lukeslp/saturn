"""Validate the machine protocol through the helper's console dispatch."""

from __future__ import annotations

import json
import signal

import pytest

from saturn import helper
from saturn.entrypoint import main


ORIGINAL = b'previous complete artifact\n'


@pytest.fixture
def job(tmp_path):
    source = tmp_path / "input.json"
    source.write_text('[{"score": 1}, {"score": 2}]', encoding="utf-8")
    output = tmp_path / "result.json"
    output.write_bytes(ORIGINAL)
    envelope = {
        "jobVersion": 1,
        "operation": "profile",
        "inputs": [{"path": source.name, "format": "json", "descriptor": {"source": "scores"}}],
        "outputPath": output.name,
        "options": {"seed": 42},
    }
    return tmp_path / "job.json", envelope, output


def _run(job_path, envelope, capsys):
    job_path.write_text(json.dumps(envelope), encoding="utf-8")
    status = main(["helper", str(job_path)])
    stdout, stderr = capsys.readouterr()
    assert stderr == ""
    events = [json.loads(line) for line in stdout.splitlines()]
    assert events
    assert all(set(event) == {"event", "phase", "fraction", "message"} for event in events)
    return status, events


def _assert_failed(status, events, output, phase, *, event="error"):
    assert status != 0
    assert (events[-1]["event"], events[-1]["phase"]) == (event, phase)
    assert all(item["event"] == "progress" for item in events[:-1])
    assert output.read_bytes() == ORIGINAL
    assert not list(output.parent.glob(".*.tmp"))


@pytest.mark.parametrize("change,phase", [
    ("unknown-operation", "invalid_operation"),
    ("missing-inputs", "invalid_envelope"),
    ("wrong-input-count", "invalid_envelope"),
    ("missing-input-file", "input_not_found"),
    ("bad-format", "unsupported_format"),
    ("json-object", "input_read_failed"),
    ("json-array-of-scalars", "input_read_failed"),
])
def test_invalid_helper_jobs_emit_terminal_error_event(job, capsys, change, phase):
    job_path, envelope, output = job
    if change == "unknown-operation":
        envelope["operation"] = "summarize"
    elif change == "missing-inputs":
        del envelope["inputs"]
    elif change == "wrong-input-count":
        envelope["operation"] = "compare"
    elif change == "missing-input-file":
        envelope["inputs"][0]["path"] = "missing.json"
    elif change == "bad-format":
        envelope["inputs"][0]["format"] = "csv"
    else:
        source = job_path.parent / envelope["inputs"][0]["path"]
        source.write_text('{"score": 1}' if change == "json-object" else '[1]', encoding="utf-8")

    status, events = _run(job_path, envelope, capsys)
    _assert_failed(status, events, output, phase)


@pytest.mark.parametrize("kind", ["relative", "absolute", "symlink"])
@pytest.mark.parametrize("reference", ["input", "output"])
def test_helper_rejects_references_outside_job_directory(job, capsys, kind, reference):
    job_path, envelope, output = job
    job_dir = job_path.parent / "job"
    job_dir.mkdir()
    job_path = job_dir / job_path.name
    source = output.parent / "input.json"
    source.rename(job_dir / source.name)
    output = output.rename(job_dir / output.name)
    outside = job_dir.parent / "outside.json"
    outside_bytes = b'[{"score": 7}]' if reference == "input" else ORIGINAL
    outside.write_bytes(outside_bytes)
    paths = {"relative": "../outside.json", "absolute": str(outside), "symlink": "link.json"}
    if kind == "symlink":
        (job_dir / paths[kind]).symlink_to(outside)
    if reference == "input":
        envelope["inputs"][0]["path"] = paths[kind]
    else:
        envelope["outputPath"] = paths[kind]

    status, events = _run(job_path, envelope, capsys)
    _assert_failed(status, events, output, "path_outside_job_directory")
    assert outside.read_bytes() == outside_bytes


@pytest.mark.parametrize("outcome", ["commit", "io-error", "cancel"])
def test_helper_publishes_only_a_complete_artifact(job, capsys, monkeypatch, outcome):
    job_path, envelope, output = job
    original_replace = helper.os.replace
    observed = []

    def replace_at_commit(staged, target):
        observed.append((staged, target))
        assert staged.parent == target.parent
        assert target.read_bytes() == ORIGINAL
        artifact = json.loads(staged.read_text(encoding="utf-8"))
        assert artifact["contractVersion"] == 1
        assert artifact["kind"] == "dataset_profile"
        assert artifact["descriptor"]["rowCount"] == 2
        if outcome == "io-error":
            raise OSError("simulated replacement failure")
        if outcome == "cancel":
            signal.raise_signal(signal.SIGTERM)
        original_replace(staged, target)

    monkeypatch.setattr(helper.os, "replace", replace_at_commit)
    status, events = _run(job_path, envelope, capsys)
    assert len(observed) == 1
    assert {p.name for p in output.parent.iterdir()} == {"input.json", "job.json", "result.json"}
    if outcome == "commit":
        assert status == 0
        assert events[-1]["event"] == "complete"
        assert json.loads(output.read_bytes())["contractVersion"] == 1
    elif outcome == "io-error":
        _assert_failed(status, events, output, "analysis_failed")
    else:
        _assert_failed(status, events, output, "cancelled", event="cancelled")
