"""Follow a served viewer upload through profiling, provider selection, and listing."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from flask import Flask
from typer.testing import CliRunner

from saturn.cli import app
from saturn.viewer import runner


@pytest.mark.parametrize("override,stats_only,expected_model", [
    (None, False, "openai/gpt-5.6-luna"),
    ("anthropic:viewer-model", False, "anthropic/viewer-model"),
    ("anthropic:viewer-model", True, None),
    ("", False, None),
])
def test_served_viewer_upload_profiles_even_when_provider_fails(
    tmp_path, monkeypatch, override, stats_only, expected_model,
):
    findings = tmp_path / "findings"
    findings.mkdir()
    uploads = tmp_path / "uploads"
    monkeypatch.setenv("SATURN_UPLOAD_DIR", str(uploads))
    monkeypatch.delenv("SATURN_LEGACY_ARCHIVE_DIR", raising=False)
    monkeypatch.setenv("SATURN_PUBLIC_KEYS", "1")
    monkeypatch.setenv("SATURN_LLM_DISABLE_CONFIG_MANAGER", "1")
    credential = "viewer-test-environment-credential"
    monkeypatch.setenv("OPENAI_API_KEY", credential)
    monkeypatch.setenv("ANTHROPIC_API_KEY", credential)
    if override is None:
        monkeypatch.delenv("SATURN_DEFAULT_LLM", raising=False)
    else:
        monkeypatch.setenv("SATURN_DEFAULT_LLM", override)
    monkeypatch.setattr(runner, "_JOBS", {})
    monkeypatch.setattr(runner, "_EXECUTOR", SimpleNamespace(submit=lambda run: run()))
    launches = []
    calls = []
    applications = []

    def run_cli(cmd, *, env, capture_output, text, timeout):
        assert cmd[:2] == ["saturn", "analyze"]
        launches.append(cmd)
        with monkeypatch.context() as child_env:
            for name, value in env.items():
                child_env.setenv(name, value)
            result = CliRunner().invoke(app, cmd[1:])
        return SimpleNamespace(returncode=result.exit_code, stderr=result.stderr)

    def failing_provider(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("fixture provider unavailable")

    def capture_server(application, **kwargs):
        assert kwargs["host"] == "127.0.0.1"
        assert kwargs["port"] == 5049
        application.testing = True
        applications.append(application)

    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=run_cli))
    monkeypatch.setattr("saturn.llm.gateway._completion", failing_provider)
    monkeypatch.setattr(Flask, "run", capture_server)
    result = CliRunner().invoke(app, ["serve", "--dir", str(findings), "--port", "5049"])
    assert result.exit_code == 0, (result.output, result.exception)
    application, = applications
    client = application.test_client()
    assert client.get("/health").get_json()["default_llm"] == (
        "openai:gpt-5.6-luna" if override is None else override
    )

    form = {"file": (io.BytesIO(b"score,group\n1,east\n2,west\n3,east\n"), "uploaded.csv")}
    if stats_only:
        form["no_llm"] = "1"
    response = client.post("/analyze", data=form)
    assert response.status_code == 302
    status = client.get(response.headers["Location"] + ".json").get_json()
    assert status["status"] == "done", status
    assert not list(uploads.iterdir())

    finding_id = status["finding_id"]
    index = client.get("/").get_data(as_text=True)
    assert f"/view/{finding_id}" in index
    response = client.get(f"/api/findings/{finding_id}")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["meta"]["row_count"] == 3
    assert next(col for col in payload["columns"] if col["column"] == "score")["stats"]["mean"] == 2
    html = client.get(f"/view/{finding_id}.html")
    assert html.status_code == 200
    assert credential not in response.get_data(as_text=True)
    assert credential not in html.get_data(as_text=True)

    command, = launches
    if expected_model:
        assert {call["model"] for call in calls} == {expected_model}
        assert {call["api_key"] for call in calls} == {credential}
        assert "--llm" in command
        assert all(error["message"] == "fixture provider unavailable"
                   for error in payload["insights"]["errors"])
        assert payload["insights"]["errors"]
    else:
        assert not calls
        assert "--llm" not in command
        assert "insights" not in payload
