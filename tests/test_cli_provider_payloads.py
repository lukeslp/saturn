"""Inspect the evidence and credentials at the provider boundary."""

from __future__ import annotations

import json
from types import SimpleNamespace

import polars as pl
import pytest
from typer.testing import CliRunner

from saturn.cli import app


ANTHROPIC_KEY = "test-anthropic-credential"
OPENAI_KEY = "test-openai-credential"
NARRATIVE = "The supplied aggregates show variation."
LONG_VALUE = "é" * 101 + " anchor repeated phrase"
PRIVATE_VALUE = "private-category-value"
RARE_VALUE = "rare-row-marker"


@pytest.fixture
def completion(monkeypatch):
    calls = []

    def complete(**kwargs):
        calls.append(kwargs)
        user = kwargs["messages"][1]["content"]
        if "\nPeer insight:\n" in user:
            response = {"verdict": "partial", "reason": "The profile supports part of the claim."}
        else:
            response = {"narrative": NARRATIVE, "confidence": "high", "evidence_keys": []}
        return SimpleNamespace(content=json.dumps(response))

    monkeypatch.setattr("saturn.llm.gateway._completion", complete)
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", OPENAI_KEY)
    monkeypatch.setenv("SATURN_LLM_DISABLE_CONFIG_MANAGER", "1")
    monkeypatch.delenv("SATURN_REDACT_EVIDENCE_VALUES", raising=False)
    return calls


@pytest.fixture
def evidence_csv(tmp_path, monkeypatch):
    common_words = "these tokens appear in most records"
    rows = (
        [LONG_VALUE] * 130
        + [f"{common_words} {i}" for i in range(1000)]
        + [f"{common_words} {RARE_VALUE}"]
        + [f"{common_words} {i}" for i in range(40)]
        + [None] * 9
    )
    amounts = [None if i == 0 else (2, 4, 8)[i % 3] for i in range(len(rows))]
    source = tmp_path / "evidence.csv"
    pl.DataFrame({
        "caption": rows, "amount": amounts, "category": [PRIVATE_VALUE] * len(rows),
    }).write_csv(source)
    monkeypatch.setattr("saturn.profilers._detect_languages", lambda series: {"fr": 130})
    return source


def _invoke(tmp_path, args):
    findings = tmp_path / "findings.json"
    html = tmp_path / "report.html"
    result = CliRunner().invoke(app, [
        *args, "--findings", str(findings), "--out", str(html),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(findings.read_text(encoding="utf-8")), html.read_text(encoding="utf-8")


def _user(call):
    return next(msg["content"] for msg in call["messages"] if msg["role"] == "user")


def _assert_no_credentials(data, html, calls):
    surfaces = {
        "findings JSON": json.dumps(data),
        "HTML report": html,
        "provider prompts": "".join(json.dumps(call["messages"]) for call in calls),
    }
    leaks = [name for name, surface in surfaces.items()
             if any(key in surface for key in (ANTHROPIC_KEY, OPENAI_KEY))]
    assert not leaks, f"environment credential appeared in {', '.join(leaks)}"


@pytest.mark.parametrize("flags,model,redaction", [
    (["--llm", "anthropic"], None, None),
    (["--llm", "anthropic:fixture-primary", "--llm", "openai:fixture-critic"],
     "anthropic/fixture-primary", None),
    (["--llm", "anthropic:fixture-primary", "--no-evidence-values"],
     "anthropic/fixture-primary", "flag"),
    (["--llm", "anthropic:fixture-primary"], "anthropic/fixture-primary", "env"),
], ids=["default-model", "explicit-model-and-critic", "flag-redaction", "env-redaction"])
def test_analyze_llm_sends_only_documented_evidence(
    tmp_path, monkeypatch, completion, evidence_csv, flags, model, redaction,
):
    if redaction == "env":
        monkeypatch.setenv("SATURN_REDACT_EVIDENCE_VALUES", "1")
    data, html = _invoke(tmp_path, ["analyze", str(evidence_csv), *flags])
    _assert_no_credentials(data, html, completion)
    assert NARRATIVE in html
    assert data["insights"]["errors"] == []
    dataset_call = next(call for call in completion if _user(call).startswith("Dataset evidence:"))
    assert dataset_call["api_key"] == ANTHROPIC_KEY
    if model is None:
        provider, name = dataset_call["model"].split("/", 1)
        assert provider == "anthropic" and name
    else:
        assert dataset_call["model"] == model
    evidence = json.loads(_user(dataset_call).split("\n", 1)[1])
    assert evidence["source"] == data["meta"]["source"]
    assert evidence["row_count"] == data["meta"]["row_count"]
    sent_columns = {col["column"]: col for col in evidence["columns"]}
    assert set(sent_columns) == {"amount", "caption", "category"}
    for col in data["columns"]:
        sent = sent_columns[col["column"]]
        assert sent["n"] == col["n"]
        assert sent["n_unique"] == col["n_unique"]
        assert sent["null_rate"] == pytest.approx(col["null_rate"], abs=0.00005)
    assert sent_columns["amount"]["stats"] == next(
        col["stats"] for col in data["columns"] if col["column"] == "amount"
    )
    assert sent_columns["caption"]["language_counts"] == {"fr": 130}
    all_prompts = "\n".join(_user(call) for call in completion)
    assert RARE_VALUE not in all_prompts
    assert '"sample":' not in all_prompts
    assert '"rows":' not in all_prompts

    if redaction:
        assert PRIVATE_VALUE not in all_prompts
        assert '"top_values"' not in all_prompts
        assert '"top_words"' not in all_prompts
        assert '"top_value"' not in all_prompts
        assert PRIVATE_VALUE in json.dumps(data)
    else:
        caption = sent_columns["caption"]
        assert caption["top_values"][0] == ["é" * 100 + "…", 130]
        assert dict(caption["top_words"])["anchor"] == 130
        assert sent_columns["category"]["stats"]["top_value"] == PRIVATE_VALUE

    if "openai:fixture-critic" in flags:
        critic = next(call for call in completion if call["model"] == "openai/fixture-critic")
        assert critic["api_key"] == OPENAI_KEY
        peer, original = _user(critic).split("\n\nOriginal evidence:\n", 1)
        assert NARRATIVE in peer
        assert json.loads(original) == evidence
        assert data["insights"]["insights"][0]["critiques"][0]["verdict"] == "partial"
        assert "partial" in html


def test_analyze_without_llm_keeps_configured_providers_idle(tmp_path, completion):
    source = tmp_path / "numbers.csv"
    source.write_text("amount\n1\n2\n3\n", encoding="utf-8")
    data, html = _invoke(tmp_path, ["analyze", str(source)])

    assert not completion
    assert "insights" not in data
    _assert_no_credentials(data, html, completion)


def test_compare_payload_respects_redaction_and_ranks_same_columns_as_report(
    tmp_path, monkeypatch, completion,
):
    source = tmp_path / "slices.csv"
    pl.DataFrame({
        "slice": ["a"] * 3 + ["b"] * 3,
        "amount": [1, 2, 3, 18, 30, 42],
        "category": [PRIVATE_VALUE] * 3 + ["comparison-category"] * 3,
    }).write_csv(source)
    monkeypatch.setenv("SATURN_REDACT_EVIDENCE_VALUES", "1")
    data, html = _invoke(tmp_path, [
        "compare", str(source), "--by", "slice", "--values", "a,b",
        "--label-a", "Baseline", "--label-b", "Candidate", "--llm", "anthropic:fixture-primary",
    ])
    pairs = [json.loads(_user(call).split("\n", 1)[1]) for call in completion
             if _user(call).startswith("Pair evidence:")]
    assert {pair["column"] for pair in pairs} >= {"amount", "category"}
    assert [pair["column"] for pair in pairs] == [entry["column"] for entry in data["divergences"]]
    for pair in pairs:
        assert pair["a"]["label"] == "Baseline"
        assert pair["b"]["label"] == "Candidate"
    assert PRIVATE_VALUE not in "".join(_user(call) for call in completion)
    assert "comparison-category" not in "".join(_user(call) for call in completion)
    assert "Most divergent columns" in html
    assert NARRATIVE in html
    assert data["insights"]["errors"] == []
    _assert_no_credentials(data, html, completion)
