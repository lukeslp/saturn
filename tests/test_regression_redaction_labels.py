import json

import pytest

from saturn.viewer.runner import backfill_insights
from tests.test_cli_provider_payloads import _invoke, _user, completion


@pytest.mark.parametrize("redact,labels,expected", [
    (True, [], ("slice A", "slice B")),
    (True, ["--label-a", "Baseline", "--label-b", "Candidate"], ("Baseline", "Candidate")),
    (True, ["--label-b", "Candidate"], ("slice A", "Candidate")),
    (False, [], ("Maple", "Cedar")),
])
def test_compare_slice_labels_respect_redaction(tmp_path, monkeypatch, completion, redact, labels, expected):
    source = tmp_path / "data.csv"
    source.write_text("slice\nMaple\nMaple\nCedar\n", encoding="utf-8")
    if redact:
        monkeypatch.setenv("SATURN_REDACT_EVIDENCE_VALUES", "1")

    _invoke(tmp_path, ["compare", str(source), "--by", "slice", "--llm", "anthropic", *labels])

    assert len(completion) == 2
    dataset, pair = [json.loads(_user(call).split("\n", 1)[1]) for call in completion]
    assert (dataset["a_label"], dataset["b_label"]) == expected
    assert (pair["a"]["label"], pair["b"]["label"]) == expected
    for call in completion:
        for value in ("Maple", "Cedar"):
            assert (value in json.dumps(call["messages"])) == (not redact)


@pytest.mark.parametrize("redact", [True, False])
def test_backfill_prompts_respect_redaction(tmp_path, monkeypatch, completion, redact):
    source = tmp_path / "data.csv"
    source.write_text("tree\nMaple\nMaple\n", encoding="utf-8")
    _invoke(tmp_path, ["analyze", str(source)])
    if redact:
        monkeypatch.setenv("SATURN_REDACT_EVIDENCE_VALUES", "1")

    backfill_insights("job", tmp_path, "findings", "anthropic", api_key="test-key")

    assert len(completion) == 2
    for call in completion:
        assert ("Maple" in json.dumps(call["messages"])) == (not redact)
