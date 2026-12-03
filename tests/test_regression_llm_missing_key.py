import pytest

from tests.test_cli_provider_payloads import _invoke, completion


def test_missing_provider_key_is_recorded_in_findings(tmp_path, monkeypatch, completion):
    source = tmp_path / "numbers.csv"
    source.write_text("amount\n1\n2\n3\n", encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    data, html = _invoke(tmp_path, ["analyze", str(source), "--llm", "anthropic"])
    assert not completion
    assert data["meta"]["row_count"] == 3
    assert "Plotly.newPlot" in html
    assert data.get("insights", {}).get("errors"), "a missing key must be recorded in insights.errors"


@pytest.mark.parametrize("command,provider,env_var", [
    ("analyze", "mistral", "MISTRAL_API_KEY"),
    ("compare", "openai", "OPENAI_API_KEY"),
])
def test_missing_key_names_provider_and_environment_variable(
    tmp_path, monkeypatch, completion, command, provider, env_var,
):
    source = tmp_path / "numbers.csv"
    source.write_text("slice,amount\na,1\na,2\nb,8\nb,9\n", encoding="utf-8")
    monkeypatch.delenv(env_var, raising=False)
    args = ["--by", "slice", "--values", "a,b", "--llm", "anthropic"] if command == "compare" else []

    data, html = _invoke(tmp_path, [command, str(source), *args, "--llm", provider])

    assert not completion
    error, = data["insights"]["errors"]
    assert error["type"] == "MissingKeyError"
    assert provider in error["message"]
    assert env_var in error["message"]
    assert env_var in html

