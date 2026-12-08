import subprocess
import sys

import pytest

from tests.test_cli_provider_payloads import _invoke, completion


@pytest.mark.parametrize("command", [None, "version", "analyze"], ids=["import", "version", "analyze"])
def test_stats_only_cli_leaves_provider_modules_unloaded(tmp_path, command):
    source = tmp_path / "data.csv"
    source.write_text("tree\nMaple\nCedar\n", encoding="utf-8")
    args = [command] if command else []
    if command == "analyze":
        args += [str(source), "--out", str(tmp_path / "report.html"),
                 "--findings", str(tmp_path / "findings.json")]
    code = f"""
import sys
import saturn.cli
from typer.testing import CliRunner

args = {args!r}
if args:
    result = CliRunner().invoke(saturn.cli.app, args)
    assert result.exit_code == 0, (result.output, result.exception)
loaded = {{'litellm', 'saturn.llm.gateway'}} & sys.modules.keys()
assert not loaded, loaded
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, (result.stdout, result.stderr)


def test_explicit_llm_still_calls_the_provider(tmp_path, completion):
    source = tmp_path / "data.csv"
    source.write_text("tree\nMaple\nCedar\n", encoding="utf-8")

    data, _ = _invoke(tmp_path, ["analyze", str(source), "--llm", "anthropic"])

    assert len(completion) == 2
    assert data["insights"]["errors"] == []
