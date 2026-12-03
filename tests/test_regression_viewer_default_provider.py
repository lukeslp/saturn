import io
from html.parser import HTMLParser
from types import SimpleNamespace

import pytest

from saturn.viewer.app import DEFAULT_LLM, create_app


class UploadProviders(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.in_select = False
        self.options = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "select":
            self.in_select = attrs.get("id") == "upload-llm"
        elif tag == "option" and self.in_select:
            self.options.append((attrs["value"], "selected" in attrs))

    def handle_endtag(self, tag):
        if tag == "select":
            self.in_select = False


@pytest.mark.parametrize("default,override,stats_only,expected", [
    ("", None, False, None),
    (None, None, False, DEFAULT_LLM),
    (None, "", False, None),
    (None, None, True, None),
    ("", "anthropic", False, "anthropic"),
])
def test_upload_provider_selection(tmp_path, monkeypatch, default, override, stats_only, expected):
    if default is None:
        monkeypatch.delenv("SATURN_DEFAULT_LLM", raising=False)
    else:
        monkeypatch.setenv("SATURN_DEFAULT_LLM", default)
    client = create_app(findings_dir=tmp_path, testing=True).test_client()
    queued = []

    def start_job(kind, target, directory, path, finding_id, provider, api_key):
        queued.append((provider, api_key))
        return SimpleNamespace(id="job")

    monkeypatch.setattr("saturn.viewer.app.start_job", start_job)
    options = UploadProviders(client.get("/").get_data(as_text=True)).options
    selected = [value for value, is_selected in options if is_selected]
    untouched = selected[0] if selected else options[0][0]
    data = {
        "file": (io.BytesIO(b"tree\nMaple\n"), "data.csv"),
        "llm": untouched if override is None else override,
        "api_key": "",
    }
    if stats_only:
        data["no_llm"] = "1"

    response = client.post("/analyze", data=data)

    assert response.status_code == 302
    assert queued == [(expected, None)]
    assert selected == [DEFAULT_LLM if default is None else default]
    assert "" in dict(options)
