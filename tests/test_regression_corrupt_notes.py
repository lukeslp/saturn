import json

import pytest

from saturn.viewer.app import create_app
from saturn.viewer.notes import render_notes
from tests.test_notes import _findings_payload


@pytest.mark.parametrize("contents", [b"\xff", b"Valid prefix\n\xe2\x82"])
def test_render_notes_ignores_invalid_utf8(tmp_path, contents):
    notes = tmp_path / "demo.notes.md"
    notes.write_bytes(contents)

    assert render_notes(notes) is None


@pytest.mark.parametrize("view", ["", "?view=notebook"], ids=["default", "notebook"])
def test_finding_renders_with_corrupt_notes(tmp_path, view):
    (tmp_path / "demo.json").write_text(json.dumps(_findings_payload()), encoding="utf-8")
    notes = tmp_path / "demo.notes.md"
    client = create_app(findings_dir=tmp_path, testing=True).test_client()
    notes.write_bytes(b"\xff")

    response = client.get(f"/view/demo{view}")

    assert response.status_code == 200
    assert "demo.notes.md" not in response.get_data(as_text=True)
    notes.write_text("A **valid note**.", encoding="utf-8")
    response = client.get(f"/view/demo{view}")
    assert response.status_code == 200
    assert "<strong>valid note</strong>" in response.get_data(as_text=True)
