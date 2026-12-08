import json

import polars as pl
import pytest

from saturn.ingestion import _infer_schema_from_sample, _schema_from_dataframe
from saturn.profilers import profile_columns, profile_dataframe
from saturn.report import assemble, render_html, write_findings


@pytest.mark.parametrize("sampled", [False, True], ids=["full", "sampled"])
def test_unknown_all_null_column_renders_with_full_null_rate(tmp_path, sampled):
    frame = pl.DataFrame({"x": [None, None], "tree": ["Maple", "Cedar"]})
    if sampled:
        sample = frame.to_dicts()
        schema = _infer_schema_from_sample(sample).columns
        results = profile_columns(schema, sample)
    else:
        schema = _schema_from_dataframe(frame).columns
        results = profile_dataframe(frame, schema)
    missing, ordinary = results
    assert (ordinary.kind, ordinary.n_null, ordinary.n_unique) == ("categorical", 0, 2)
    assert schema["x"] == missing.kind == "unknown"
    assert (missing.n, missing.n_null, missing.null_rate) == (2, 2, 1.0)
    assert missing.stats == missing.extras == {}
    assert missing.n_unique is None
    assert [alert.code for alert in missing.alerts] == ["skipped"]

    report = assemble("data", 2, 2, 42, schema, results)
    findings = write_findings(report, tmp_path / "findings.json")
    html = render_html(report, tmp_path / "report.html")
    column = json.loads(findings.read_text(encoding="utf-8"))["columns"][0]
    assert (column["kind"], column["n_null"], column["null_rate"]) == ("unknown", 2, 1.0)
    assert '<span class="label">null</span><span class="value">2 (100.0%)</span>' in html.read_text(
        encoding="utf-8"
    )
