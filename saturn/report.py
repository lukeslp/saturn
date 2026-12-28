"""Assemble profile results into an HTML report and a JSON findings sidecar."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from jinja2 import Environment, FileSystemLoader
from plotly.offline import get_plotlyjs

from . import __version__
from .charts import (
    chart_for,
    correlation_heatmap,
    dataset_overview_chart,
    language_chart,
)
from .profilers import ProfileResult

if TYPE_CHECKING:
    from .insights import InsightBundle


@dataclass
class DatasetMeta:
    source: str
    row_count: int | None
    sampled_rows: int
    seed: int
    mode: str = "full"  # 'full' or 'sample'
    generated_at: str = ""

    def __post_init__(self) -> None:
        if not self.generated_at:
            self.generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ReportData:
    meta: DatasetMeta
    schema: dict[str, str]
    results: list[ProfileResult]
    overview_chart_html: str | None = None
    language_chart_html: str | None = None
    correlation_chart_html: str | None = None
    correlation_matrix: list[list[float | None]] | None = None
    correlation_labels: list[str] | None = None
    correlation_pair_counts: list[list[int]] | None = None
    language_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    insight_bundle: "InsightBundle | None" = None

    def used_fasttext(self) -> bool:
        """True when any text column's language counts came from fastText lid.176.

        The per-column `__engine` marker is set by the profiler; the dataset-level
        merge strips `__`-prefixed keys, so detection reads the per-column extras.
        """
        for r in self.results:
            lc = r.extras.get("language_counts")
            if isinstance(lc, dict):
                engine = lc.get("__engine", "")
                if isinstance(engine, str) and engine.startswith("fasttext"):
                    return True
        return False

    def attributions(self) -> list[dict[str, str]]:
        """Third-party attributions required by this specific report's provenance.

        fastText lid.176 is licensed CC-BY-SA-3.0. Preserve its provenance
        without asserting that model output inherits the model license.
        Reports that fell back to langdetect (Apache-2.0) need no entry here.
        """
        items: list[dict[str, str]] = []
        if self.used_fasttext():
            items.append(
                {
                    "component": "fastText lid.176 language identification model",
                    "license": "CC-BY-SA-3.0",
                    "url": "https://fasttext.cc/docs/en/language-identification.html",
                    "note": (
                        "Language counts in this report were produced with the "
                        "fastText lid.176 model, licensed CC-BY-SA-3.0. "
                        "This attribution identifies the model used."
                    ),
                }
            )
        return items

    def to_findings(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "saturn_version": __version__,
            "meta": {
                "source": self.meta.source,
                "row_count": self.meta.row_count,
                "sampled_rows": self.meta.sampled_rows,
                "seed": self.meta.seed,
                "mode": self.meta.mode,
                "generated_at": self.meta.generated_at,
            },
            "schema": self.schema,
            "language_counts": self.language_counts,
            "notes": self.notes,
            "columns": [r.to_dict() for r in self.results],
        }
        attributions = self.attributions()
        if attributions:
            out["attributions"] = attributions
        if self.insight_bundle is not None:
            out["insights"] = self.insight_bundle.to_dict()
        if self.correlation_matrix is not None:
            out["correlations"] = {
                "labels": self.correlation_labels,
                "matrix": self.correlation_matrix,
                "pair_counts": self.correlation_pair_counts,
            }
        return out

    def to_contract_v1(self) -> dict[str, Any]:
        """Return the stable cross-language contract without changing legacy JSON."""
        from .core import migrate_legacy, validate_contract
        from .core.serialization import _json_normalize

        payload = _json_normalize(migrate_legacy(self.to_findings()))
        validate_contract(payload)
        return payload

    @classmethod
    def from_findings(cls, payload: dict[str, Any]) -> "ReportData":
        """Rebuild a ReportData from a findings JSON payload.

        Enables the backfill flow: load findings from disk, run the LLM pass
        against the same aggregates the viewer already has, write insights back.
        Rendered charts are not restored, but correlation values are contract
        data and survive load/write cycles.
        """
        from .profilers import Alert, ProfileResult

        meta_raw = payload.get("meta", {})
        meta = DatasetMeta(
            source=meta_raw.get("source", ""),
            row_count=meta_raw.get("row_count"),
            sampled_rows=meta_raw.get("sampled_rows", 0),
            seed=meta_raw.get("seed", 42),
            mode=meta_raw.get("mode", "full"),
            generated_at=meta_raw.get("generated_at", ""),
        )
        results: list[ProfileResult] = []
        for col in payload.get("columns", []):
            alerts = [
                Alert(level=a["level"], code=a["code"], message=a["message"])
                for a in col.get("alerts", [])
            ]
            results.append(
                ProfileResult(
                    column=col["column"],
                    kind=col["kind"],
                    n=col.get("n", 0),
                    n_null=col.get("n_null", 0),
                    n_unique=col.get("n_unique"),
                    stats=col.get("stats", {}) or {},
                    extras=col.get("extras", {}) or {},
                    alerts=alerts,
                )
            )
        data = cls(
            meta=meta,
            schema=payload.get("schema", {}),
            results=results,
            language_counts=payload.get("language_counts", {}) or {},
            notes=payload.get("notes", []) or [],
        )
        correlations = payload.get("correlations")
        if isinstance(correlations, dict):
            data.correlation_labels = correlations.get("labels")
            data.correlation_matrix = correlations.get("matrix")
            data.correlation_pair_counts = correlations.get("pair_counts")
        if "insights" in payload:
            from .insights import Critique, Insight, InsightBundle

            raw = payload["insights"]
            insights = []
            for ins in raw.get("insights", []):
                critiques = [
                    Critique(
                        reviewer_model=c["reviewer_model"],
                        verdict=c["verdict"],
                        reason=c["reason"],
                    )
                    for c in ins.get("critiques", [])
                ]
                insights.append(
                    Insight(
                        scope=ins["scope"],
                        target=ins["target"],
                        narrative=ins["narrative"],
                        confidence=ins["confidence"],
                        evidence_keys=ins.get("evidence_keys", []),
                        model=ins["model"],
                        critiques=critiques,
                        role=ins.get("role"),
                        treatment=ins.get("treatment"),
                        featured_charts=ins.get("featured_charts", []) or [],
                    )
                )
            data.insight_bundle = InsightBundle(
                providers=raw.get("providers", []),
                insights=insights,
                total_usage=raw.get("total_usage", {}),
                errors=raw.get("errors", []),
            )
        return data


def assemble(
    source: str,
    row_count: int | None,
    sampled_rows: int,
    seed: int,
    schema: dict[str, str],
    results: list[ProfileResult],
    mode: str = "full",
    correlation_frame: Any | None = None,
) -> ReportData:
    meta = DatasetMeta(
        source=source,
        row_count=row_count,
        sampled_rows=sampled_rows,
        seed=seed,
        mode=mode,
    )
    data = ReportData(meta=meta, schema=schema, results=results)

    # dataset-level null rates
    data.overview_chart_html = dataset_overview_chart(
        [(r.column, r.null_rate) for r in results]
    )

    # language counts aggregated across text columns (skip __engine metadata)
    merged: dict[str, int] = {}
    for r in results:
        if r.kind == "text":
            for lang, n in r.extras.get("language_counts", {}).items():
                if lang.startswith("__") or not isinstance(n, int):
                    continue
                merged[lang] = merged.get(lang, 0) + n
    data.language_counts = merged
    data.language_chart_html = language_chart(merged)

    # Correlations must share row alignment. Sample the source frame once, then
    # use pairwise-complete rows for each coefficient instead of independently
    # compacted per-column profiler samples.
    labels = [r.column for r in results if r.kind == "numeric"]
    if correlation_frame is not None and len(labels) >= 2:
        corr, pair_counts = _aligned_correlations(correlation_frame, labels, seed)
        data.correlation_matrix = corr
        data.correlation_labels = labels
        data.correlation_pair_counts = pair_counts
        data.correlation_chart_html = correlation_heatmap(
            corr, labels
        )

    return data


_CORRELATION_SAMPLE_K = 5_000


def _aligned_correlations(
    frame: Any, labels: list[str], seed: int
) -> tuple[list[list[float | None]], list[list[int]]]:
    """Return finite pairwise correlations and observation counts from one sample."""
    import polars as pl

    if not isinstance(frame, pl.DataFrame):
        frame = pl.DataFrame(frame)
    present = [label for label in labels if label in frame.columns]
    sampled = frame.select(present)
    if sampled.height > _CORRELATION_SAMPLE_K:
        sampled = sampled.sample(n=_CORRELATION_SAMPLE_K, seed=seed, shuffle=True)

    arrays: list[np.ndarray] = []
    for label in labels:
        if label not in sampled.columns:
            arrays.append(np.full(sampled.height, np.nan))
            continue
        values = sampled[label].cast(pl.Float64, strict=False).to_numpy()
        arrays.append(np.asarray(values, dtype=float))

    matrix: list[list[float | None]] = []
    counts: list[list[int]] = []
    for left in arrays:
        matrix_row: list[float | None] = []
        count_row: list[int] = []
        for right in arrays:
            valid = np.isfinite(left) & np.isfinite(right)
            count = int(valid.sum())
            count_row.append(count)
            if count < 2 or left[valid].std() == 0 or right[valid].std() == 0:
                matrix_row.append(None)
                continue
            value = float(np.corrcoef(left[valid], right[valid])[0, 1])
            matrix_row.append(value if math.isfinite(value) else None)
        matrix.append(matrix_row)
        counts.append(count_row)
    return matrix, counts


def render_html(data: ReportData, output_path: Path) -> Path:
    env = _jinja()
    tmpl = env.get_template("report.html.j2")
    charts: dict[str, str | None] = {r.column: chart_for(r) for r in data.results}

    # WCAG 2.2 AA: pair every Plotly figure with a screen-reader-friendly data
    # table. Reuses the same builders the live viewer uses (viewer/chart_fallback).
    from .viewer.chart_fallback import (
        column_data_table,
        correlation_data_table,
        language_data_table,
        overview_data_table,
    )

    col_dicts = [r.to_dict() for r in data.results]
    chart_tables: dict[str, dict | None] = {
        r.column: column_data_table(d) for r, d in zip(data.results, col_dicts)
    }
    overview_table = overview_data_table(col_dicts) if data.overview_chart_html else None
    language_table = (
        language_data_table(data.language_counts) if data.language_chart_html else None
    )
    correlation_table = (
        correlation_data_table(data.correlation_matrix, data.correlation_labels)
        if data.correlation_chart_html
        else None
    )

    html = tmpl.render(
        data=data,
        charts=charts,
        chart_tables=chart_tables,
        overview_table=overview_table,
        language_table=language_table,
        correlation_table=correlation_table,
        version=__version__,
        plotly_js=get_plotlyjs(),
    )
    output_path.write_text(html, encoding="utf-8")
    return output_path


def _overlay_data_table(caption: str, sides) -> dict[str, Any]:
    """The overlay chart's numbers: one row per side and bin, with its share.

    The chart is density-normalised, so the share column is what it draws.
    """
    rows: list[list[Any]] = []
    for label, hist in sides:
        counts = hist.get("counts") or []
        edges = hist.get("edges") or []
        total = sum(counts) or 1
        for i, count in enumerate(counts):
            if i + 1 >= len(edges):
                break
            rows.append(
                [label, f"{edges[i]:.4g} – {edges[i + 1]:.4g}", int(count), f"{count / total:.1%}"]
            )
    return {"caption": caption, "headers": ["side", "bin", "count", "share"], "rows": rows}


def render_compare_html(report, output_path: Path) -> Path:
    """Render a compare report (from saturn.compare.CompareReport)."""
    from .charts import overlay_histogram

    env = _jinja()
    tmpl = env.get_template("compare.html.j2")

    # per-column overlay chart where both sides have histograms, each paired
    # with the same numbers as a table for screen readers
    charts: dict[str, str] = {}
    chart_tables: dict[str, dict[str, Any]] = {}
    for c in report.columns:
        if c.a is None or c.b is None:
            continue
        if c.kind == "numeric":
            key, title, what = "histogram", c.column, "Histogram bins"
        elif c.kind == "text":
            key, title, what = "length_histogram", f"{c.column} length", "Character-length bins"
        else:
            continue
        ha = c.a.extras.get(key)
        hb = c.b.extras.get(key)
        if not (ha and hb):
            continue
        fig = overlay_histogram(ha, hb, title, report.a.label, report.b.label)
        if fig:
            charts[c.column] = fig
            chart_tables[c.column] = _overlay_data_table(
                f"{what} for {c.column}, {report.a.label} and {report.b.label}.",
                ((report.a.label, ha), (report.b.label, hb)),
            )

    html = tmpl.render(
        report=report,
        charts=charts,
        chart_tables=chart_tables,
        version=__version__,
        plotly_js=get_plotlyjs(),
    )
    output_path.write_text(html, encoding="utf-8")
    return output_path


def write_findings(data: ReportData, output_path: Path) -> Path:
    _atomic_write_text(
        output_path,
        json.dumps(data.to_findings(), indent=2, default=_json_default, allow_nan=False),
    )
    return output_path


def write_compare_findings(report, output_path: Path) -> Path:
    payload = {"saturn_version": __version__, **report.to_dict()}
    _atomic_write_text(
        output_path,
        json.dumps(payload, indent=2, default=_json_default, allow_nan=False),
    )
    return output_path


def _atomic_write_text(output_path: Path, content: str) -> None:
    """Durably replace a text artifact without exposing a partial file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, output_path)
        dir_fd = os.open(output_path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _jinja() -> Environment:
    template_dir = Path(__file__).parent / "templates"
    env = Environment(
        loader=FileSystemLoader(template_dir),
        # The templates end in .j2, so select_autoescape(["html"]) never
        # matched them. Everything here renders HTML: escape unconditionally.
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = lambda v: f"{(v or 0):.1%}"
    env.filters["num"] = _fmt_num
    env.filters["signed"] = _fmt_signed
    env.filters["delta_rows"] = _delta_rows
    env.filters["anchor"] = _anchor_index
    return env


def _anchor_index(column_name: str, columns) -> int:
    """Given a column name and the full column-comparison list, return the 1-based index."""
    for i, c in enumerate(columns, start=1):
        if c.column == column_name:
            return i
    return 1


def _fmt_signed(v: Any) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(f) >= 1000:
        return f"{f:+,.0f}"
    if abs(f) < 0.001 and f != 0:
        return f"{f:+.2e}"
    return f"{f:+,.3f}"


# order metrics are shown in the compare delta table, per kind
_NUMERIC_DELTA_KEYS = [
    ("n_unique", "distinct"),
    ("mean", "mean"),
    ("median", "median"),
    ("std", "std"),
    ("q1", "q1"),
    ("q3", "q3"),
    ("min", "min"),
    ("max", "max"),
    ("outlier_rate", "outlier rate"),
    ("skew", "skew"),
    ("null_rate", "null rate"),
]
_TEXT_DELTA_KEYS = [
    ("n_unique", "distinct"),
    ("len_mean", "mean length"),
    ("len_median", "median length"),
    ("len_p95", "p95 length"),
    ("word_mean", "mean words"),
    ("duplicate_rate", "duplicate rate"),
    ("vocab_size", "vocab size (top-K)"),
    ("null_rate", "null rate"),
]
_CATEGORICAL_DELTA_KEYS = [
    ("n_unique", "distinct"),
    ("entropy", "entropy"),
    ("null_rate", "null rate"),
]


_DELTA_KEYS_BY_KIND = {
    "numeric": _NUMERIC_DELTA_KEYS,
    "text": _TEXT_DELTA_KEYS,
    "categorical": _CATEGORICAL_DELTA_KEYS,
}


def _delta_rows(delta: dict[str, Any], kind: str = ""):
    """Jinja filter: yield (display_key, a_val, b_val, delta, note) tuples for `kind`."""
    keys = _DELTA_KEYS_BY_KIND.get(kind, [])

    for raw, pretty in keys:
        a_val = delta.get(f"{raw}_a")
        b_val = delta.get(f"{raw}_b")
        d_val = delta.get(f"{raw}_delta")
        if a_val is None and b_val is None:
            continue
        yield pretty, a_val, b_val, d_val, None

    for extra_key, note in (
        ("top_value_jaccard", "top-value overlap"),
        ("top_word_jaccard", "top-word overlap"),
        ("language_jaccard", "language overlap"),
    ):
        if extra_key in delta:
            yield note, None, None, delta[extra_key], "jaccard"
    if delta.get("languages_only_a"):
        yield (
            "languages only in a",
            None,
            None,
            None,
            ", ".join(delta["languages_only_a"]),
        )
    if delta.get("languages_only_b"):
        yield (
            "languages only in b",
            None,
            None,
            None,
            ", ".join(delta["languages_only_b"]),
        )


def _fmt_num(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        if abs(v) < 0.01 and v != 0:
            return f"{v:.2e}"
        return f"{v:,.3f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(f"not serialisable: {type(o).__name__}")
