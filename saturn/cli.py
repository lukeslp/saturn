"""Saturn CLI entry point.

File purpose: Typer command surface for saturn (analyze / huggingface / compare /
serve / version). Owns the profile pipeline orchestration (`_run`), the
insight-pass hooks, and the emit step that writes the JSON findings sidecar and
HTML report.

Primary commands: analyze, huggingface, compare, serve, version.
I/O: reads a dataset source (HF repo id or local file), writes a findings JSON
and an HTML report to disk; the optional LLM insight pass is gated behind --llm.
"""

from __future__ import annotations

import os
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .compare import compare_dataframes, split_dataframe
from .ingestion import adapter_for, refine_unknown_kinds, reservoir_sample
from .insights import InsightBundle
from .profilers import profile_columns, profile_dataframe
from .report import (
    assemble,
    render_compare_html,
    render_html,
    write_compare_findings,
    write_findings,
)

try:
    from .viewer.app import DEFAULT_PORT as VIEWER_DEFAULT_PORT
    from .viewer.app import create_app
except ImportError:  # [web] extra not installed
    create_app = None
    VIEWER_DEFAULT_PORT = 5043


def run_insights(*args, **kwargs):
    from .llm.engine import run_insights

    return run_insights(*args, **kwargs)


def run_compare_insights(*args, **kwargs):
    from .llm.engine import run_compare_insights

    return run_compare_insights(*args, **kwargs)


def load_api_keys(providers):
    from .llm.keys import load_api_keys

    return load_api_keys(providers)


def _resolve_llm(llm_spec: list[str] | None, report):
    """Return (specs, api_keys) or None if the pass should be skipped (with a message)."""
    if not llm_spec:
        return None
    try:
        from .llm.engine import _record_error
        from .llm.gateway import parse_provider_spec
        from .llm.keys import MissingKeyError
    except ImportError:  # [llm] extra not installed
        console.print(
            "[red]--llm requires the llm extra: pip install 'saturn-dissect[llm]'[/]"
        )
        return None
    try:
        specs = [parse_provider_spec(s) for s in llm_spec]
        keys = load_api_keys([s.provider for s in specs])
    except (MissingKeyError, ValueError) as e:
        console.print(f"[yellow]insight pass skipped:[/] {e}")
        if isinstance(e, MissingKeyError):
            bundle = InsightBundle(providers=[s.label() for s in specs])
            _record_error(bundle, "credentials", e)
            report.insight_bundle = bundle
        return None
    return specs, keys


def _redact_values(flag: bool) -> bool:
    """Effective redaction setting: the --no-evidence-values flag OR the env switch.

    When True, literal cell values (`top_values` / `top_words` / categorical
    `top_value`) are withheld from the model-ready evidence; only aggregates are
    forwarded. The env var lets a public deployment force-redact without threading
    a flag through every form.
    """
    if flag:
        return True
    try:
        from .llm.evidence import redact_values_from_env

        return redact_values_from_env()
    except ImportError:  # llm package import path unavailable; fall back to env read
        return os.environ.get("SATURN_REDACT_EVIDENCE_VALUES", "").strip().lower() in {
            "1", "true", "yes", "on",
        }


def _maybe_run_insights(
    data, llm_spec: list[str] | None, *, redact_values: bool = False,
    max_columns: int = 40, skip_null_rate: float = 0.95,
) -> None:
    """Populate `data.insight_bundle` when --llm was passed. Fail-open throughout."""
    resolved = _resolve_llm(llm_spec, data)
    if resolved is None:
        return
    specs, keys = resolved

    label = ", ".join(s.label() for s in specs)
    if redact_values:
        console.print("[dim]evidence redaction:[/] literal cell values withheld from model")
    with console.status(f"insight pass ({label})", spinner="dots"):
        bundle = run_insights(
            data, specs=specs, api_keys=keys, redact_values=redact_values,
            max_columns=max_columns, skip_null_rate=skip_null_rate,
        )
    data.insight_bundle = bundle

    if bundle.errors:
        console.print(
            f"[yellow]insight pass completed with {len(bundle.errors)} error(s)[/]"
        )
    console.print(f"[green]✓[/] insight pass: {len(bundle.insights)} insight(s)")


def _maybe_run_compare_insights(report, llm_spec: list[str] | None) -> None:
    """Populate `report.insight_bundle` when --llm was passed on the compare command."""
    resolved = _resolve_llm(llm_spec, report)
    if resolved is None:
        return
    specs, keys = resolved

    label = ", ".join(s.label() for s in specs)
    with console.status(f"compare insight pass ({label})", spinner="dots"):
        bundle = run_compare_insights(report, specs=specs, api_keys=keys)
    report.insight_bundle = bundle

    if bundle.errors:
        console.print(
            f"[yellow]compare insight pass completed with {len(bundle.errors)} error(s)[/]"
        )
    console.print(
        f"[green]✓[/] compare insight pass: {len(bundle.insights)} insight(s)"
    )

app = typer.Typer(
    name="saturn",
    help="Dataset dissector. Stats pass is free and deterministic; language-model insight is opt-in.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


@app.command("helper")
def helper_command(job: Path = typer.Argument(..., exists=True, dir_okay=False)) -> None:
    """Run one isolated machine-readable profile or compare job."""
    from .helper import HelperError, run_job

    try:
        run_job(job)
    except HelperError:
        raise typer.Exit(code=1)


def _emit_outputs(
    data,
    *,
    out: Path,
    findings: Path,
    open_browser: bool,
    render,
    write,
) -> None:
    """Write findings + render HTML + optionally open browser. Same UX in all commands.

    Findings JSON is written FIRST, before charts render. Chart rendering can
    crash on pathological columns (e.g. all-NaN coordinates), and the
    deterministic stats pass is the product, so it must never be lost to a
    best-effort chart. HTML render failure degrades to a warning, not a lost run.
    """
    findings_path = write(data, findings)
    console.print(f"[green]✓[/] JSON findings: [bold]{findings_path}[/]")
    try:
        out_path = render(data, out)
    except Exception as e:  # charts are best-effort; stats are already safe on disk
        console.print(
            f"[yellow]⚠ HTML render failed ({type(e).__name__}: {e}); "
            f"findings already saved to {findings_path}[/]"
        )
        return
    console.print(f"[green]✓[/] HTML report: [bold]{out_path}[/]")
    if open_browser:
        import webbrowser
        webbrowser.open(out_path.resolve().as_uri())


def _run(
    source: str,
    *,
    split: str,
    config: str | None,
    seed: int,
    out: Path,
    findings: Path,
    open_browser: bool,
    llm_spec: list[str] | None,
    sample_size: int | None,
    sheet: str | int | None = None,
    no_evidence_values: bool = False,
    llm_max_columns: int = 40,
    llm_skip_null_rate: float = 0.95,
) -> None:
    """Common pipeline: adapter -> schema -> profile -> assemble -> insights -> emit.

    `sample_size=None` means full-corpus (vectorised polars path); any int
    switches to reservoir sampling over streamed batches.
    `sheet` only applies to Excel/ODS files.
    """
    mode_label = "full corpus" if sample_size is None else f"sample mode, n={sample_size}"
    console.print(
        Panel(
            f"[bold]saturn[/bold] v{__version__}  —  {source}  [dim]({mode_label})[/]",
            border_style="blue",
        )
    )

    adapter = adapter_for(source, split=split, config=config, sheet=sheet)
    console.print(f"[dim]adapter:[/] {type(adapter).__name__}  [dim]→[/] {adapter.source}")

    if sample_size is None:
        with console.status("loading dataset", spinner="dots"):
            df = adapter.load_dataframe()
        console.print(
            f"[dim]loaded:[/] {df.height:,} rows × {df.width} cols  "
            f"[dim]({df.estimated_size('mb'):.1f} MB in memory)[/]"
        )
        with console.status("inferring schema", spinner="dots"):
            schema = adapter.schema()
        with console.status("profiling columns (vectorised)", spinner="dots"):
            results = profile_dataframe(df, schema.columns, sample_seed=seed)
        row_count = df.height
        sampled_rows = df.height
        effective_count = df.height
        mode = "full"
        correlation_frame = df
    else:
        with console.status("scanning schema", spinner="dots"):
            schema = adapter.schema()
        reported = adapter.row_count()
        if reported is not None:
            console.print(f"[dim]rows (reported):[/] {reported:,}")
        with console.status(
            f"reservoir sampling (n={sample_size}, seed={seed})", spinner="dots"
        ):
            sample, seen = reservoir_sample(
                adapter.iter_batches(batch_size=5_000), n=sample_size, seed=seed
            )
        effective_count = reported if reported is not None else seen
        console.print(f"[dim]sampled:[/] {len(sample):,} rows from {seen:,}")
        refine_unknown_kinds(schema, sample)
        with console.status("profiling columns", spinner="dots"):
            results = profile_columns(schema.columns, sample)
        row_count = effective_count
        sampled_rows = len(sample)
        mode = "sample"
        correlation_frame = sample

    data = assemble(
        source=adapter.source,
        row_count=row_count,
        sampled_rows=sampled_rows,
        seed=seed,
        schema=schema.columns,
        results=results,
        mode=mode,
        correlation_frame=correlation_frame,
    )

    for warning in adapter.warnings:
        console.print(f"⚠ {warning}", markup=False, style="yellow")
        data.notes.append(warning)

    _print_summary(schema.columns, results, effective_count)

    _maybe_run_insights(
        data, llm_spec, redact_values=bool(llm_spec) and _redact_values(no_evidence_values),
        max_columns=llm_max_columns, skip_null_rate=llm_skip_null_rate,
    )

    _emit_outputs(
        data, out=out, findings=findings, open_browser=open_browser,
        render=render_html, write=write_findings,
    )


def _print_summary(schema: dict[str, str], results, row_count: int | None) -> None:
    table = Table(title=f"{row_count:,} rows" if row_count else "dataset", show_lines=False)
    table.add_column("column", style="bold")
    table.add_column("kind", style="cyan")
    table.add_column("null%", justify="right")
    table.add_column("unique", justify="right")
    table.add_column("alerts")
    for r in results:
        alert_strs = []
        for a in r.alerts:
            color = {"info": "white", "warn": "yellow", "error": "red"}.get(a.level, "white")
            alert_strs.append(f"[{color}]{a.code}[/]")
        table.add_row(
            r.column,
            r.kind,
            f"{r.null_rate:.1%}",
            f"{r.n_unique:,}" if r.n_unique is not None else "-",
            " ".join(alert_strs) or "[dim]—[/]",
        )
    console.print(table)


@app.command(name="analyze", help="Analyse a dataset (HuggingFace repo id or local file). Full corpus by default.")
def analyze(
    source: str = typer.Argument(..., help="HF repo id (user/dataset) or local file path"),
    sample_size: int | None = typer.Option(
        None,
        "--sample",
        help="opt into streaming sample mode (quick peek, not exhaustive)",
    ),
    seed: int = typer.Option(42, "--seed", help="random seed for deterministic sub-samples"),
    out: Path = typer.Option(Path("saturn_report.html"), "--out"),
    findings: Path = typer.Option(Path("saturn_findings.json"), "--findings"),
    split: str | None = typer.Option(None, "--split", help="HF dataset split (default: concatenate every split)"),
    config: str | None = typer.Option(None, "--config", help="HF dataset config name"),
    open_browser: bool = typer.Option(False, "--open", help="open report in browser after run"),
    llm_spec: list[str] = typer.Option(
        None,
        "--llm",
        help="provider[:model] to run insight pass. Repeat for primary + critic. "
             "Example: --llm anthropic --llm openai:gpt-4o-mini",
    ),
    sheet: str | None = typer.Option(
        None,
        "--sheet",
        help="for XLSX/ODS files: sheet name or 1-based index (default: first sheet)",
    ),
    no_evidence_values: bool = typer.Option(
        False,
        "--no-evidence-values",
        help="withhold literal cell values (top values/words) from the LLM evidence; "
             "only aggregates are sent. Also via SATURN_REDACT_EVIDENCE_VALUES=1.",
    ),
    llm_max_columns: int = typer.Option(
        40,
        "--llm-max-columns",
        help="cap how many columns get a per-column LLM insight (-1 = no cap, 0 = none). "
             "Deterministic stats still cover every column.",
    ),
    llm_skip_null_rate: float = typer.Option(
        0.95,
        "--llm-skip-null-rate",
        help="skip per-column LLM insight for columns at/above this null rate (0-1).",
    ),
) -> None:
    _run(
        source,
        split=split,
        config=config,
        seed=seed,
        out=out,
        findings=findings,
        open_browser=open_browser,
        llm_spec=llm_spec,
        sample_size=sample_size,
        sheet=sheet,
        no_evidence_values=no_evidence_values,
        llm_max_columns=llm_max_columns,
        llm_skip_null_rate=llm_skip_null_rate,
    )


@app.command(name="huggingface", help="Convenience: analyse a HuggingFace dataset.")
def huggingface(
    repo: str = typer.Argument(..., help="HuggingFace repo id (user/dataset)"),
    sample_size: int | None = typer.Option(None, "--sample"),
    seed: int = typer.Option(42, "--seed"),
    out: Path = typer.Option(Path("saturn_report.html"), "--out"),
    findings: Path = typer.Option(Path("saturn_findings.json"), "--findings"),
    split: str | None = typer.Option(None, "--split", help="HF split (default: concat every split)"),
    config: str | None = typer.Option(None, "--config"),
    open_browser: bool = typer.Option(False, "--open"),
    llm_spec: list[str] = typer.Option(
        None,
        "--llm",
        help="provider[:model] to run insight pass. Repeat for primary + critic.",
    ),
    no_evidence_values: bool = typer.Option(
        False,
        "--no-evidence-values",
        help="withhold literal cell values (top values/words) from the LLM evidence; "
             "only aggregates are sent. Also via SATURN_REDACT_EVIDENCE_VALUES=1.",
    ),
) -> None:
    _run(
        f"hf://{repo}",
        split=split,
        config=config,
        seed=seed,
        out=out,
        findings=findings,
        open_browser=open_browser,
        llm_spec=llm_spec,
        sample_size=sample_size,
        no_evidence_values=no_evidence_values,
    )


@app.command(
    name="compare",
    help="Compare two datasets (or two slices of one) column-by-column.",
)
def compare(
    source_a: str = typer.Argument(..., help="First source (HF repo id or file path)"),
    source_b: str | None = typer.Argument(
        None,
        help="Second source. Omit + pass --by COL to split source_a by column value.",
    ),
    by: str | None = typer.Option(
        None,
        "--by",
        help="When source_b is omitted, split source_a by this column's two most frequent values",
    ),
    values: str | None = typer.Option(
        None,
        "--values",
        help="Comma-separated values for --by (default: top two by frequency)",
    ),
    label_a: str | None = typer.Option(None, "--label-a"),
    label_b: str | None = typer.Option(None, "--label-b"),
    out: Path = typer.Option(Path("saturn_compare.html"), "--out"),
    findings: Path = typer.Option(Path("saturn_compare.json"), "--findings"),
    seed: int = typer.Option(42, "--seed"),
    split_a: str | None = typer.Option(None, "--split-a", help="HF split for source_a"),
    split_b: str | None = typer.Option(None, "--split-b", help="HF split for source_b"),
    open_browser: bool = typer.Option(False, "--open"),
    llm_spec: list[str] = typer.Option(
        None,
        "--llm",
        help="provider[:model] to run compare-mode insight pass. Repeat for primary + critic.",
    ),
) -> None:
    console.print(Panel(f"[bold]saturn compare[/bold] v{__version__}", border_style="magenta"))

    if source_b is None and by is None:
        raise typer.BadParameter("pass either a second source or --by COLUMN")

    adapter_a = adapter_for(source_a, split=split_a)
    console.print(f"[dim]A:[/] {type(adapter_a).__name__}  [dim]→[/] {adapter_a.source}")
    with console.status("loading A", spinner="dots"):
        df_a = adapter_a.load_dataframe()
    console.print(f"[dim]A loaded:[/] {df_a.height:,} rows × {df_a.width} cols")

    if source_b is None:
        # split the single source by --by COL
        wanted = [v.strip() for v in values.split(",")] if values else None
        partitions = split_dataframe(df_a, by, wanted)
        if len(partitions) < 2:
            raise typer.BadParameter(
                f"column {by!r} needs at least two distinct values to compare"
            )
        (la, df_left), (lb, df_right) = partitions[0], partitions[1]
        redact_values = _redact_values(False)
        if label_a is None:
            label_a = "slice A" if redact_values else str(la)
        if label_b is None:
            label_b = "slice B" if redact_values else str(lb)
        df_a, df_b = df_left, df_right
        source_b_resolved = f"{adapter_a.source}[{by}={lb}]"
        source_a_resolved = f"{adapter_a.source}[{by}={la}]"
    else:
        adapter_b = adapter_for(source_b, split=split_b)
        console.print(f"[dim]B:[/] {type(adapter_b).__name__}  [dim]→[/] {adapter_b.source}")
        with console.status("loading B", spinner="dots"):
            df_b = adapter_b.load_dataframe()
        console.print(f"[dim]B loaded:[/] {df_b.height:,} rows × {df_b.width} cols")
        source_a_resolved = adapter_a.source
        source_b_resolved = adapter_b.source
        if label_a is None:
            label_a = "A"
        if label_b is None:
            label_b = "B"

    with console.status("profiling + diffing columns", spinner="dots"):
        report = compare_dataframes(
            df_a,
            df_b,
            label_a=label_a,
            label_b=label_b,
            source_a=source_a_resolved,
            source_b=source_b_resolved,
            seed=seed,
        )

    _print_compare_summary(report)

    _maybe_run_compare_insights(report, llm_spec)

    _emit_outputs(
        report, out=out, findings=findings, open_browser=open_browser,
        render=render_compare_html, write=write_compare_findings,
    )


def _print_compare_summary(report) -> None:
    table = Table(
        title=f"{report.a.label} ({report.a.row_count:,}) vs {report.b.label} ({report.b.row_count:,})",
        show_lines=False,
    )
    table.add_column("column", style="bold")
    table.add_column("kind", style="cyan")
    table.add_column(report.a.label, justify="right", style="blue")
    table.add_column(report.b.label, justify="right", style="magenta")
    table.add_column("notable Δ", justify="left")

    for c in report.columns:
        a_label = f"{c.a.n_unique:,}u" if c.a and c.a.n_unique is not None else "-"
        b_label = f"{c.b.n_unique:,}u" if c.b and c.b.n_unique is not None else "-"
        notable: list[str] = []
        if c.delta.get("null_rate_delta"):
            d = c.delta["null_rate_delta"]
            if abs(d) > 0.05:
                notable.append(f"null {d:+.1%}")
        if c.delta.get("len_mean_delta"):
            d = c.delta["len_mean_delta"]
            if abs(d) > 10:
                notable.append(f"len_mean {d:+.0f}")
        if c.delta.get("mean_delta"):
            d = c.delta["mean_delta"]
            if abs(d) > 0.1 * abs(c.delta.get("mean_a") or 1):
                notable.append(f"mean {d:+.2f}")
        if c.delta.get("language_jaccard") is not None and c.delta["language_jaccard"] < 0.7:
            notable.append(f"lang-jaccard {c.delta['language_jaccard']:.2f}")
        if c.delta.get("top_value_jaccard") is not None and c.delta["top_value_jaccard"] < 0.5:
            notable.append(f"top-val-jaccard {c.delta['top_value_jaccard']:.2f}")
        table.add_row(c.column, c.kind, a_label, b_label, ", ".join(notable) or "[dim]—[/]")
    console.print(table)


@app.command(
    name="serve",
    help="Start the live viewer (requires pip install 'saturn-dissect[web]').",
)
def serve(
    directory: Path = typer.Option(
        Path.cwd(), "--dir", help="directory containing findings JSON files"
    ),
    port: int = typer.Option(VIEWER_DEFAULT_PORT, "--port"),
    host: str = typer.Option("127.0.0.1", "--host"),
    debug: bool = typer.Option(False, "--debug"),
) -> None:
    if create_app is None:
        console.print("[red]viewer not installed. run: pip install 'saturn-dissect[web]'[/]")
        raise typer.Exit(code=1)
    if not directory.is_dir():
        console.print(f"[red]not a directory:[/] {directory}")
        raise typer.Exit(code=2)
    flask_app = create_app(findings_dir=directory)
    console.print(
        f"[green]saturn viewer[/] on [bold]http://{host}:{port}[/] "
        f"serving [dim]{directory}[/]"
    )
    flask_app.run(host=host, port=port, debug=debug)


@app.command(name="version")
def version() -> None:
    console.print(f"saturn {__version__}")


if __name__ == "__main__":
    app()
