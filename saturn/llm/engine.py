"""Insight pass orchestration.

Runs the primary provider over each column + the dataset. If a second provider
was requested, it plays critic against the primary's insights (the 'catfish').

Fail-open: a provider error records an entry in `bundle.errors` but does not
abort. Saturn's deterministic output must never be blocked by the optional LLM
pass.
"""

from __future__ import annotations

import os
import re
from typing import Mapping

from ..insights import Critique, Insight, InsightBundle
from ..profilers import ProfileResult
from ..report import ReportData
from .compare_evidence import compare_column_evidence, compare_dataset_evidence
from .evidence import column_evidence, dataset_evidence
from .gateway import ProviderSpec, call_provider
from .keys import _ENV_VAR
from .parsing import (
    extract_json,
    parse_critique_payload,
    parse_insight_payload,
)
from .prompts import (
    build_column_prompt,
    build_compare_column_prompt,
    build_compare_dataset_prompt,
    build_critique_prompt,
    build_dataset_prompt,
)


def _merge_usage(total: dict[str, int], usage: Mapping[str, int]) -> None:
    for k, v in usage.items():
        total[k] = total.get(k, 0) + int(v)


def _redact_credentials(message: str) -> str:
    names = (
        *_ENV_VAR.values(), "GOOGLE_API_KEY", "PALM_API_KEY", "VERTEXAI_CREDENTIALS",
        "GOOGLE_APPLICATION_CREDENTIALS", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_IDENTITY_TOKEN",
        "ANTHROPIC_IDENTITY_TOKEN_FILE", "CO_API_KEY", "HUGGINGFACE_API_KEY",
        "HUGGING_FACE_HUB_TOKEN", "MISTRAL_AZURE_API_KEY", "OLLAMA_API_KEY", "PERPLEXITYAI_API_KEY",
    )
    values = {value for name in names if (value := os.environ.get(name))}
    if not values:
        return message
    pattern = "|".join(re.escape(value) for value in sorted(values, key=len, reverse=True))
    return re.sub(pattern, "[redacted]", message)


def _record_error(bundle: InsightBundle, where: str, exc: Exception) -> None:
    bundle.errors.append(
        {"where": where, "type": type(exc).__name__, "message": _redact_credentials(str(exc))}
    )


def _one_insight(
    bundle: InsightBundle,
    spec: ProviderSpec,
    api_key: str,
    system: str,
    user: str,
    *,
    scope: str,
    target: str,
) -> Insight | None:
    try:
        raw, usage = call_provider(spec, system=system, user=user, api_key=api_key)
        payload = parse_insight_payload(extract_json(raw))
    except Exception as e:
        _record_error(bundle, f"{scope}:{target}:{spec.label()}", e)
        return None
    _merge_usage(bundle.total_usage, usage)
    return Insight(
        scope=scope,
        target=target,
        narrative=payload["narrative"],
        confidence=payload["confidence"],
        evidence_keys=payload["evidence_keys"],
        model=spec.label(),
        role=payload.get("role"),
        treatment=payload.get("treatment"),
        featured_charts=payload.get("featured_charts", []),
    )


def _one_critique(
    bundle: InsightBundle,
    spec: ProviderSpec,
    api_key: str,
    peer: Insight,
    evidence: dict,
) -> Critique | None:
    sys, user = build_critique_prompt(peer.to_dict(), evidence)
    try:
        raw, usage = call_provider(spec, system=sys, user=user, api_key=api_key)
        payload = parse_critique_payload(extract_json(raw))
    except Exception as e:
        _record_error(bundle, f"critique:{peer.scope}:{peer.target}:{spec.label()}", e)
        return None
    _merge_usage(bundle.total_usage, usage)
    return Critique(
        reviewer_model=spec.label(),
        verdict=payload["verdict"],
        reason=payload["reason"],
    )


def _alert_score(r: ProfileResult) -> int:
    weights = {"error": 3, "warn": 2, "info": 1}
    return sum(weights.get(getattr(a, "level", ""), 0) for a in (r.alerts or []))


def _pick_columns_for_insights(
    results: list[ProfileResult],
    *,
    max_columns: int,
    skip_null_rate: float,
) -> list[ProfileResult]:
    """Select which columns get a per-column LLM insight.

    Deterministic profiling already covers every column; this only bounds the
    LLM loop so a pathologically wide / junk table (e.g. 257 columns, most of
    them empty) does not fire one provider call per column. Near-empty columns
    are dropped first, then the rest are capped, prioritising informative ones.
    `max_columns < 0` means no cap (legacy behaviour); `0` means none.
    """
    if max_columns == 0:
        return []
    candidates = [r for r in results if float(r.null_rate or 0.0) < float(skip_null_rate)]

    def _priority(r: ProfileResult):
        kind_weight = {"text": 3, "numeric": 2, "categorical": 1, "boolean": 1}.get(
            getattr(r, "kind", ""), 0
        )
        is_unnamed = str(getattr(r, "column", "")).strip().lower().startswith("unnamed")
        return (
            -_alert_score(r),                 # more alerts first
            -kind_weight,                     # prefer text/numeric
            float(r.null_rate or 0.0),        # prefer lower null rate
            1 if is_unnamed else 0,           # penalise "Unnamed:*"
            str(getattr(r, "column", "")),    # stable tie-break
        )

    picked = sorted(candidates, key=_priority)
    if max_columns < 0:
        return picked
    return picked[:int(max_columns)]


def run_insights(
    report: ReportData,
    *,
    specs: list[ProviderSpec],
    api_keys: Mapping[str, str],
    redact_values: bool = False,
    max_columns: int = 40,
    skip_null_rate: float = 0.95,
) -> InsightBundle:
    if not specs:
        raise ValueError("at least one provider spec required")

    bundle = InsightBundle(providers=[s.label() for s in specs])
    primary = specs[0]
    critic = specs[1] if len(specs) >= 2 else None

    # Dataset-scope insight
    ds_ev = dataset_evidence(report, redact_values=redact_values)
    sys, user = build_dataset_prompt(ds_ev)
    ds_insight = _one_insight(
        bundle,
        primary,
        api_keys[primary.provider],
        sys,
        user,
        scope="dataset",
        target="__global__",
    )
    if ds_insight:
        bundle.insights.append(ds_insight)
        if critic:
            crit = _one_critique(
                bundle, critic, api_keys[critic.provider], ds_insight, ds_ev
            )
            if crit:
                ds_insight.critiques.append(crit)

    # Per-column insights (bounded for wide / junk tables)
    picked = _pick_columns_for_insights(
        report.results, max_columns=max_columns, skip_null_rate=skip_null_rate
    )
    for r in picked:
        col_ev = column_evidence(report, r.column, redact_values=redact_values)
        sys, user = build_column_prompt(col_ev)
        col_insight = _one_insight(
            bundle,
            primary,
            api_keys[primary.provider],
            sys,
            user,
            scope="column",
            target=r.column,
        )
        if col_insight:
            bundle.insights.append(col_insight)
            if critic:
                crit = _one_critique(
                    bundle, critic, api_keys[critic.provider], col_insight, col_ev
                )
                if crit:
                    col_insight.critiques.append(crit)

    return bundle


def run_compare_insights(
    report,  # CompareReport
    *,
    specs: list[ProviderSpec],
    api_keys: Mapping[str, str],
    max_columns: int = 6,
) -> InsightBundle:
    """Insight pass for a pairwise comparison.

    Generates one dataset-scope insight plus one per-column insight for the
    top-K most divergent columns (skipping columns missing on one side and
    pairs with empty delta). Optional critic follows the same pattern as the
    single-dataset path.
    """
    if not specs:
        raise ValueError("at least one provider spec required")

    bundle = InsightBundle(providers=[s.label() for s in specs])
    primary = specs[0]
    critic = specs[1] if len(specs) >= 2 else None

    # Dataset-scope compare insight
    ds_ev = compare_dataset_evidence(report)
    sys, user = build_compare_dataset_prompt(ds_ev)
    ds_insight = _one_insight(
        bundle,
        primary,
        api_keys[primary.provider],
        sys,
        user,
        scope="compare",
        target="__global__",
    )
    if ds_insight:
        bundle.insights.append(ds_insight)
        if critic:
            crit = _one_critique(
                bundle, critic, api_keys[critic.provider], ds_insight, ds_ev
            )
            if crit:
                ds_insight.critiques.append(crit)

    # Per-column compare insights for the top-K divergences
    divergences = report.divergence_summary(k=max_columns)
    wanted = [d["column"] for d in divergences]
    by_name = {c.column: c for c in report.columns}
    for name in wanted:
        cc = by_name.get(name)
        if cc is None or cc.a is None or cc.b is None:
            continue
        col_ev = compare_column_evidence(
            cc, a_label=report.a.label, b_label=report.b.label
        )
        sys, user = build_compare_column_prompt(col_ev)
        col_insight = _one_insight(
            bundle,
            primary,
            api_keys[primary.provider],
            sys,
            user,
            scope="compare",
            target=name,
        )
        if col_insight:
            bundle.insights.append(col_insight)
            if critic:
                crit = _one_critique(
                    bundle, critic, api_keys[critic.provider], col_insight, col_ev
                )
                if crit:
                    col_insight.critiques.append(crit)

    return bundle
