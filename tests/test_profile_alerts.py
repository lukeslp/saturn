"""Positive and negative fixtures for the alerts listed in the README."""

from __future__ import annotations

import polars as pl
import pytest

from saturn import profilers


@pytest.mark.parametrize("code,kind,positive,negative", [
    ("duplicates", "text", ["snow cat"] * 30, [f"snow cat {i}" for i in range(30)]),
    ("high_skew", "numeric", [1] * 99 + [1000], list(range(-50, 50))),
    ("outliers", "numeric", [0, 1, 2, 3] * 22 + [100] * 12, list(range(-50, 50))),
    ("near_unique", "text", [f"record {i}" for i in range(30)], ["same record"] * 30),
    ("boilerplate", "text", ["A photo of a striped cat"] * 12, ["Striped cats watch birds"] * 12),
    ("allcaps", "text", ["CAT WATCHES BIRDS"] * 12, ["Cat watches birds"] * 12),
    ("one_word", "text", ["snowfall"] * 12, ["snow is falling"] * 12),
    ("url_heavy", "text", ["Visit https://example.invalid/details"] * 12,
     ["Visit the exhibition"] * 12),
])
def test_readme_alerts_have_positive_and_negative_examples(code, kind, positive, negative):
    for values, expected in ((positive, True), (negative, False)):
        result, = profilers.profile_dataframe(pl.DataFrame({"signal": values}), {"signal": kind})
        codes = {alert.code for alert in result.alerts}
        assert (code in codes) == expected, (code, values, codes)


def test_multilingual_alert_requires_multiple_languages(monkeypatch):
    # Keep the alert independent of the optional fastText model and detection accuracy.
    monkeypatch.setattr(profilers, "_ensure_fasttext_lid", lambda: None)
    english = "The train arrives at the central station every evening."
    alternatives = [
        "Le train arrive à la gare centrale chaque soir.",
        "Der Zug kommt jeden Abend am Hauptbahnhof an.",
        "El tren llega a la estación central todas las noches.",
        "電車は毎晩中央駅に到着します。 次の電車を待ちます。 旅行は楽しいです。",
    ]
    for values, expected in (([english, *alternatives] * 2, True), ([english] * 10, False)):
        result, = profilers.profile_dataframe(pl.DataFrame({"text": values}), {"text": "text"})
        assert ("multilingual" in {alert.code for alert in result.alerts}) == expected
