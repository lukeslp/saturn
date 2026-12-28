"""Type guesses and statistics that must not depend on nulls, mode, or script."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from saturn.ingestion import FileAdapter, _schema_from_dataframe, reservoir_sample
from saturn.profilers import profile_columns, profile_dataframe


def test_a_null_does_not_count_toward_the_categorical_cap():
    values = [f"c{i}" for i in range(1000)]

    without_null = _schema_from_dataframe(pl.DataFrame({"city": values}))
    with_null = _schema_from_dataframe(pl.DataFrame({"city": [*values, None]}))
    over_cap = _schema_from_dataframe(pl.DataFrame({"city": [*values, "c1000", None]}))

    assert without_null.columns["city"] == "categorical"
    assert with_null.columns["city"] == "categorical"
    assert over_cap.columns["city"] == "text"
