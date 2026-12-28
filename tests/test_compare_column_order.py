"""Compare findings list columns in a stable, documented order."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import polars as pl

from saturn.compare import compare_dataframes

_SCRIPT = """
import json
import polars as pl
from saturn.compare import compare_dataframes
a = pl.DataFrame({"id": [1], "city": ["Maple"], "score": [10], "flag": [True]})
b = pl.DataFrame({"note": ["alpha"], "town": ["Oak"], "id": [1], "score": ["ten"]})
report = compare_dataframes(a, b, label_a="A", label_b="B", source_a="a", source_b="b")
print(json.dumps([c.column for c in report.columns]))
"""


def test_columns_follow_side_a_then_side_b_only():
    a = pl.DataFrame({"id": [1], "city": ["Maple"], "score": [10], "flag": [True]})
    b = pl.DataFrame({"note": ["alpha"], "town": ["Oak"], "id": [1], "score": ["ten"]})

    report = compare_dataframes(a, b, label_a="A", label_b="B", source_a="a", source_b="b")

    assert [c.column for c in report.columns] == [
        "id", "city", "score", "flag", "note", "town",
    ]


def test_column_order_does_not_depend_on_the_hash_seed():
    orders = []
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run(
            [sys.executable, "-c", _SCRIPT], capture_output=True, text=True, env=env
        )
        assert proc.returncode == 0, proc.stderr
        orders.append(json.loads(proc.stdout))

    assert orders[0] == orders[1] == orders[2]
