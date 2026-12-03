from types import SimpleNamespace

import pytest

from saturn.ingestion import _fetch_arrow_table


@pytest.mark.parametrize("method", ["to_arrow_table", "fetch_arrow_table"])
def test_fetch_arrow_table_uses_the_available_method(method):
    table = object()
    connection = SimpleNamespace(**{method: lambda: table})

    assert _fetch_arrow_table(connection) is table
