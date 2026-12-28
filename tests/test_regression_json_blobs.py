import json

import pytest

from saturn import profilers


def test_sampled_json_blobs_skip_vocabulary_and_duplicate_counter(monkeypatch):
    blob = json.dumps({"body": "descriptive text " * 200})
    counter = profilers.Counter
    counted_blobs = 0

    class TrackingCounter(counter):
        def __setitem__(self, key, value):
            nonlocal counted_blobs
            if key == blob:
                counted_blobs += 1
            super().__setitem__(key, value)

    monkeypatch.setattr(profilers, "Counter", TrackingCounter)
    report, = profilers.profile_columns({"payload": "text"}, [{"payload": blob}] * 5)

    assert report.n == 5
    assert (counted_blobs, report.extras.get("top_words") or []) == (0, [])


@pytest.mark.parametrize("length", [1999, 2000])
def test_sampled_json_vocabulary_and_duplicates_are_counted_at_or_below_cutoff(length):
    prefix = "a repeated token "
    body_length = length - len(json.dumps({"body": prefix}))
    blob = json.dumps({"body": prefix + "x" * body_length})
    assert len(blob) == length

    report, = profilers.profile_columns({"payload": "text"}, [{"payload": blob}] * 5)

    assert report.n_unique == 1
    # Surplus copies, the full-corpus definition: five identical rows have four.
    assert report.stats["n_duplicates"] == 4
    assert report.extras["top_values"] == [(blob, 5)]
    assert dict(report.extras["top_words"])["repeated"] == 5


def test_sampled_json_blob_cutoff_uses_mean_length_of_non_null_values():
    long_value = json.dumps({"body": "repeated words " + "x" * 8000})
    values = [long_value, "short", None, ""]

    report, = profilers.profile_columns({"payload": "text"}, [{"payload": v} for v in values])

    # The empty string is a value, as in the full-corpus path; only None is null.
    assert report.n_null == 1
    assert report.n_unique == 3
    assert report.extras["top_words"] == []
    assert report.extras["vocab_skipped"]

