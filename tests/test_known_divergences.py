import pytest

from tests.test_helper_job_failures import ORIGINAL, _run, job


@pytest.mark.xfail(
    strict=True,
    reason=(
        "README says the helper job and its referenced paths share one directory, "
        "but saturn.helper accepts paths in subdirectories and rejects only paths "
        "that escape the job directory, consistent with the README's next clause."
    ),
)
def test_helper_rejects_input_in_a_nested_directory(job, capsys):
    job_path, envelope, output = job
    nested = job_path.parent / "nested"
    nested.mkdir()
    source = job_path.parent / "input.json"
    source.rename(nested / source.name)
    envelope["inputs"][0]["path"] = "nested/input.json"

    status, events = _run(job_path, envelope, capsys)
    assert status != 0
    assert events[-1]["event"] == "error"
    assert events[-1]["phase"]
    assert output.read_bytes() == ORIGINAL

