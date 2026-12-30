"""Baseline plumbing: resumable writer, summary, guard on our and held-out names."""

import json

from sqlibrarian.baselines.common import PredictionWriter, eval_set, guard_fields
from sqlibrarian.core.enums import Baseline


def test_writer_resumes_and_summarises(tmp_path):
    es = eval_set()
    w = PredictionWriter("baseline-test", tmp_path)
    for i, s in enumerate((0.1, 0.2, 0.3)):
        w.write({"id": f"q{i}", "raw": "x", "sql": "SELECT 1", "seconds": s, "calls": 1})
    w.close()  # the first run has finished
    again = PredictionWriter("baseline-test", tmp_path)
    assert again.done == {"q0", "q1", "q2"}
    meta = again.write_meta(Baseline.B1, "some-model", es, groq_limits={"tpd": 1})
    assert meta["n_questions"] == 3 and meta["calls"] == 3 and meta["p50_seconds"] == 0.2
    row = json.loads((tmp_path / "baseline-test.jsonl").read_text().splitlines()[0])
    assert row["rows_sent_to_model"] == 0 and row["refused"] is False


def test_guard_uses_the_names_of_the_schema_being_answered():
    ours = "SELECT cumulative_gpa FROM students"
    assert guard_fields(ours, eval_set())["guard_ok"]
    held = eval_set(heldout=True)
    assert not guard_fields(ours, held)["guard_ok"]  # our names don't exist there
    from sqlibrarian.training_data.schema_variants import HELDOUT, rename_sql

    assert guard_fields(rename_sql(ours, HELDOUT), held)["guard_ok"]
    assert guard_fields("", held) == {"guard_ok": False, "guard_reason": "no query"}


def test_a_second_run_on_the_same_file_is_refused(tmp_path):
    import pytest

    from sqlibrarian.baselines.common import PredictionWriter
    from sqlibrarian.core.errors import ConflictError

    first = PredictionWriter("trial", out_dir=tmp_path)
    with pytest.raises(ConflictError):
        PredictionWriter("trial", out_dir=tmp_path)
    first.write({"id": "dev-001", "raw": "", "sql": "SELECT 1", "seconds": 1.0})
    first.write({"id": "dev-001", "raw": "", "sql": "SELECT 2", "seconds": 1.0})
    lines = (tmp_path / "trial.jsonl").read_text().splitlines()
    assert len(lines) == 1 and '"SELECT 1"' in lines[0]
