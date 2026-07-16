import json

import pytest

from assay.analysis.schema import (
    Elicitation,
    LadderRow,
    RowError,
    SchemaError,
    VerifierMismatch,
    assert_same_verifier,
    compute_verifier_digest,
    dump,
    dumps,
    load,
    load_path,
    validate,
)


def make_raw(**overrides):
    raw = {
        "instance_id": "inst-0001",
        "n": 8,
        "model": "gpt-x",
        "elicitation": {"scaffold": "cot", "k": 3, "tools": False},
        "price_tier_usd": 5.0,
        "best_gate_count": 42,
        "bound": 50,
        "verifier_version": "v1",
        "date": "2026-07-16",
        "solved": True,
    }
    raw.update(overrides)
    return raw


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #

def test_valid_row_round_trips():
    raw = make_raw()
    [row] = validate([raw])
    assert isinstance(row, LadderRow)
    assert row.instance_id == "inst-0001"
    assert row.elicitation == Elicitation(scaffold="cot", k=3, tools=False)
    assert row.to_dict()["elicitation"] == {"scaffold": "cot", "k": 3, "tools": False}


def test_unsolved_row_with_none_gate_count_is_valid():
    raw = make_raw(solved=False, best_gate_count=None)
    [row] = validate([raw])
    assert row.solved is False
    assert row.best_gate_count is None


def test_dumps_and_load_round_trip():
    raws = [make_raw(instance_id=f"inst-{i:04d}") for i in range(3)]
    rows = validate(raws)
    text = dumps(rows)
    assert text.count("\n") == 3  # trailing newline
    reloaded = load(text.splitlines())
    assert reloaded == rows


def test_dump_and_load_path_round_trip(tmp_path):
    raws = [make_raw()]
    rows = validate(raws)
    p = tmp_path / "ladder.jsonl"
    dump(rows, str(p))
    reloaded = load_path(str(p))
    assert reloaded == rows


# --------------------------------------------------------------------------- #
# Fail closed: malformed rows
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("overrides", [
    {"instance_id": ""},
    {"instance_id": 123},
    {"n": 0},
    {"n": -1},
    {"n": 3.5},
    {"model": ""},
    {"price_tier_usd": -1},
    {"price_tier_usd": float("nan")},
    {"price_tier_usd": float("inf")},
    {"best_gate_count": -1},
    {"best_gate_count": 3.5},
    {"bound": 0},
    {"bound": -1},
    {"verifier_version": ""},
    {"verifier_version": 123},
    {"date": "07/16/2026"},
    {"date": "2026-13-40"},
    {"date": 20260716},
    {"solved": "yes"},
])
def test_malformed_field_raises(overrides):
    raw = make_raw(**overrides)
    with pytest.raises(SchemaError):
        validate([raw])


def test_unknown_top_level_field_raises():
    raw = make_raw()
    raw["extra_field"] = "sneaky"
    with pytest.raises(SchemaError):
        validate([raw])


def test_missing_top_level_field_raises():
    raw = make_raw()
    del raw["bound"]
    with pytest.raises(SchemaError):
        validate([raw])


def test_unknown_elicitation_field_raises():
    raw = make_raw(elicitation={"scaffold": "cot", "k": 3, "tools": False, "temp": 0.7})
    with pytest.raises(SchemaError):
        validate([raw])


def test_missing_elicitation_field_raises():
    raw = make_raw(elicitation={"scaffold": "cot", "k": 3})
    with pytest.raises(SchemaError):
        validate([raw])


def test_elicitation_not_a_dict_raises():
    raw = make_raw(elicitation="cot/3/notools")
    with pytest.raises(SchemaError):
        validate([raw])


def test_row_not_a_dict_raises():
    with pytest.raises(SchemaError):
        validate(["not a dict"])


def test_solved_true_but_no_gate_count_raises():
    raw = make_raw(solved=True, best_gate_count=None)
    with pytest.raises(SchemaError):
        validate([raw])


def test_solved_false_but_gate_count_present_raises():
    raw = make_raw(solved=False, best_gate_count=10)
    with pytest.raises(SchemaError):
        validate([raw])


def test_strict_mode_stops_at_first_bad_row():
    raws = [make_raw(), make_raw(bound=0), make_raw(instance_id="inst-0003")]
    with pytest.raises(SchemaError):
        validate(raws, strict=True)


def test_non_strict_mode_partitions_valid_and_errors():
    raws = [make_raw(), make_raw(bound=0), make_raw(instance_id="inst-0003")]
    valid, errors = validate(raws, strict=False)
    assert len(valid) == 2
    assert len(errors) == 1
    assert isinstance(errors[0], RowError)
    assert errors[0].index == 1


def test_load_malformed_json_line_fails_closed_by_default():
    lines = ['{"not": "closed brace"', json.dumps(make_raw())]
    with pytest.raises(SchemaError):
        load(lines)


def test_load_non_strict_reports_unparseable_json_as_error():
    lines = ["not json at all", json.dumps(make_raw())]
    valid, errors = load(lines, strict=False)
    assert len(valid) == 1
    assert len(errors) == 1


# --------------------------------------------------------------------------- #
# Verifier identity: optional digest helper + the consistency check
# --------------------------------------------------------------------------- #

def _dummy_verify(a, b):
    return a == b


def test_compute_verifier_digest_is_stable_sha256_hex():
    d = compute_verifier_digest(_dummy_verify, {"tolerance": 0})
    assert len(d) == 64
    assert all(c in "0123456789abcdef" for c in d)
    assert d == compute_verifier_digest(_dummy_verify, {"tolerance": 0})


def test_compute_verifier_digest_changes_with_params():
    d1 = compute_verifier_digest(_dummy_verify, {"tolerance": 0})
    d2 = compute_verifier_digest(_dummy_verify, {"tolerance": 1})
    assert d1 != d2


def test_compute_verifier_digest_changes_with_source():
    d1 = compute_verifier_digest(_dummy_verify, {})

    def verify_v3(a, b):
        return abs(a - b) < 1e-9
    d3 = compute_verifier_digest(verify_v3, {})
    assert d1 != d3


def test_a_verifier_digest_is_a_valid_verifier_version_value():
    # compute_verifier_digest is just a convenience -- its output must also pass
    # the plain non-empty-string requirement validate() enforces on verifier_version.
    d = compute_verifier_digest(_dummy_verify, {})
    raw = make_raw(verifier_version=d)
    [row] = validate([raw])
    assert row.verifier_version == d


def test_assert_same_verifier_passes_when_all_equal():
    rows = validate([make_raw(), make_raw(instance_id="inst-0002")])
    assert assert_same_verifier(rows) == "v1"


def test_assert_same_verifier_raises_on_mismatch():
    rows = validate([make_raw(), make_raw(instance_id="inst-0002", verifier_version="v2")])
    with pytest.raises(VerifierMismatch):
        assert_same_verifier(rows)


def test_assert_same_verifier_raises_on_empty():
    with pytest.raises(VerifierMismatch):
        assert_same_verifier([])
