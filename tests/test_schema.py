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


def _dummy_verify(a, b):
    return a == b


DIGEST = compute_verifier_digest(_dummy_verify, {"tolerance": 0})


def make_raw(**overrides):
    raw = {
        "instance_id": "inst-0001",
        "n": 8,
        "model": "gpt-x",
        "elicitation": {"scaffold": "cot", "k": 3, "tools": False},
        "price_tier_usd": 5.0,
        "compute_core_seconds": 120.0,
        "best_gate_count": 42,
        "bound": 50,
        "verifier_digest": DIGEST,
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
    {"compute_core_seconds": 0},
    {"compute_core_seconds": -5.0},
    {"compute_core_seconds": float("nan")},
    {"best_gate_count": -1},
    {"best_gate_count": 3.5},
    {"bound": 0},
    {"bound": -1},
    {"verifier_digest": ""},
    {"verifier_digest": "not-a-hex-digest"},
    {"verifier_digest": "a" * 63},          # too short
    {"verifier_digest": "a" * 65},          # too long
    {"verifier_digest": "A" * 64},          # must be lowercase
    {"verifier_digest": "g" * 64},          # not a hex char
    {"verifier_digest": 123},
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


def test_missing_compute_core_seconds_raises():
    raw = make_raw()
    del raw["compute_core_seconds"]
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
# Verifier identity: content-addressed digest, enforced -- not a free-text label
# --------------------------------------------------------------------------- #

def test_compute_verifier_digest_is_stable_sha256_hex():
    d = compute_verifier_digest(_dummy_verify, {"tolerance": 0})
    assert len(d) == 64
    assert all(c in "0123456789abcdef" for c in d)
    assert d == compute_verifier_digest(_dummy_verify, {"tolerance": 0})


def test_compute_verifier_digest_changes_with_params():
    d1 = compute_verifier_digest(_dummy_verify, {"tolerance": 0})
    d2 = compute_verifier_digest(_dummy_verify, {"tolerance": 1})
    assert d1 != d2


def test_compute_verifier_digest_changes_with_one_byte_of_source():
    """Flip effectively one byte of the verifier's source (a trivial rewrite that
    changes nothing behaviorally-obvious) and the digest must change -- staleness
    is a fact the code computes, not a version bump a human has to remember."""
    def verify_v1(a, b):
        return a == b

    def verify_v2(a, b):
        return a==b  # noqa: E225 -- deliberately just whitespace-different source text

    d1 = compute_verifier_digest(verify_v1, {})
    d2 = compute_verifier_digest(verify_v2, {})
    assert d1 != d2


def test_compute_verifier_digest_rejects_float_params():
    # Matches assay/integrity.py's canonical_json: floats are rejected outright
    # because their repr is not portably deterministic across platforms/versions.
    with pytest.raises(TypeError):
        compute_verifier_digest(_dummy_verify, {"tolerance": 0.001})


def test_assert_same_verifier_passes_when_all_equal():
    rows = validate([make_raw(), make_raw(instance_id="inst-0002")])
    assert assert_same_verifier(rows) == DIGEST


def test_assert_same_verifier_raises_on_mismatch():
    other_digest = compute_verifier_digest(lambda a, b: a != b, {})
    rows = validate([make_raw(), make_raw(instance_id="inst-0002", verifier_digest=other_digest)])
    with pytest.raises(VerifierMismatch):
        assert_same_verifier(rows)


def test_assert_same_verifier_raises_on_empty():
    with pytest.raises(VerifierMismatch):
        assert_same_verifier([])
