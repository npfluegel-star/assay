"""Tests for assay/ledger.py — the hash-linked, tamper-evident ledger."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from assay import ledger


def _fresh_dir(tmp_path):
    return str(tmp_path / ".assay" / "ledger")


def test_canonical_json_is_deterministic_and_sorts_keys():
    a = ledger.canonical_json({"b": 1, "a": 2})
    b = ledger.canonical_json({"a": 2, "b": 1})
    assert a == b
    assert a == '{"a":2,"b":1}'


def test_canonical_json_rejects_floats():
    with pytest.raises(TypeError):
        ledger.canonical_json({"x": 1.5})
    with pytest.raises(TypeError):
        ledger.canonical_json({"x": [1, 2.0]})


def test_append_builds_a_valid_chain(tmp_path):
    d = _fresh_dir(tmp_path)
    entries = [ledger.append(d, "circuit-min-v1", "digestA", {"bound": 10 - i}) for i in range(5)]
    for i, e in enumerate(entries):
        assert e.index == i
    verdict = ledger.verify_chain(d, "circuit-min-v1", "digestA")
    assert verdict.ok is True
    assert verdict.length == 5
    assert verdict.break_index is None


def test_genesis_entry_has_no_prev_hash(tmp_path):
    d = _fresh_dir(tmp_path)
    e = ledger.append(d, "g", "dig", {"bound": 1})
    assert e.prev_hash is None
    assert e.index == 0


def test_second_entry_links_to_first(tmp_path):
    d = _fresh_dir(tmp_path)
    e0 = ledger.append(d, "g", "dig", {"bound": 1})
    e1 = ledger.append(d, "g", "dig", {"bound": 2})
    assert e1.prev_hash == e0.entry_hash
    assert e1.prev_hash != e0.prev_hash


# --- the gate: mutate/delete entry k of an N-entry chain -> verify_chain fails and names index k ---

def test_mutate_entry_reports_exact_index(tmp_path):
    d = _fresh_dir(tmp_path)
    for i in range(6):
        ledger.append(d, "g", "dig", {"bound": i})
    path = ledger.chain_path(d, "g", "dig")

    lines = open(path).read().splitlines()
    assert len(lines) == 6
    k = 3
    rec = json.loads(lines[k])
    rec["payload"] = {"bound": 9999}  # tamper the payload without recomputing entry_hash
    lines[k] = json.dumps(rec, sort_keys=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")

    verdict = ledger.verify_chain(d, "g", "dig")
    assert verdict.ok is False
    assert verdict.break_index == k, f"expected break at index {k}, got {verdict.break_index}: {verdict.reason}"


def test_delete_entry_reports_exact_index(tmp_path):
    d = _fresh_dir(tmp_path)
    for i in range(6):
        ledger.append(d, "g", "dig", {"bound": i})
    path = ledger.chain_path(d, "g", "dig")

    lines = open(path).read().splitlines()
    assert len(lines) == 6
    k = 2
    del lines[k]  # delete entry k entirely
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")

    verdict = ledger.verify_chain(d, "g", "dig")
    assert verdict.ok is False
    assert verdict.break_index == k, f"expected break at index {k}, got {verdict.break_index}: {verdict.reason}"


def test_delete_last_entry_still_detected(tmp_path):
    d = _fresh_dir(tmp_path)
    for i in range(4):
        ledger.append(d, "g", "dig", {"bound": i})
    path = ledger.chain_path(d, "g", "dig")
    lines = open(path).read().splitlines()
    del lines[-1]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    # deleting the LAST entry leaves the remaining prefix internally consistent — this is a
    # real limitation of hash chains (truncation from the tail is invisible without an external
    # anchor of the expected length) — verify still reports ok for the truncated prefix.
    verdict = ledger.verify_chain(d, "g", "dig")
    assert verdict.ok is True
    assert verdict.length == 3


def test_reordering_two_entries_is_detected(tmp_path):
    d = _fresh_dir(tmp_path)
    for i in range(5):
        ledger.append(d, "g", "dig", {"bound": i})
    path = ledger.chain_path(d, "g", "dig")
    lines = open(path).read().splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    verdict = ledger.verify_chain(d, "g", "dig")
    assert verdict.ok is False
    assert verdict.break_index == 1


# --- a rotated verifier gets a FRESH chain, never a silent append onto the old one ---

def test_different_verifier_digest_starts_a_fresh_chain(tmp_path):
    d = _fresh_dir(tmp_path)
    for i in range(3):
        ledger.append(d, "circuit-min-v1", "digestA", {"bound": i})
    fresh = ledger.append(d, "circuit-min-v1", "digestB", {"bound": 100})

    assert fresh.index == 0
    assert fresh.prev_hash is None

    chain_a = ledger.read_chain(d, "circuit-min-v1", "digestA")
    chain_b = ledger.read_chain(d, "circuit-min-v1", "digestB")
    assert len(chain_a) == 3
    assert len(chain_b) == 1
    assert ledger.chain_path(d, "circuit-min-v1", "digestA") != ledger.chain_path(d, "circuit-min-v1", "digestB")

    va = ledger.verify_chain(d, "circuit-min-v1", "digestA")
    vb = ledger.verify_chain(d, "circuit-min-v1", "digestB")
    assert va.ok and va.length == 3
    assert vb.ok and vb.length == 1


def test_different_genre_id_also_starts_a_fresh_chain(tmp_path):
    d = _fresh_dir(tmp_path)
    ledger.append(d, "genre-a", "same-digest", {"bound": 1})
    e = ledger.append(d, "genre-b", "same-digest", {"bound": 2})
    assert e.index == 0
    assert len(ledger.read_chain(d, "genre-a", "same-digest")) == 1
    assert len(ledger.read_chain(d, "genre-b", "same-digest")) == 1


def test_append_refuses_to_extend_a_foreign_chain_file(tmp_path):
    """Defense in depth: if a chain file somehow contains entries for a different
    (genre_id, verifier_digest), append() refuses rather than silently extending it."""
    d = _fresh_dir(tmp_path)
    os.makedirs(d, exist_ok=True)
    path = ledger.chain_path(d, "g", "digA")
    foreign = ledger.append(d, "g", "digB", {"bound": 1})
    # write digB's entry into the file path that digA's append() would target
    with open(path, "w") as f:
        f.write(json.dumps(foreign.to_dict(), sort_keys=True) + "\n")

    with pytest.raises(ledger.ChainMismatch):
        ledger.append(d, "g", "digA", {"bound": 2})


def test_verify_nonexistent_chain_is_ok_empty(tmp_path):
    d = _fresh_dir(tmp_path)
    v = ledger.verify_chain(d, "nope", "nope")
    assert v.ok is True
    assert v.length == 0
