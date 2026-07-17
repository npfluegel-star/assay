"""assay/verify.py: known-good/known-wrong circuits, one test per REJECT branch, and the
differential test that earns the bit-parallel optimization (it must equal a naive
per-assignment reference on randomized circuits, or the speedup is worthless)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from assay import verify
from assay.verify import VerifyResult, evaluate_bitparallel, evaluate_naive, verify as run_verify
from tests._circuits import random_netlist

# ---------------------------------------------------------------------------
# known-good / known-wrong circuits with hand-computed gate counts + truth tables
# ---------------------------------------------------------------------------


def test_and_circuit_known_good():
    netlist = "g0 = AND x0 x1\nout = g0\n"
    # n=2: assignment i, x0=bit0(i), x1=bit1(i). AND is 1 only at i=3 (x0=1,x1=1).
    result = run_verify(netlist, truth_table=0b1000, n=2)
    assert result == VerifyResult(True, 1, result.reason)
    assert result.correct is True
    assert result.gate_count == 1


def test_and_circuit_known_wrong():
    netlist = "g0 = AND x0 x1\nout = g0\n"
    result = run_verify(netlist, truth_table=0b0000, n=2)
    assert result.correct is False
    assert result.gate_count == 1
    assert "does not match" in result.reason


def test_or_circuit_known_good():
    netlist = "g0 = OR x0 x1\nout = g0\n"
    # OR is 0 only at i=0.
    result = run_verify(netlist, truth_table=0b1110, n=2)
    assert result.correct is True
    assert result.gate_count == 1


def test_not_circuit_known_good():
    netlist = "g0 = NOT x0\nout = g0\n"
    # n=1: i=0 -> x0=0 -> NOT=1; i=1 -> x0=1 -> NOT=0.
    result = run_verify(netlist, truth_table=0b01, n=1)
    assert result.correct is True
    assert result.gate_count == 1


def test_multi_gate_circuit_known_good():
    # The pinned example from the spec: g0=AND x0 x1; g1=NOT g0; g2=XOR g1 x2; out=g2.
    netlist = "g0 = AND x0 x1\ng1 = NOT g0\ng2 = XOR g1 x2\nout = g2\n"
    # Hand-computed truth table (bit i = out at assignment i, x_j = bit j of i):
    # i=0..7 -> out = 1,1,1,0,0,0,0,1  => bits set at {0,1,2,7} = 1+2+4+128 = 135
    result = run_verify(netlist, truth_table=135, n=3)
    assert result.correct is True
    assert result.gate_count == 3


def test_multi_gate_circuit_known_wrong():
    netlist = "g0 = AND x0 x1\ng1 = NOT g0\ng2 = XOR g1 x2\nout = g2\n"
    result = run_verify(netlist, truth_table=135 ^ 1, n=3)  # flip one bit
    assert result.correct is False
    assert result.gate_count == 3


def test_constant_operand_known_good():
    netlist = "g0 = AND x0 1\nout = g0\n"  # x0 AND 1 == x0
    # x0 alone over n=2: i=0->0, i=1->1, i=2->0, i=3->1 => bits {1,3} set = 2+8 = 10
    result = run_verify(netlist, truth_table=0b1010, n=2)
    assert result.correct is True


def test_input_column_matches_definition_directly():
    # Sanity: x1's own column, taken raw (no gates), must equal bit j of i for every i.
    netlist = "g0 = OR x1 0\nout = g0\n"
    total = 1 << 3
    expected = sum((1 << i) for i in range(total) if (i >> 1) & 1)
    result = run_verify(netlist, truth_table=expected, n=3)
    assert result.correct is True


# ---------------------------------------------------------------------------
# one test per REJECT branch
# ---------------------------------------------------------------------------


def test_reject_malformed_line():
    r = run_verify("this is not a valid line\nout = 0\n", truth_table=0, n=1)
    assert r.correct is False
    assert "malformed" in r.reason


def test_reject_unknown_gate_op():
    r = run_verify("g0 = NAND x0 x1\nout = g0\n", truth_table=0, n=2)
    assert r.correct is False
    assert "unknown gate op" in r.reason


def test_reject_wrong_operand_count():
    r = run_verify("g0 = AND x0\nout = g0\n", truth_table=0, n=2)
    assert r.correct is False
    assert "wrong operand count" in r.reason


def test_reject_undefined_reference():
    r = run_verify("g0 = AND x0 x9\nout = g0\n", truth_table=0, n=2)
    assert r.correct is False
    assert "undefined" in r.reason


def test_reject_forward_reference():
    r = run_verify("g0 = AND g1 x0\ng1 = NOT x0\nout = g1\n", truth_table=0, n=1)
    assert r.correct is False
    assert "undefined" in r.reason or "forward" in r.reason


def test_reject_cycle_via_self_reference():
    # g0 references itself before it's defined -- structurally the same rejection path as any
    # forward reference, which is exactly what makes a cycle impossible (see _parse docstring).
    r = run_verify("g0 = AND g0 x0\nout = g0\n", truth_table=0, n=1)
    assert r.correct is False
    assert "undefined" in r.reason or "forward" in r.reason


def test_reject_duplicate_gate_id():
    r = run_verify("g0 = NOT x0\ng0 = NOT x0\nout = g0\n", truth_table=0, n=1)
    assert r.correct is False
    assert "duplicate" in r.reason


def test_reject_missing_out():
    r = run_verify("g0 = NOT x0\n", truth_table=0, n=1)
    assert r.correct is False
    assert "missing out" in r.reason


def test_reject_out_not_last_line():
    r = run_verify("out = x0\ng0 = NOT x0\n", truth_table=0, n=1)
    assert r.correct is False
    assert "final line" in r.reason


def test_reject_multiple_out_lines():
    r = run_verify("g0 = NOT x0\nout = g0\nout = x0\n", truth_table=0, n=1)
    assert r.correct is False
    assert "final line" in r.reason


def test_reject_invalid_operand_token():
    r = run_verify("g0 = AND x0 y5\nout = g0\n", truth_table=0, n=2)
    assert r.correct is False
    assert "invalid operand token" in r.reason


def test_reject_oversized_n():
    r = run_verify("g0 = NOT x0\nout = g0\n", truth_table=0, n=verify.MAX_N + 1)
    assert r.correct is False
    assert "oversized or invalid n" in r.reason


def test_reject_invalid_n_type():
    r = run_verify("g0 = NOT x0\nout = g0\n", truth_table=0, n=0)
    assert r.correct is False
    assert "oversized or invalid n" in r.reason


def test_reject_oversized_netlist():
    with patch.object(verify, "MAX_GATES", 3):
        netlist = "\n".join(f"g{i} = NOT x0" for i in range(10)) + "\nout = g9\n"
        r = run_verify(netlist, truth_table=0, n=1)
    assert r.correct is False
    assert "oversized netlist" in r.reason


def test_reject_invalid_truth_table():
    r = run_verify("g0 = NOT x0\nout = g0\n", truth_table=-1, n=1)
    assert r.correct is False
    assert "invalid truth table" in r.reason

    r2 = run_verify("g0 = NOT x0\nout = g0\n", truth_table=1 << 10, n=1)  # way more bits than 2^1
    assert r2.correct is False
    assert "invalid truth table" in r2.reason


def test_reject_timeout():
    r = run_verify("g0 = NOT x0\nout = g0\n", truth_table=0, n=1, timeout=-1.0)
    assert r.correct is False
    assert "timeout" in r.reason


def test_default_timeout_s_is_patchable_not_captured_at_def_time():
    # Same bug class already fixed for MAX_GATES (test_reject_oversized_netlist above):
    # `timeout: float = DEFAULT_TIMEOUT_S` as a default parameter would capture the constant's
    # value once at import time, so patch.object(verify, "DEFAULT_TIMEOUT_S", ...) would
    # silently do nothing on any call that omits `timeout`. verify() and evaluate_bitparallel()
    # must read DEFAULT_TIMEOUT_S from the module namespace at call time instead, so a caller
    # that relies on the *default* (not an explicit timeout=) still observes the patched value.
    with patch.object(verify, "DEFAULT_TIMEOUT_S", -1.0):
        r = run_verify("g0 = NOT x0\nout = g0\n", truth_table=0, n=1)  # no explicit timeout=
    assert r.correct is False
    assert "timeout" in r.reason

    with patch.object(verify, "DEFAULT_TIMEOUT_S", -1.0):
        with pytest.raises(verify.RejectError):
            evaluate_bitparallel("g0 = NOT x0\nout = g0\n", 1)  # no explicit timeout=


def test_reject_empty_netlist():
    r = run_verify("", truth_table=0, n=1)
    assert r.correct is False


def test_reject_nondeterminism_is_caught():
    # Force the two internal evaluations to disagree and confirm verify() rejects rather than
    # silently trusting the first pass.
    netlist = "g0 = NOT x0\nout = g0\n"
    with patch.object(verify, "_evaluate", side_effect=[0b01, 0b10]):
        r = run_verify(netlist, truth_table=0b01, n=1)
    assert r.correct is False
    assert "non-deterministic" in r.reason


def test_never_returns_correct_true_on_exception_path():
    # A pathological internal failure must still fail closed, not raise out of verify().
    netlist = "g0 = NOT x0\nout = g0\n"
    with patch.object(verify, "_evaluate", side_effect=RuntimeError("boom")):
        r = run_verify(netlist, truth_table=0, n=1)
    assert r.correct is False
    assert "internal error" in r.reason


# ---------------------------------------------------------------------------
# the differential test that justifies the optimization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", range(20))
def test_bitparallel_matches_naive_reference(n, seed):
    gate_count = 15
    netlist = random_netlist(n=n, gate_count=gate_count, seed=seed * 100 + n)
    fast = evaluate_bitparallel(netlist, n)
    slow = evaluate_naive(netlist, n)
    assert fast == slow, f"bit-parallel disagreed with naive reference: n={n} seed={seed}"
