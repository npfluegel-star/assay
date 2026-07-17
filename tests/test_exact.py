"""Tests for assay.exact -- SAT-based exact circuit synthesis.

`python-sat` is an optional dependency (see pyproject.toml's `exact` extra) -- it is a real,
heavier native-extension dependency, and not every worktree/venv that runs the rest of the
suite installs it. `pytest.importorskip` below makes that an explicit, clean SKIP when it is
absent, rather than a collection ERROR that fails `pytest tests/` outright (which is what
happened before: `assay.exact` imports pysat unconditionally at module level, so a bare
`from assay.exact import ...` with pysat missing raised ModuleNotFoundError during collection).
"""

import itertools
import random

import pytest

pytest.importorskip("pysat", reason="python-sat is an optional dependency (extra: exact)")

from assay.exact import exact_synthesize, gate_count, simulate


def _tt_from_fn(fn, n):
    rows = 1 << n
    return [int(fn(*[(r >> j) & 1 for j in range(n)])) for r in range(rows)]


def test_pysat_solves_trivial_instance():
    """Guards the actual claim in the brief: pysat imports and solves."""
    from pysat.solvers import Solver

    with Solver(name="cadical195") as s:
        s.add_clause([1, 2])
        s.add_clause([-1])
        assert s.solve() is True
        model = s.get_model()
        assert -1 in model and 2 in model


@pytest.mark.parametrize(
    "fn,n,expected_k",
    [
        (lambda a, b: a & b, 2, 1),           # AND
        (lambda a, b: a | b, 2, 1),           # OR
        (lambda a, b: a ^ b, 2, 1),           # XOR
        (lambda a: a, 1, 0),                  # identity, no gates needed
        (lambda a: 1 - a, 1, 1),              # NOT
        (lambda a, b: 0, 2, 0),               # constant 0, no gates needed
        (lambda a, b: 1, 2, 0),               # constant 1, no gates needed
    ],
)
def test_known_optimal_gate_counts(fn, n, expected_k):
    tt = _tt_from_fn(fn, n)
    result = exact_synthesize(tt, n, max_gates=4, timeout=30.0)
    assert result.proven, result.detail
    assert not result.timed_out
    assert result.optimal_gate_count == expected_k
    assert gate_count(result.netlist) == expected_k
    assert list(simulate(result.netlist, n)) == tt


def test_pinned_format_example_reproduces_correctly():
    # (NOT(x0 AND x1)) XOR x2 -- the exact function from the pinned-format
    # example in the brief (NAND(x0,x1) XOR x2).
    fn = lambda a, b, c: (1 - (a & b)) ^ c
    n = 3
    tt = _tt_from_fn(fn, n)
    result = exact_synthesize(tt, n, max_gates=5, timeout=30.0)
    assert result.proven, result.detail
    assert list(simulate(result.netlist, n)) == tt
    # sanity: k-1 must genuinely be unreachable, i.e. optimum found is <= the
    # brief's 3-gate example (it may be smaller; must not be larger)
    assert result.optimal_gate_count <= 3


def test_cadical_interrupt_is_unsupported_and_we_refuse_to_trust_its_timeout():
    """Documents and locks in a real finding: python-sat's CaDiCaL binding
    raises NotImplementedError from interrupt()/solve_limited(), so a
    wall-clock timeout against it is silently unenforceable. exact.py must
    refuse to use it as a default/fallback, and must raise loudly (not
    silently trust a late result) if a caller forces it anyway."""
    from assay.exact import _solve_k

    # Needs to be big enough that solving outlasts the timer's scheduling
    # latency, so the timer thread's interrupt() call actually lands while
    # solve_limited() is still in flight (proving the backend ignores it).
    random.seed(3)
    n = 5
    tt = [random.randint(0, 1) for _ in range(1 << n)]
    with pytest.raises(RuntimeError, match="does not support wall-clock interrupt"):
        _solve_k(tt, n, 6, timeout=0.05, solver_name="cadical195")


def test_timeout_yields_honest_unproven_result():
    # An artificially tiny timeout on a nontrivial instance must never be
    # reported as proven.
    random.seed(0)
    n = 4
    tt = [random.randint(0, 1) for _ in range(1 << n)]
    result = exact_synthesize(tt, n, max_gates=6, timeout=1e-9)
    assert result.timed_out or not result.proven
    if result.timed_out:
        assert result.optimal_gate_count is None
        assert result.netlist is None


def test_unsat_exhaustion_is_not_a_timeout():
    # A function that provably needs more gates than max_gates allows should
    # report proven=False, timed_out=False (a real proven lower bound), not
    # silently claim an optimum.
    # A 2-input function needs at most 1 gate under this basis (AND/OR/XOR
    # directly, or NOT+something) -- pick max_gates=0 so only k=0 (bare
    # wire/const) is tried, which is UNSAT for a genuine 2-input AND.
    tt = _tt_from_fn(lambda a, b: a & b, 2)
    result = exact_synthesize(tt, 2, max_gates=0, timeout=10.0)
    assert result.proven is False
    assert result.timed_out is False
    assert result.optimal_gate_count is None


def test_netlist_format_matches_pinned_spec():
    tt = _tt_from_fn(lambda a, b: a ^ b, 2)
    result = exact_synthesize(tt, 2, max_gates=3, timeout=10.0)
    lines = result.netlist.strip().splitlines()
    assert lines[-1].startswith("out = ")
    for line in lines[:-1]:
        lhs = line.split("=")[0].strip()
        assert lhs.startswith("g") and lhs[1:].isdigit()


def test_simulate_rejects_bad_netlist():
    with pytest.raises(ValueError):
        simulate("g0 = AND x0 x1\nout = g99\n", 2)  # undefined reference
    with pytest.raises(ValueError):
        simulate("g0 = AND x0 x1\n", 2)  # missing out line


@pytest.mark.parametrize("n", [2, 3])
def test_random_functions_roundtrip(n):
    random.seed(42)
    for _ in range(3):
        tt = [random.randint(0, 1) for _ in range(1 << n)]
        result = exact_synthesize(tt, n, max_gates=8, timeout=20.0)
        assert result.proven, result.detail
        assert list(simulate(result.netlist, n)) == tt
