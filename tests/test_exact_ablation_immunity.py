"""
tests/test_exact_ablation_immunity.py

The Δ=0 positive control, extended to Genre A (assay/exact.py, SAT-based
exact circuit synthesis). Genre B's enumerator is structurally immune to the
plant_visible hint because it never receives an ablation flag at all -- it
only ever sees the raw truth table. exact_synthesize(...) in assay/exact.py
has the exact same property (no ablation parameter in its signature), but
that property had zero test coverage before this file: nothing asserted
that two harness call sites -- one simulating "plant_hidden" wiring, one
simulating "plant_visible" wiring -- actually produce byte-identical
results, and nothing asserted the signature itself carries no
ablation-shaped parameter that a harness could wire a hint through even by
accident.

Belt and braces, same as the hardness invariant elsewhere in this project
(enforced by both a static grep AND a runtime scan): this file provides
BOTH a runtime Δ=0 equality check (the actual solver call, twice, through
differently-shaped surrounding code) AND a static signature-introspection
check (no ablation-related parameter name exists to leak a hint into, now
or if someone adds one later without updating this test).

`exact.py` needs pysat. If it's unavailable in this environment, this whole
module is skipped cleanly at collection time -- never an import error.
"""

import inspect

import pytest

pysat = pytest.importorskip("pysat", reason="pysat not installed in this environment")

from assay.exact import exact_synthesize  # noqa: E402  (import after importorskip, deliberately)


# A fixed small-n truth table: (NOT(x0 AND x1)) XOR x2, the exact function
# used as the pinned-format example elsewhere in this project (see
# tests/test_exact.py::test_pinned_format_example_reproduces_correctly) --
# reused here as a stable, independently-known-nontrivial fixture, not
# reimplemented from scratch.
_N = 3


def _truth_table():
    def fn(a, b, c):
        return (1 - (a & b)) ^ c
    rows = 1 << _N
    return [int(fn(*[(r >> j) & 1 for j in range(_N)])) for r in range(rows)]


def _call_site_plant_hidden(truth_table, n):
    """Simulates a harness wiring where the ablation flag never reaches
    this call site at all -- plant_hidden means the solver is invoked with
    no knowledge of whether a planted circuit hint exists anywhere upstream.
    Deliberately different surrounding shape from the plant_visible site
    below (different local variable names, an unrelated bookkeeping step)
    so the two call sites are not literally the same code path -- the
    invariant under test is that exact_synthesize's OUTPUT does not depend
    on this surrounding shape, only on (truth_table, n, max_gates, timeout,
    solver_name).
    """
    _harness_mode = "plant_hidden"  # noqa: F841 -- present only to shape this call site differently
    tt = list(truth_table)
    result = exact_synthesize(tt, n, max_gates=6, timeout=30.0, solver_name="glucose3")
    return result


def _call_site_plant_visible(truth_table, n):
    """Simulates a harness wiring where a plant_visible hint WOULD be
    available upstream (e.g. the harness knows a planted-optimal netlist
    exists for this instance) -- but that hint is never threaded into this
    call, because exact_synthesize's signature has nowhere to put it. This
    call site is deliberately shaped differently from
    _call_site_plant_hidden above (extra no-op context, different variable
    names) to prove the equality holds across genuinely different call
    shapes, not just a copy-pasted invocation.
    """
    _known_planted_hint_available = True  # noqa: F841 -- the hint that must NOT reach exact_synthesize
    for _ in range(1):  # unrelated surrounding structure, no-op
        pass
    truth_table_copy = list(truth_table)
    result = exact_synthesize(
        truth_table_copy, n, max_gates=6, timeout=30.0, solver_name="glucose3",
    )
    return result


def test_delta_zero_between_plant_hidden_and_plant_visible_call_sites():
    tt = _truth_table()
    result_hidden = _call_site_plant_hidden(tt, _N)
    result_visible = _call_site_plant_visible(tt, _N)

    assert result_hidden.proven, result_hidden.detail
    assert result_visible.proven, result_visible.detail

    # Delta=0: identical truth_table/n through two differently-shaped call
    # sites must yield an EXACTLY equal proven-optimal gate count and an
    # exactly equal netlist -- not "close", not "same gate count different
    # wiring", byte-identical.
    assert result_hidden.optimal_gate_count == result_visible.optimal_gate_count
    assert result_hidden.netlist == result_visible.netlist
    assert result_hidden.proven == result_visible.proven


def test_exact_synthesize_signature_has_no_ablation_parameter():
    """Static check: the signature itself must carry no ablation-shaped
    parameter -- so hint-leakage into the solver is structurally prevented
    (there is nowhere to plug a hint in), not merely absent by current
    convention. Mirrors the project's belt-and-braces pattern of pairing a
    runtime check (above) with a static one (this test) for the same
    invariant.
    """
    params = inspect.signature(exact_synthesize).parameters
    banned_substrings = (
        "ablation", "plant", "hint", "hidden", "visible", "oracle", "cheat",
    )
    offending = [
        name for name in params
        if any(banned in name.lower() for banned in banned_substrings)
    ]
    assert offending == [], (
        f"exact_synthesize's signature contains ablation-shaped parameter(s): {offending} "
        f"-- full signature: {params!r}"
    )
    # And the exact set of parameters exact_synthesize is documented (and
    # tested elsewhere) to accept -- a second, independent lock so an added
    # parameter of any kind (ablation-named or not) is a visible diff here.
    assert set(params.keys()) == {"truth_table", "n", "max_gates", "timeout", "solver_name"}
