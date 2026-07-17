"""assay/genres/planted/families.py: the shared_subterm plant family, cross-checked against
the EXISTING verifier (assay/verify.py) on every sampled circuit -- never a second,
hand-rolled verifier. Also the two slack proofs the family must pass:

  1. a per-instance PROOF at production n (6, 7): cse_optimize finds a strictly smaller
     circuit, margin = B - |C'| >= MIN_MARGIN, or plant() rejects and resamples.
  2. a family-level PROOF at n=4 via exact SAT synthesis (assay/exact.py): the family's
     natural output is not already the global optimum. Parity (an XOR chain) is kept as
     the hand-built negative fixture -- it must FAIL this same check (optimum == |C|,
     zero slack), proving the check has teeth.
"""

from __future__ import annotations

import random
import re

import pytest

from assay.exact import exact_synthesize
from assay.genres.planted.families import (
    Circuit,
    MIN_MARGIN,
    PlantExhausted,
    SharedSubtermFamily,
    all_families,
    build_parity_negative_fixture,
    cse_optimize,
    gate_count,
    get_family,
    hint,
    plant,
    register,
    shared_subterm,
    trivial_dnf_gate_count,
)
from assay.verify import evaluate_bitparallel
from assay.verify import verify as run_verify

N_VALUES = (6, 7)
SEEDS = range(12)


# ---------------------------------------------------------------------------------------
# every sampled circuit cross-checked against assay/verify.py
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", N_VALUES)
@pytest.mark.parametrize("seed", SEEDS)
def test_sampled_circuit_verifies_against_verify_py(n, seed):
    rng = random.Random(seed)
    circuit = shared_subterm.sample(n, rng)
    truth_table = evaluate_bitparallel(circuit.netlist, n)
    result = run_verify(circuit.netlist, truth_table, n)
    assert result.correct is True, result.reason
    assert result.gate_count == circuit.gate_count
    assert gate_count(circuit) == circuit.gate_count


@pytest.mark.parametrize("n", N_VALUES)
@pytest.mark.parametrize("seed", SEEDS)
def test_sampled_circuit_uses_only_pinned_basis_and_positive_literals(n, seed):
    # shared_subterm deliberately never emits NOT or constants -- see families.py's
    # module docstring on why (keeps the ANF comparison in plant_recovery.py exact).
    rng = random.Random(seed)
    circuit = shared_subterm.sample(n, rng)
    ops = set()
    for line in circuit.netlist.strip().splitlines():
        if line.startswith("out"):
            continue
        ops.add(line.split("=")[1].strip().split()[0])
    assert ops <= {"AND", "XOR"}


# ---------------------------------------------------------------------------------------
# the registry seam
# ---------------------------------------------------------------------------------------


def test_registry_contains_shared_subterm():
    families = all_families()
    ids = {f.family_id for f in families}
    assert "shared_subterm" in ids
    assert get_family("shared_subterm") is shared_subterm


def test_registry_rejects_duplicate_family_id():
    with pytest.raises(ValueError):
        register(SharedSubtermFamily())


def test_hint_is_true_and_does_not_leak_wires_or_indices():
    rng = random.Random(0)
    circuit = shared_subterm.sample(6, rng)
    text = hint(circuit)
    assert isinstance(text, str) and text.strip()
    # must name the family's structure, never a specific wire/gate id from THIS instance
    for token in ("g0", "g1", "x0", "x1", "x2", "x3", "x4", "x5"):
        assert token not in text
    # must not leak which variables/bases were actually planted -- no digit at all, since
    # every wire/gate reference in the pinned format is a bare digit-suffixed identifier
    assert not any(ch.isdigit() for ch in text)


def test_hint_matches_family_hint_method():
    rng = random.Random(1)
    circuit = shared_subterm.sample(6, rng)
    assert hint(circuit) == shared_subterm.hint(circuit)


# ---------------------------------------------------------------------------------------
# cse_optimize: correctness on hand-built cases with obvious redundancy
# ---------------------------------------------------------------------------------------


def test_cse_optimize_merges_two_identical_and_chains():
    # g0/g1 and g2/g3 compute the byte-identical function (x0 AND x1 AND x2), built via
    # two totally separate gate chains -- exactly the "zero CSE" naive-compilation
    # discipline families.py uses. cse_optimize must collapse them to one.
    netlist = (
        "g0 = AND x0 x1\n"
        "g1 = AND g0 x2\n"
        "g2 = AND x0 x1\n"
        "g3 = AND g2 x2\n"
        "g4 = XOR g1 g3\n"
        "out = g4\n"
    )
    n = 3
    truth_table = evaluate_bitparallel(netlist, n)
    assert truth_table == 0  # a XOR a == 0 identically
    optimized, count = cse_optimize(netlist, n)
    result = run_verify(optimized, truth_table, n)
    assert result.correct is True
    # the whole thing collapses to the constant 0 -- zero gates needed
    assert count == 0
    assert optimized.strip() in ("out = 0",)


def test_cse_optimize_finds_shared_and_prefix():
    # (x0 AND x1 AND x2) XOR (x0 AND x1 AND x3), naively compiled with two separate
    # (x0 AND x1) sub-chains -- cse_optimize must merge the shared base and drop one
    # AND gate, without changing the function.
    netlist = (
        "g0 = AND x0 x1\n"
        "g1 = AND g0 x2\n"
        "g2 = AND x0 x1\n"
        "g3 = AND g2 x3\n"
        "g4 = XOR g1 g3\n"
        "out = g4\n"
    )
    n = 4
    truth_table = evaluate_bitparallel(netlist, n)
    optimized, count = cse_optimize(netlist, n)
    result = run_verify(optimized, truth_table, n)
    assert result.correct is True
    assert count < 5  # strictly smaller than the naive 5-gate original
    assert count == 4  # one shared AND(x0,x1) instead of two


def test_cse_optimize_is_a_noop_on_an_already_minimal_netlist():
    netlist = "g0 = AND x0 x1\nout = g0\n"
    n = 2
    truth_table = evaluate_bitparallel(netlist, n)
    optimized, count = cse_optimize(netlist, n)
    assert count == 1
    result = run_verify(optimized, truth_table, n)
    assert result.correct is True


# ---------------------------------------------------------------------------------------
# plant(): the generation-time margin PROOF
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", N_VALUES)
def test_plant_always_meets_min_margin_and_verifies(n):
    rng = random.Random(1000 + n)
    for _ in range(15):
        instance = plant("shared_subterm", n, rng)
        assert instance.margin >= MIN_MARGIN
        assert instance.bound - instance.margin >= 1  # C' still has at least 1 gate typically, but not required
        result = run_verify(instance.witness_cse_netlist, instance.truth_table, n)
        assert result.correct is True
        result_c = run_verify(instance.witness_netlist, instance.truth_table, n)
        assert result_c.correct is True
        assert result_c.gate_count == instance.bound


def test_planted_instance_public_never_exposes_netlists_or_meta():
    rng = random.Random(5)
    instance = plant("shared_subterm", 6, rng)
    public = instance.public()
    assert set(public.keys()) == {"n", "family_id", "truth_table", "bound", "hint"}
    rendered = repr(public)
    # the private netlists must never leak into the public view -- the hint is generic
    # prose and legitimately contains the English word "AND", so check for actual
    # netlist syntax (gate-definition lines, wire refs) rather than that bare substring
    assert instance.witness_netlist not in rendered
    assert instance.witness_cse_netlist not in rendered
    assert not re.search(r"\bg[0-9]+ =", rendered)
    assert not re.search(r"\bx[0-9]+\b", rendered)


def test_plant_exhausted_when_min_margin_is_unreachable():
    rng = random.Random(0)
    with pytest.raises(PlantExhausted):
        plant("shared_subterm", 6, rng, min_margin=1000, max_attempts=5)


# ---------------------------------------------------------------------------------------
# non-triviality: the plant must be meaningfully smaller than the trivial DNF
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", N_VALUES)
def test_plant_bound_is_smaller_than_trivial_dnf(n):
    rng = random.Random(2000 + n)
    ratios = []
    for _ in range(10):
        instance = plant("shared_subterm", n, rng)
        dnf_count = trivial_dnf_gate_count(n, instance.truth_table)
        assert instance.bound <= dnf_count
        if dnf_count:
            ratios.append(instance.bound / dnf_count)
    assert ratios  # sanity: we actually measured something
    # report-worthy assertion, not a tight bound: the plant should typically undercut a
    # trivial DNF by a real margin, not just tie it
    assert sum(ratios) / len(ratios) < 0.9


def test_trivial_dnf_gate_count_known_cases():
    # AND(x0,x1) n=2: DNF = single term x0 AND x1, 1 gate.
    tt = evaluate_bitparallel("g0 = AND x0 x1\nout = g0\n", 2)
    assert trivial_dnf_gate_count(2, tt) == 1
    # constant 0: no true rows, zero gates.
    assert trivial_dnf_gate_count(2, 0) == 0
    # constant 1 over n=2 (all 4 rows true): 4 terms of 1 gate each (2 literals: 1 AND,
    # plus 1 NOT for each negated literal used) reduced by OR; just check it verifies.
    full_mask = (1 << 4) - 1
    count = trivial_dnf_gate_count(2, full_mask)
    assert count >= 1


# ---------------------------------------------------------------------------------------
# the n=4 exact-synthesis slack test -- the family-level headroom PROOF, and the
# negative fixture that proves the check has teeth
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_registered_family_has_real_slack_at_n4_proven_by_exact_synthesis(seed):
    rng = random.Random(seed)
    circuit = shared_subterm.sample(4, rng)
    truth_table = evaluate_bitparallel(circuit.netlist, 4)
    bits = [(truth_table >> i) & 1 for i in range(1 << 4)]
    result = exact_synthesize(bits, 4, max_gates=circuit.gate_count, timeout=20.0)
    assert result.proven, f"exact synthesis inconclusive: {result.detail}"
    assert result.optimal_gate_count < circuit.gate_count, (
        f"family shared_subterm has ZERO slack at n=4 seed={seed}: "
        f"optimum={result.optimal_gate_count} B={circuit.gate_count} -- this family must "
        f"not be registered if this ever fires"
    )


def test_parity_negative_fixture_has_zero_slack_proving_the_check_has_teeth():
    # The canonical failure the coordinator measured: B=3, optimum=3. An XOR-tree over n
    # inputs IS the minimal circuit for parity -- this MUST fail the same slack check
    # that the registered family passes above, or the check has no teeth.
    circuit = build_parity_negative_fixture(4)
    truth_table = evaluate_bitparallel(circuit.netlist, 4)
    bits = [(truth_table >> i) & 1 for i in range(1 << 4)]
    result = exact_synthesize(bits, 4, max_gates=circuit.gate_count, timeout=20.0)
    assert result.proven, f"exact synthesis inconclusive: {result.detail}"
    assert result.optimal_gate_count == circuit.gate_count == 3
    assert circuit.family_id not in {f.family_id for f in all_families()}


def test_parity_negative_fixture_is_never_registered():
    ids = {f.family_id for f in all_families()}
    assert "parity_negative_fixture" not in ids
    assert "parity" not in ids


# ---------------------------------------------------------------------------------------
# gate_count() consistency
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", N_VALUES)
@pytest.mark.parametrize("seed", range(5))
def test_gate_count_is_independent_of_internal_bookkeeping(n, seed):
    rng = random.Random(seed * 7)
    circuit = shared_subterm.sample(n, rng)
    recount = sum(
        1
        for line in circuit.netlist.strip().splitlines()
        if line.strip() and not line.strip().startswith("out")
    )
    assert gate_count(circuit) == recount == circuit.gate_count


def test_circuit_is_frozen_and_carries_no_seed_field():
    rng = random.Random(0)
    circuit = shared_subterm.sample(6, rng)
    with pytest.raises(Exception):
        circuit.gate_count = 999  # type: ignore[misc]
    assert not hasattr(circuit, "seed")
