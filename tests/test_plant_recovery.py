"""assay/analysis/plant_recovery.py: the attack battery shared_subterm must survive, plus
POSITIVE fixtures proving each attack has real teeth (the same dual-guard pattern
tests/test_no_hardness_assertion.py uses -- a check that never fires on anything is not a
check). Every attack here is exercised against a hand-built structure it is KNOWN to break
(a real symmetric function, a real mux tree) before it is trusted against shared_subterm.
"""

from __future__ import annotations

import random

import pytest

from assay.analysis.plant_recovery import (
    RECOVERY_THRESHOLD,
    BatteryResult,
    PlantRecoveryError,
    anf_naive_gate_count,
    anf_transform,
    assert_family_survives,
    cofactor_ranking,
    cofactor_recovers_shared_base,
    run_attack_battery,
    swap_invariance_attack,
    swap_invariant_pairs,
)
from assay.genres.planted.families import build_parity_negative_fixture, shared_subterm
from assay.verify import evaluate_bitparallel


# ---------------------------------------------------------------------------------------
# positive fixtures: each attack must fire on a structure it is designed to break
# ---------------------------------------------------------------------------------------


def test_swap_invariance_attack_fully_recovers_parity():
    # parity (an XOR-tree) is symmetric in ALL its inputs -- every pair must be invariant.
    circuit = build_parity_negative_fixture(4)
    tt = evaluate_bitparallel(circuit.netlist, 4)
    result = swap_invariance_attack(tt, 4)
    assert result["recovery_rate"] == 1.0
    assert len(result["invariant_pairs"]) == 4 * 3 // 2


def test_swap_invariance_attack_recovers_a_partial_hidden_symmetric_subset():
    # f(x0..x3) = majority(x0,x1,x2) XOR x3 -- symmetric in {x0,x1,x2} only. The attack
    # must find exactly that block invariant and nothing involving x3.
    netlist = (
        "g0 = AND x0 x1\n"
        "g1 = AND x0 x2\n"
        "g2 = AND x1 x2\n"
        "g3 = OR g0 g1\n"
        "g4 = OR g3 g2\n"
        "g5 = XOR g4 x3\n"
        "out = g5\n"
    )
    tt = evaluate_bitparallel(netlist, 4)
    pairs = swap_invariant_pairs(tt, 4)
    assert set(pairs) == {(0, 1), (0, 2), (1, 2)}


def test_anf_transform_exactly_recovers_known_monomials():
    tt_and = evaluate_bitparallel("g0 = AND x0 x1\nout = g0\n", 2)
    assert anf_transform(tt_and, 2) == [0, 0, 0, 1]  # monomial {x0,x1} only

    tt_xor = evaluate_bitparallel("g0 = XOR x0 x1\nout = g0\n", 2)
    assert anf_transform(tt_xor, 2) == [0, 1, 1, 0]  # monomials {x0} and {x1}

    tt_const1 = evaluate_bitparallel("out = 1\n", 2)
    assert anf_transform(tt_const1, 2) == [1, 0, 0, 0]  # constant term only


def test_anf_naive_gate_count_matches_hand_derivation():
    # f = (x0 AND x1 AND x2) XOR (x0 AND x1 AND x3): ANF recovers exactly these two
    # 3-literal monomials. Naive compilation: 2 gates per monomial (3 literals -> 2 AND
    # gates) + 1 XOR to combine = 5 gates, with NO credit for the shared (x0 AND x1).
    netlist = (
        "g0 = AND x0 x1\n"
        "g1 = AND g0 x2\n"
        "g2 = AND x0 x1\n"
        "g3 = AND g2 x3\n"
        "g4 = XOR g1 g3\n"
        "out = g4\n"
    )
    tt = evaluate_bitparallel(netlist, 4)
    assert anf_naive_gate_count(tt, 4) == 5


def test_cofactor_ranking_recovers_selector_variables_in_a_real_mux_tree():
    # 2-selector, 4-leaf mux tree (x0,x1 = selectors; x2..x5 = data). Selectors must rank
    # strictly above every data leaf -- this is the exact attack that broke the earlier
    # mux_tree family.
    lines = [
        "g0 = NOT x0",
        "g1 = AND x0 x2",
        "g2 = AND g0 x3",
        "g3 = OR g1 g2",
        "g4 = AND x0 x4",
        "g5 = AND g0 x5",
        "g6 = OR g4 g5",
        "g7 = NOT x1",
        "g8 = AND x1 g3",
        "g9 = AND g7 g6",
        "g10 = OR g8 g9",
        "out = g10",
    ]
    tt = evaluate_bitparallel("\n".join(lines) + "\n", 6)
    ranking = cofactor_ranking(tt, 6)
    scores = dict(ranking)
    assert min(scores[0], scores[1]) > max(scores[2], scores[3], scores[4], scores[5])


# ---------------------------------------------------------------------------------------
# ANF is a mathematical certainty, not a probabilistic attack -- confirm it always
# recovers the exact monomial set from shared_subterm too (that is EXPECTED and fine;
# what matters is it does not also recover the sharing -- see the margin-rate test below)
# ---------------------------------------------------------------------------------------


def test_anf_always_reconstructs_a_function_equal_to_the_original():
    rng = random.Random(3)
    for _ in range(10):
        circuit = shared_subterm.sample(6, rng)
        tt = evaluate_bitparallel(circuit.netlist, 6)
        coeffs = anf_transform(tt, 6)
        # re-derive the truth table from the ANF coefficients directly (inverse Moebius
        # transform is its own inverse over GF(2)) and confirm it's byte-identical
        reconstructed = list(coeffs)
        for i in range(6):
            bit = 1 << i
            for mask in range(1 << 6):
                if mask & bit:
                    reconstructed[mask] ^= reconstructed[mask ^ bit]
        recon_tt = sum(b << i for i, b in enumerate(reconstructed))
        assert recon_tt == tt


# ---------------------------------------------------------------------------------------
# shared_subterm against the real battery -- REAL measured numbers, not hoped-for ones
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", (6, 7))
def test_shared_subterm_survives_the_attack_battery(n):
    # num_samples=150: the per-instance recovery signals are noisy binomial draws around
    # a true rate comfortably under threshold (measured mean ~0.15/0.40/0.30 for
    # swap/anf/cofactor respectively across many independent 40-sample batches) -- a
    # smaller batch occasionally spikes above 0.5 by sampling noise alone even though the
    # family survives on average; 150 keeps that noise well under the safety margin to
    # threshold rather than papering over it by picking a lucky seed.
    rng = random.Random(4242 + n)
    result = assert_family_survives(shared_subterm, n, rng, num_samples=150)
    assert isinstance(result, BatteryResult)
    assert result.swap_invariance_recovery_rate <= RECOVERY_THRESHOLD
    assert result.anf_recovers_margin_rate <= RECOVERY_THRESHOLD
    assert result.cofactor_recovers_shared_base_rate <= RECOVERY_THRESHOLD
    assert result.n_samples == 150
    assert len(result.margins) == 150


def test_battery_result_survives_respects_threshold():
    result = BatteryResult(
        n_samples=10,
        swap_invariance_recovery_rate=0.6,
        anf_recovers_margin_rate=0.1,
        cofactor_recovers_shared_base_rate=0.1,
    )
    assert result.survives(threshold=0.5) is False
    assert result.survives(threshold=0.7) is True


def test_assert_family_survives_raises_on_a_family_that_fails():
    # a fake "family" whose sample() always returns the fully-symmetric parity fixture --
    # swap-invariance must catch it at recovery_rate=1.0 and assert_family_survives must
    # raise, proving the gate has teeth exactly the way test_no_hardness_assertion.py's
    # critic-repro test proves assay.claim's guard has teeth.
    class _AlwaysParity:
        family_id = "always_parity_negative_fixture"

        def sample(self, n, rng):
            return build_parity_negative_fixture(n)

        def hint(self, circuit):
            return "f is symmetric in all of its inputs"

    with pytest.raises(PlantRecoveryError):
        assert_family_survives(_AlwaysParity(), 4, random.Random(0), num_samples=5)


def test_cofactor_recovers_shared_base_against_ground_truth():
    rng = random.Random(9)
    hits = 0
    trials = 30
    for _ in range(trials):
        circuit = shared_subterm.sample(6, rng)
        tt = evaluate_bitparallel(circuit.netlist, 6)
        if cofactor_recovers_shared_base(circuit, tt, 6):
            hits += 1
    rate = hits / trials
    assert rate <= RECOVERY_THRESHOLD
