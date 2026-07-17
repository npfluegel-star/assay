"""The attack battery a plant family must survive before it is allowed to ship.

This module exists because "we hope the plant is invisible" is not a claim assay can make --
it has to be tested, the same way assay/claim.py's hardness-assertion guard is tested rather
than asserted (tests/test_no_hardness_assertion.py). A prior version of Genre A shipped three
FUNCTION-level plant families (a symmetric core under a hidden permutation, a multiplexer
tree, an XOR-of-ANDs) that were falsified by running exactly the attacks below: pairwise
swap-invariance testing recovers a hidden-symmetric subset in microseconds; the Shannon-
cofactor ranking recovers a mux tree's selector variables; the ANF/Moebius transform is an
EXACT, invertible, O(n*2^n) map from a truth table to its XOR-of-AND-monomial representation.
All three were table invariants -- extractable by computation, not search, which means there
was nothing left to "solve." That is kill condition K8.

Genre A's current family (assay/genres/planted/families.py's `shared_subterm`) moves the
misdirection channel to CIRCUIT-level factoring: the ANF attack below still recovers the
monomials exactly (that is a mathematical certainty for any Boolean function, not something
this family can prevent, and this module says so honestly) -- what it must NOT recover is
which sub-products those monomials share, because gate count is a function of the truth
table PLUS a search over shared subexpressions, and no table-only invariant sees factoring.

Every attack here is CHEAP (polynomial in n * 2^n, no SAT solving) and reused-not-invented
where the repo already has the primitive: swap-invariance and cofactor-ranking both read the
2^n-bit truth table directly (the same int encoding assay/verify.py uses -- bit i is the
output at assignment i, never a string); the ANF transform is a textbook fast Moebius/zeta
transform over GF(2)^n.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from assay.genres.planted.families import (
    Circuit,
    Family,
    MIN_MARGIN,
    PlantExhausted,
    sample_meeting_margin,
)

# Threshold below which a family is judged to have survived a given attack: if an attack's
# measured recovery_rate exceeds this on a real sample, the family is leaking that channel
# and must not ship. Matches the coordinator's explicit bound.
RECOVERY_THRESHOLD = 0.5


class PlantRecoveryError(RuntimeError):
    """Raised by assert_family_survives when a family fails the attack battery. Fail
    closed: a family that cannot be proven to survive is not registered/shipped, the
    same posture assay/claim.py takes on a detected hardness assertion."""


# ---------------------------------------------------------------------------------------
# Attack 1: pairwise swap-invariance -- recovers hidden SYMMETRIC structure
# ---------------------------------------------------------------------------------------


def swap_invariant_pairs(truth_table: int, n: int) -> list[tuple[int, int]]:
    """Every unordered pair (i, j) such that f is provably invariant under swapping
    inputs i and j across ALL 2^n assignments -- the exact attack that broke the earlier
    symmetric_core family (a hidden-symmetric subset shows up as a fully swap-invariant
    block in microseconds, no search). O(n^2 * 2^n); n<=7 here, trivially fast."""
    total = 1 << n
    invariant: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            ok = True
            for row in range(total):
                if ((row >> i) & 1) == ((row >> j) & 1):
                    continue  # swapping equal bits is a no-op on this row
                swapped = row ^ (1 << i) ^ (1 << j)
                if ((truth_table >> row) & 1) != ((truth_table >> swapped) & 1):
                    ok = False
                    break
            if ok:
                invariant.append((i, j))
    return invariant


def swap_invariance_attack(truth_table: int, n: int) -> dict:
    """recovery_rate = fraction of all C(n,2) variable pairs found swap-invariant. A
    fully-symmetric function scores 1.0 (every pair invariant); a function with no
    symmetric structure at all scores close to 0."""
    pairs = swap_invariant_pairs(truth_table, n)
    total_pairs = n * (n - 1) // 2
    rate = len(pairs) / total_pairs if total_pairs else 0.0
    return {"invariant_pairs": pairs, "recovery_rate": rate}


# ---------------------------------------------------------------------------------------
# Attack 2: ANF / Moebius transform -- recovers the EXACT monomial set (always)
# ---------------------------------------------------------------------------------------


def anf_transform(truth_table: int, n: int) -> list[int]:
    """The Boolean function's Zhegalkin/ANF (algebraic normal form) coefficients, as a
    list of 2^n bits: coeffs[mask] == 1 iff the monomial product(x_j for j where mask
    has bit j set) appears in f's unique XOR-of-AND-of-POSITIVE-literals representation.
    Standard fast Moebius/zeta transform over GF(2)^n (a butterfly network, same shape
    as a fast Walsh-Hadamard transform but XOR-additive) -- O(n * 2^n), exact, and
    THIS ATTACK ALWAYS SUCCEEDS: ANF is the canonical, unique representation of any
    Boolean function, so recovering it is not a probabilistic "maybe" the way the other
    two attacks are. What it recovers is WHICH monomials, never HOW to share sub-
    products across them (see anf_naive_gate_count)."""
    total = 1 << n
    coeffs = [(truth_table >> i) & 1 for i in range(total)]
    for i in range(n):
        bit = 1 << i
        for mask in range(total):
            if mask & bit:
                coeffs[mask] ^= coeffs[mask ^ bit]
    return coeffs


def anf_naive_gate_count(truth_table: int, n: int) -> int:
    """The gate count a solver gets by taking the ANF's monomial set at face value and
    compiling it with ZERO common-subexpression elimination -- i.e. exactly the same
    "naive compilation" discipline families.py's SharedSubtermFamily.sample uses for its
    own published bound B, applied to whatever monomials the ANF attack recovered. Every
    monomial of popcount k costs (k-1) AND gates (0 if k<=1); a constant-1 monomial
    (mask=0) costs 0 gates; the terms are then XOR-reduced (len(terms)-1 gates). This
    is the number a solver reaches from function-level knowledge ALONE, with no insight
    into which sub-products (if any) could be shared."""
    coeffs = anf_transform(truth_table, n)
    terms = [mask for mask, c in enumerate(coeffs) if c]
    if not terms:
        return 0
    gate_total = sum(max(bin(mask).count("1") - 1, 0) for mask in terms)
    if len(terms) > 1:
        gate_total += len(terms) - 1
    return gate_total


# ---------------------------------------------------------------------------------------
# Attack 3: Shannon-cofactor ranking -- recovers SELECTOR-like variables (mux structure)
# ---------------------------------------------------------------------------------------


def cofactor_ranking(truth_table: int, n: int) -> list[tuple[int, int]]:
    """Rank each input variable by the Hamming distance between its two Shannon
    cofactors f|x_i=0 and f|x_i=1 -- the classical variable-ordering heuristic (used to
    pick a good BDD/decision-tree variable order) that broke the earlier mux_tree
    family: a mux tree's selector variables have maximally-divergent cofactors (flipping
    a selector switches between two very different sub-functions), so they sort straight
    to the top. Returns [(var_index, distance), ...] sorted by distance, descending.
    O(n * 2^n)."""
    total = 1 << n
    scores = []
    for i in range(n):
        dist = 0
        for row in range(total):
            if (row >> i) & 1:
                continue
            row1 = row | (1 << i)
            if ((truth_table >> row) & 1) != ((truth_table >> row1) & 1):
                dist += 1
        scores.append((i, dist))
    scores.sort(key=lambda t: -t[1])
    return scores


def cofactor_recovers_shared_base(circuit: Circuit, truth_table: int, n: int) -> bool:
    """Score cofactor-ranking's usefulness against the ACTUAL ground truth this
    generator planted (circuit.meta, never shown to a solver): does the top-2-ranked
    pair of variables by cofactor distance exactly match the family's most-reused
    shared base? If an attacker's variable-ranking heuristic reliably points straight
    at the shared sub-product's variables, that is a real leak; if the top-ranked pair
    is unrelated to the planted base, the attack found nothing useful here."""
    bases = circuit.meta.get("bases") or ()
    monomials = circuit.meta.get("monomials") or ()
    if not bases:
        return False
    # the most-reused base (by how many monomials extend it) is the one worth attacking
    reuse_counts = {b: 0 for b in bases}
    for mono in monomials:
        for b in bases:
            if set(b).issubset(mono):
                reuse_counts[b] += 1
    primary_base = max(reuse_counts, key=reuse_counts.get)
    ranking = cofactor_ranking(truth_table, n)
    top2 = frozenset(v for v, _ in ranking[:2])
    return top2 == frozenset(primary_base)


# ---------------------------------------------------------------------------------------
# battery: sample many instances, measure real recovery rates, decide pass/fail
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BatteryResult:
    n_samples: int
    swap_invariance_recovery_rate: float
    anf_recovers_margin_rate: float
    cofactor_recovers_shared_base_rate: float
    margins: list[int] = field(default_factory=list)
    anf_naive_gate_counts: list[int] = field(default_factory=list)
    bounds: list[int] = field(default_factory=list)

    def survives(self, threshold: float = RECOVERY_THRESHOLD) -> bool:
        return (
            self.swap_invariance_recovery_rate <= threshold
            and self.anf_recovers_margin_rate <= threshold
            and self.cofactor_recovers_shared_base_rate <= threshold
        )


def run_attack_battery(
    family: Family, n: int, rng: random.Random, num_samples: int = 50, min_margin: int = MIN_MARGIN
) -> BatteryResult:
    """Sample `num_samples` circuits from `family` at width n and run all three attacks
    against each, reporting REAL measured recovery rates -- not a claim, a count.

    Samples via `sample_meeting_margin`, the SAME margin-proof filtering `plant()` uses to
    decide what actually ships -- not the raw, unfiltered `family.sample()`. A low-margin
    or degenerate-constant draw never ships (plant() rejects and resamples it), so grading
    an attack against it would be grading a population no solver ever sees; the battery
    must attack exactly what ships, or its recovery_rate numbers overstate the family's
    real exposure (a genuinely low-margin instance is trivially "recoverable" by any naive
    reconstruction simply because there's nothing to hide yet).

    anf_recovers_margin_rate: fraction of samples where the ANF attack's naive
    reconstruction (anf_naive_gate_count) is AT MOST as large as the achievable
    CSE-optimized circuit families.py's cse_optimize actually found -- i.e. the attacker,
    armed with perfect function-level knowledge and nothing else, reached (or beat) the
    generator's own best-known circuit. This is the metric that actually matters: it is
    not enough for ANF to "differ" from B, it must fail to reach the achievable optimum-
    adjacent bound for the family to be judged safe.
    """
    swap_rates = []
    anf_recovers = 0
    cofactor_recovers = 0
    margins = []
    anf_counts = []
    bounds = []

    for _ in range(num_samples):
        circuit, truth_table, _cse_netlist, cse_count, margin = sample_meeting_margin(
            family, n, rng, min_margin=min_margin
        )
        margins.append(margin)
        bounds.append(circuit.gate_count)

        swap = swap_invariance_attack(truth_table, n)
        swap_rates.append(swap["recovery_rate"])

        anf_count = anf_naive_gate_count(truth_table, n)
        anf_counts.append(anf_count)
        if anf_count <= cse_count:
            anf_recovers += 1

        if cofactor_recovers_shared_base(circuit, truth_table, n):
            cofactor_recovers += 1

    return BatteryResult(
        n_samples=num_samples,
        swap_invariance_recovery_rate=sum(swap_rates) / num_samples if num_samples else 0.0,
        anf_recovers_margin_rate=anf_recovers / num_samples if num_samples else 0.0,
        cofactor_recovers_shared_base_rate=cofactor_recovers / num_samples if num_samples else 0.0,
        margins=margins,
        anf_naive_gate_counts=anf_counts,
        bounds=bounds,
    )


def assert_family_survives(
    family: Family, n: int, rng: random.Random, num_samples: int = 50, threshold: float = RECOVERY_THRESHOLD
) -> BatteryResult:
    """Run the battery and raise PlantRecoveryError (fail closed) if any measured
    recovery_rate exceeds `threshold`. Returns the BatteryResult on success so a caller
    can still inspect/report the real numbers.

    A family that cannot even produce margin>=MIN_MARGIN instances (sample_meeting_margin
    raises PlantExhausted, e.g. a family that -- like parity -- has no exploitable slack
    at all) is caught here and re-raised as PlantRecoveryError too: "cannot prove any
    margin exists" and "the margin it has is trivially recoverable" are both instances of
    the same verdict -- this family does not ship -- and a caller of assert_family_survives
    should only ever have to catch one exception type to learn that.
    """
    try:
        result = run_attack_battery(family, n, rng, num_samples=num_samples)
    except PlantExhausted as e:
        raise PlantRecoveryError(
            f"family {family.family_id!r} at n={n} never proved margin>=MIN_MARGIN in the "
            f"attack battery's sampling budget -- cannot even reach the attack stage: {e}"
        ) from e
    if not result.survives(threshold):
        raise PlantRecoveryError(
            f"family {family.family_id!r} at n={n} failed the attack battery: "
            f"swap_invariance_recovery_rate={result.swap_invariance_recovery_rate:.3f}, "
            f"anf_recovers_margin_rate={result.anf_recovers_margin_rate:.3f}, "
            f"cofactor_recovers_shared_base_rate={result.cofactor_recovers_shared_base_rate:.3f} "
            f"(threshold={threshold})"
        )
    return result
