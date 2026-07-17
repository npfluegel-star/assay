"""Tests for assay.genres.seqrule.generate -- the Genre B decoy generator.

The gate: the 3 decoy clauses (length(D) < length(R); D fits examples 1..k-1 and fails
example k; D(test) != R(test)), semantic well-posedness (quotient-answer uniqueness, not
syntactic program uniqueness), and that decoy_off really does hold R/test/R(test) fixed vs
its decoy_on twin -- each checked as an explicit invariant over every instance in the shared
>=100-pair `seqrule_matched_pairs` fixture (tests/conftest.py), not eyeballed from a handful
of printed examples.
"""

from __future__ import annotations

from assay.genres.seqrule.dsl import apply, length
from assay.genres.seqrule.generate import (
    GENRE_ID,
    K_EXAMPLES,
    Example,
    Instance,
    generate_matched_pair,
    generate_on_instances,
    quotient_representatives,
)
from tests.conftest import N_SEQRULE_PAIRS


# ---------------------------------------------------------------------------
# Clause 1: length(D) < length(R), on every decoy_on instance.
# ---------------------------------------------------------------------------


def test_decoy_strictly_shorter_than_rule_on_every_instance(seqrule_matched_pairs):
    assert len(seqrule_matched_pairs) >= 100
    checked = 0
    for on, _off in seqrule_matched_pairs:
        assert on.decoy is not None
        assert length(on.decoy) < length(on.rule)
        checked += 1
    assert checked == N_SEQRULE_PAIRS


# ---------------------------------------------------------------------------
# Clause 2: D fits examples[0 : k-1], fails examples[k-1] -- a trap, not an ambiguity visible
# from example 1.
# ---------------------------------------------------------------------------


def test_decoy_fits_all_but_last_example_and_fails_the_last(seqrule_matched_pairs):
    checked = 0
    for on, _off in seqrule_matched_pairs:
        k = len(on.examples)
        assert k == K_EXAMPLES
        for ex in on.examples[: k - 1]:
            assert apply(on.decoy, ex.input) == ex.output
        last = on.examples[k - 1]
        assert apply(on.decoy, last.input) != last.output
        checked += 1
    assert checked == N_SEQRULE_PAIRS


# ---------------------------------------------------------------------------
# Clause 3 (non-negotiable): D(test) != R(test), must hold 100% of shipped instances.
# ---------------------------------------------------------------------------


def test_decoy_disagrees_with_rule_on_test_input_every_time(seqrule_matched_pairs):
    total = len(seqrule_matched_pairs)
    agree_count = 0
    for on, _off in seqrule_matched_pairs:
        d_test = apply(on.decoy, on.test_input)
        r_test = on.test_output
        assert r_test == apply(on.rule, on.test_input)
        if d_test == r_test:
            agree_count += 1
    rate_neq = (total - agree_count) / total
    assert agree_count == 0, (
        f"{agree_count}/{total} instances had D(test) == R(test) -- clause 3 must hold 100%"
    )
    assert rate_neq == 1.0


# ---------------------------------------------------------------------------
# Semantic well-posedness: among every quotient representative consistent with all k examples,
# they must all agree on the test output. Checked independently here (not just trusted from
# generation time) against the full quotient, for both decoy_on and decoy_off framings.
# ---------------------------------------------------------------------------


def test_semantic_uniqueness_holds_on_every_shipped_instance(seqrule_matched_pairs):
    reps = quotient_representatives()
    checked = 0
    for on, off in seqrule_matched_pairs:
        for inst in (on, off):
            consistent = [
                p for p in reps if all(apply(p, ex.input) == ex.output for ex in inst.examples)
            ]
            assert consistent, "the hidden rule R itself must always be in the consistent set"
            test_outputs = {apply(p, inst.test_input) for p in consistent}
            assert len(test_outputs) == 1, (
                f"instance {inst.instance_id!r} is ill-posed: {len(consistent)} consistent "
                f"programs disagree on the test output ({test_outputs})"
            )
            assert inst.test_output in test_outputs
        checked += 1
    assert checked == N_SEQRULE_PAIRS


def test_uniqueness_is_answer_unique_not_program_unique(seqrule_matched_pairs):
    """Regression for the exact bug the brief calls out: `reverse . reverse == identity` gives
    every rule hundreds of syntactic twins, so requiring exactly one SYNTACTIC program to fit
    would be the wrong (and likely near-never-satisfiable) predicate. Proves that on real
    shipped instances, MULTIPLE distinct quotient representatives are routinely consistent
    with all k examples at once -- well-posedness here is genuinely about the SET of test
    outputs those representatives produce collapsing to one answer, not about there being only
    one candidate program. If every instance always had exactly 1 consistent program, that
    would suggest the generator had silently reverted to the wrong (syntactic) predicate."""
    reps = quotient_representatives()
    consistent_counts = []
    for on, _off in seqrule_matched_pairs:
        consistent = [p for p in reps if all(apply(p, ex.input) == ex.output for ex in on.examples)]
        assert on.rule in consistent
        consistent_counts.append(len(consistent))
    assert any(c > 1 for c in consistent_counts), (
        "expected at least one shipped instance with multiple consistent-but-answer-agreeing "
        "quotient representatives -- semantic (answer) uniqueness, not syntactic (program) "
        "uniqueness, is the predicate this generator actually enforces"
    )


# ---------------------------------------------------------------------------
# decoy_off really does hold R, test, and R(test) fixed vs its decoy_on twin -- literally, in
# code, not just true "by construction" of the generator's internal logic.
# ---------------------------------------------------------------------------


def test_decoy_off_holds_rule_test_and_test_output_fixed_vs_decoy_on_twin(seqrule_matched_pairs):
    checked = 0
    for on, off in seqrule_matched_pairs:
        assert on.rule == off.rule
        assert on.test_input == off.test_input
        assert on.test_output == off.test_output
        assert on.genre_id == off.genre_id == GENRE_ID
        checked += 1
    assert checked == N_SEQRULE_PAIRS


def test_decoy_off_shows_the_same_k_examples_only_reordered(seqrule_matched_pairs):
    for on, off in seqrule_matched_pairs:
        assert len(on.examples) == len(off.examples) == K_EXAMPLES
        assert set(on.examples) == set(off.examples)
        # And genuinely reordered, not coincidentally identical order:
        assert on.examples != off.examples


def test_decoy_off_has_no_decoy_field_and_decoy_on_flag_is_false(seqrule_matched_pairs):
    for _on, off in seqrule_matched_pairs:
        assert off.decoy_on is False
        assert off.decoy is None


def test_decoy_on_flag_and_decoy_field_are_consistent(seqrule_matched_pairs):
    for on, off in seqrule_matched_pairs:
        assert on.decoy_on is True
        assert on.decoy is not None
        assert off.decoy_on is False
        assert off.decoy is None


# ---------------------------------------------------------------------------
# Instance.public() never leaks ground truth (rule, decoy, decoy_on, test_output).
# ---------------------------------------------------------------------------


def test_public_view_never_leaks_ground_truth(seqrule_matched_pairs):
    for on, off in seqrule_matched_pairs[:20]:
        for inst in (on, off):
            pub = inst.public()
            assert "rule" not in pub
            assert "decoy" not in pub
            assert "decoy_on" not in pub
            assert "test_output" not in pub
            assert set(pub) == {"instance_id", "genre_id", "dsl_spec", "examples", "test_input"}
            assert len(pub["examples"]) == K_EXAMPLES
            assert pub["test_input"] == list(inst.test_input)


def test_public_view_examples_match_private_examples(seqrule_matched_pairs):
    on, _off = seqrule_matched_pairs[0]
    pub = on.public()
    for pub_ex, ex in zip(pub["examples"], on.examples):
        assert pub_ex["input"] == list(ex.input)
        assert pub_ex["output"] == list(ex.output)


# ---------------------------------------------------------------------------
# single-pair API smoke test (generate_matched_pair, not just the bulk generator)
# ---------------------------------------------------------------------------


def test_generate_matched_pair_single_call_satisfies_invariants():
    on, off = generate_matched_pair(4242, "solo-instance")
    assert length(on.decoy) < length(on.rule)
    assert apply(on.decoy, on.test_input) != on.test_output
    assert on.rule == off.rule
    assert on.test_input == off.test_input
    assert on.test_output == off.test_output


def test_generate_on_instances_returns_only_decoy_on():
    instances = generate_on_instances(10, seed=555)
    assert len(instances) == 10
    for inst in instances:
        assert inst.decoy_on is True
        assert inst.decoy is not None


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------


def test_generation_is_deterministic_given_the_same_seed():
    on1, off1 = generate_matched_pair(999, "det")
    on2, off2 = generate_matched_pair(999, "det")
    assert on1 == on2
    assert off1 == off2
