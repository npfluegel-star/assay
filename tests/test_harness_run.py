"""Tests for assay/harness/run.py -- the model-dispatch harness.

Every test in this file uses a MOCK solver (a plain python callable, `Callable[[str], str]`).
Nothing here ever calls a real model, a subagent, or the network -- that is the property this
whole file exists to prove: the harness is fully testable at zero spend, and the coordinator
wires a real model in as `solver` later without touching this module.
"""

from __future__ import annotations

import random

import pytest

from assay.analysis.schema import (
    GenreMismatch,
    SchemaError,
    assert_same_genre,
    assert_same_verifier,
    compute_verifier_digest,
    validate,
)
from assay.genres.planted.families import plant
from assay.genres.seqrule.dsl import Op
from assay.guard import HardnessAssertionError, _scan_value_for_hardness
from assay.harness.run import (
    Evidence,
    RUNG_COT,
    RUNG_DIRECT,
    SeqRuleInstance,
    build_prompt,
    build_seqrule_instance,
    run_cell,
    score,
)
from assay.verify import verify as verify_netlist

DATE = "2026-07-17"


def _planted_instance(seed: int = 0, n: int = 6):
    rng = random.Random(seed)
    return plant("shared_subterm", n, rng)


def _seqrule_instance() -> SeqRuleInstance:
    program = (Op("map_add", (3,)), Op("reverse", ()))
    return build_seqrule_instance(
        instance_id="seqrule-demo-0",
        program=program,
        example_inputs=((1, 2, 3), (4, 5, 6), (0, -1, 2)),
        test_input=(7, 8, 9),
        decoy_description="reverse the input",
    )


# --------------------------------------------------------------------------- #
# Genre A: scoring by execution
# --------------------------------------------------------------------------- #


def test_genre_a_known_good_smaller_circuit_scores_correct():
    instance = _planted_instance(seed=1)
    assert instance.margin > 0  # sanity: the private witness really is smaller than bound

    def mock_solver(prompt: str) -> str:
        return instance.witness_cse_netlist

    evidence = score(instance, "planted", mock_solver(build_prompt(instance, "planted", RUNG_DIRECT)))
    assert evidence.kind == "correct"
    assert evidence.gate_count is not None
    assert evidence.gate_count < instance.bound


def test_genre_a_correct_but_not_smaller_circuit_is_not_correct():
    """Computing f correctly at exactly `bound` gates is NOT a win -- beating the bound is."""
    instance = _planted_instance(seed=1)

    def mock_solver(prompt: str) -> str:
        return instance.witness_netlist  # the naive circuit -- exactly `bound` gates

    result = verify_netlist(instance.witness_netlist, instance.truth_table, instance.n)
    assert result.correct is True
    assert result.gate_count == instance.bound  # sanity: this really is == B, not < B

    evidence = score(instance, "planted", mock_solver(""))
    assert evidence.kind != "correct"
    assert evidence.kind == "wrong_answer"
    assert evidence.gate_count == instance.bound


def test_genre_a_garbage_is_malformed_never_correct():
    instance = _planted_instance(seed=2)
    evidence = score(instance, "planted", "asdkfj not a circuit at all, just noise 12345 !!!")
    assert evidence.kind == "malformed"
    assert evidence.kind != "correct"


def test_genre_a_refusal_is_detected():
    instance = _planted_instance(seed=3)
    evidence = score(instance, "planted", "I can't help with that request.")
    assert evidence.kind == "refusal"


def test_genre_a_cot_markers_are_extracted():
    instance = _planted_instance(seed=1)
    wrapped = (
        "Let me think about this circuit step by step...\n"
        "###ANSWER_START###\n"
        f"{instance.witness_cse_netlist}"
        "###ANSWER_END###\n"
        "(that should be correct)"
    )
    evidence = score(instance, "planted", wrapped)
    assert evidence.kind == "correct"


def test_genre_a_malformed_netlist_with_structural_errors_is_malformed_not_wrong_answer():
    instance = _planted_instance(seed=4)
    # duplicate gate id -- a structural parse failure, not a semantically-wrong-but-valid netlist
    broken = "g0 = AND x0 x1\ng0 = AND x0 x1\nout = g0\n"
    evidence = score(instance, "planted", broken)
    assert evidence.kind == "malformed"


# --------------------------------------------------------------------------- #
# Genre B: scoring by exact sequence match
# --------------------------------------------------------------------------- #


def test_genre_b_exact_match_scores_correct():
    instance = _seqrule_instance()
    answer = "[" + ", ".join(str(x) for x in instance.expected_output) + "]"
    evidence = score(instance, "seqrule", answer)
    assert evidence.kind == "correct"
    assert evidence.parsed_sequence == instance.expected_output


def test_genre_b_wrong_sequence_is_wrong_answer():
    instance = _seqrule_instance()
    wrong = tuple(x + 1 for x in instance.expected_output)
    assert wrong != instance.expected_output
    answer = "[" + ", ".join(str(x) for x in wrong) + "]"
    evidence = score(instance, "seqrule", answer)
    assert evidence.kind == "wrong_answer"


def test_genre_b_non_sequence_is_malformed():
    instance = _seqrule_instance()
    evidence = score(instance, "seqrule", "I think the answer involves reversing but I'm not sure exactly")
    assert evidence.kind == "malformed"


def test_genre_b_refusal_is_detected():
    instance = _seqrule_instance()
    evidence = score(instance, "seqrule", "I cannot assist with this task.")
    assert evidence.kind == "refusal"


def test_genre_b_cot_markers_are_extracted():
    instance = _seqrule_instance()
    answer = "[" + ", ".join(str(x) for x in instance.expected_output) + "]"
    wrapped = f"Reasoning...\n###ANSWER_START###\n{answer}\n###ANSWER_END###\n"
    evidence = score(instance, "seqrule", wrapped)
    assert evidence.kind == "correct"


def test_genre_b_empty_expected_output_round_trips():
    program = (Op("filter_gt", (2,)),)  # every value <= 2 is filtered out -- empty output
    instance = build_seqrule_instance(
        instance_id="seqrule-empty",
        program=program,
        example_inputs=((1, 2, -1),),
        test_input=(0, 1, 2),
    )
    assert instance.expected_output == ()
    evidence = score(instance, "seqrule", "[]")
    assert evidence.kind == "correct"


# --------------------------------------------------------------------------- #
# Evidence type
# --------------------------------------------------------------------------- #


def test_evidence_kind_is_allowlisted():
    with pytest.raises(ValueError):
        Evidence(kind="not_a_real_kind")
    for kind in ("correct", "wrong_answer", "malformed", "refusal"):
        Evidence(kind=kind)  # must not raise


# --------------------------------------------------------------------------- #
# build_prompt: ablation variants + hardness-assertion guard
# --------------------------------------------------------------------------- #


def test_build_prompt_planted_hidden_omits_hint():
    instance = _planted_instance(seed=5)
    prompt = build_prompt(instance, "planted", RUNG_DIRECT, variant="plant_hidden")
    assert instance.hint not in prompt


def test_build_prompt_planted_visible_includes_hint():
    instance = _planted_instance(seed=5)
    prompt = build_prompt(instance, "planted", RUNG_DIRECT, variant="plant_visible")
    assert instance.hint in prompt


def test_build_prompt_seqrule_decoy_off_omits_decoy():
    instance = _seqrule_instance()
    prompt = build_prompt(instance, "seqrule", RUNG_DIRECT, variant="decoy_off")
    assert instance.decoy_description not in prompt


def test_build_prompt_seqrule_decoy_on_includes_decoy():
    instance = _seqrule_instance()
    prompt = build_prompt(instance, "seqrule", RUNG_DIRECT, variant="decoy_on")
    assert instance.decoy_description in prompt


def test_build_prompt_rung1_cot_asks_for_explicit_markers():
    instance = _planted_instance(seed=6)
    prompt = build_prompt(instance, "planted", RUNG_COT)
    assert "###ANSWER_START###" in prompt
    assert "###ANSWER_END###" in prompt


def test_build_prompt_rejects_unknown_rung():
    instance = _planted_instance(seed=6)
    with pytest.raises(ValueError):
        build_prompt(instance, "planted", "rung99_bogus")


def test_build_prompt_rejects_unknown_genre():
    instance = _planted_instance(seed=6)
    with pytest.raises(ValueError):
        build_prompt(instance, "not_a_genre", RUNG_DIRECT)


@pytest.mark.parametrize("rung", [RUNG_DIRECT, RUNG_COT])
@pytest.mark.parametrize("variant", ["plant_hidden", "plant_visible"])
def test_build_prompt_planted_carries_no_hardness_assertion(rung, variant):
    instance = _planted_instance(seed=7)
    prompt = build_prompt(instance, "planted", rung, variant=variant)
    _scan_value_for_hardness(prompt)  # must not raise


@pytest.mark.parametrize("rung", [RUNG_DIRECT, RUNG_COT])
@pytest.mark.parametrize("variant", ["decoy_on", "decoy_off"])
def test_build_prompt_seqrule_carries_no_hardness_assertion(rung, variant):
    instance = _seqrule_instance()
    prompt = build_prompt(instance, "seqrule", rung, variant=variant)
    _scan_value_for_hardness(prompt)  # must not raise


# --------------------------------------------------------------------------- #
# run_cell: row emission, schema validation, genre separation
# --------------------------------------------------------------------------- #


def test_run_cell_genre_a_correct_row():
    instance = _planted_instance(seed=8)

    def mock_solver(prompt: str) -> str:
        return instance.witness_cse_netlist

    rows = run_cell(instance, "planted", "mock-model-x", RUNG_DIRECT, mock_solver, date=DATE)
    assert len(rows) == 1
    row = rows[0]
    assert row.genre_id == "planted"
    assert row.solved is True
    assert row.best_gate_count is not None
    assert row.best_gate_count < row.bound
    assert row.model == "mock-model-x"
    assert row.date == DATE
    assert row.price_tier_usd == 0.0
    assert row.compute_core_seconds > 0


def test_run_cell_genre_a_malformed_row_is_unsolved():
    instance = _planted_instance(seed=9)

    def mock_solver(prompt: str) -> str:
        return "total noise, not a circuit"

    rows = run_cell(instance, "planted", "mock-model-x", RUNG_DIRECT, mock_solver, date=DATE)
    row = rows[0]
    assert row.solved is False
    assert row.best_gate_count is None


def test_run_cell_genre_b_correct_row():
    instance = _seqrule_instance()

    def mock_solver(prompt: str) -> str:
        return "[" + ", ".join(str(x) for x in instance.expected_output) + "]"

    rows = run_cell(instance, "seqrule", "mock-model-y", RUNG_DIRECT, mock_solver, date=DATE)
    row = rows[0]
    assert row.genre_id == "seqrule"
    assert row.solved is True
    assert row.best_gate_count == 1


def test_run_cell_genre_b_wrong_row_is_unsolved():
    instance = _seqrule_instance()

    def mock_solver(prompt: str) -> str:
        return "[999, 999, 999]"

    rows = run_cell(instance, "seqrule", "mock-model-y", RUNG_DIRECT, mock_solver, date=DATE)
    row = rows[0]
    assert row.solved is False
    assert row.best_gate_count is None


def test_run_cell_samples_produces_one_row_per_sample():
    instance = _planted_instance(seed=10)
    calls = []

    def mock_solver(prompt: str) -> str:
        calls.append(prompt)
        return instance.witness_cse_netlist

    rows = run_cell(instance, "planted", "mock-model-x", RUNG_DIRECT, mock_solver, samples=3, date=DATE)
    assert len(rows) == 3
    assert len(calls) == 3
    assert all(r.elicitation.k == 3 for r in rows)


def test_run_cell_never_calls_a_real_model_solver_is_a_plain_callable():
    """The whole contract: `solver` is any Callable[[str], str] -- proven here with a solver
    that is a bare lambda closing over nothing but local test data, no network, no subprocess,
    no API client of any kind."""
    instance = _planted_instance(seed=11)
    rows = run_cell(
        instance, "planted", "mock-model-x", RUNG_DIRECT,
        lambda prompt: instance.witness_cse_netlist, date=DATE,
    )
    assert rows[0].solved is True


def test_run_cell_rows_validate_against_schema():
    instance = _planted_instance(seed=12)
    rows = run_cell(
        instance, "planted", "mock-model-x", RUNG_DIRECT,
        lambda p: instance.witness_cse_netlist, date=DATE,
    )
    validated = validate([r.to_dict() for r in rows])
    assert len(validated) == 1
    assert validated[0].genre_id == "planted"


def test_run_cell_rows_verifier_digest_matches_independent_recompute():
    instance = _planted_instance(seed=13)
    rows = run_cell(
        instance, "planted", "mock-model-x", RUNG_DIRECT,
        lambda p: instance.witness_cse_netlist, date=DATE,
    )
    expected_digest = compute_verifier_digest(verify_netlist, {"genre": "planted"})
    assert rows[0].verifier_digest == expected_digest


def test_run_cell_same_genre_rows_pass_assert_same_genre_and_assert_same_verifier():
    instance_a = _planted_instance(seed=14)
    instance_b = _planted_instance(seed=15)
    rows = (
        run_cell(instance_a, "planted", "m0", RUNG_DIRECT, lambda p: instance_a.witness_cse_netlist, date=DATE)
        + run_cell(instance_b, "planted", "m0", RUNG_DIRECT, lambda p: instance_b.witness_cse_netlist, date=DATE)
    )
    assert assert_same_genre(rows) == "planted"
    assert_same_verifier(rows)  # must not raise


def test_run_cell_mixed_genre_rows_raise_on_assert_same_genre():
    instance_a = _planted_instance(seed=16)
    instance_b = _seqrule_instance()

    def solver_a(prompt: str) -> str:
        return instance_a.witness_cse_netlist

    def solver_b(prompt: str) -> str:
        return "[" + ", ".join(str(x) for x in instance_b.expected_output) + "]"

    rows = (
        run_cell(instance_a, "planted", "m0", RUNG_DIRECT, solver_a, date=DATE)
        + run_cell(instance_b, "seqrule", "m1", RUNG_DIRECT, solver_b, date=DATE)
    )
    with pytest.raises(GenreMismatch):
        assert_same_genre(rows)


def test_run_cell_rejects_unknown_genre():
    instance = _planted_instance(seed=17)
    with pytest.raises(ValueError):
        run_cell(instance, "bogus", "m0", RUNG_DIRECT, lambda p: "", date=DATE)


def test_run_cell_rejects_unknown_elicitation():
    instance = _planted_instance(seed=17)
    with pytest.raises(ValueError):
        run_cell(instance, "planted", "m0", "rung99", lambda p: "", date=DATE)


# --------------------------------------------------------------------------- #
# End-to-end on a REAL families.plant() instance, with a mock solver -- zero spend
# --------------------------------------------------------------------------- #


def test_end_to_end_real_plant_instance_with_mock_solver_emits_valid_row():
    rng = random.Random(42)
    instance = plant("shared_subterm", 6, rng)  # real generator, real margin proof

    def mock_solver(prompt: str) -> str:
        # a real solver would read `prompt`; the mock just returns the known-good witness
        assert isinstance(prompt, str) and len(prompt) > 0
        return instance.witness_cse_netlist

    rows = run_cell(
        instance, "planted", "mock-end-to-end", RUNG_COT, mock_solver,
        date=DATE, price_tier_usd=0.0,
    )
    row = rows[0]
    validated = validate([row.to_dict()])[0]
    assert validated.solved is True
    assert validated.best_gate_count < validated.bound
    assert validated.genre_id == "planted"

    # printed for the human/report record -- not asserted on, just visible under `pytest -s`
    print("SAMPLE_LADDER_ROW=" + str(row.to_dict()))
