"""Tests for assay.genres.seqrule.dsl -- the Genre B DSL: op count, enumeration budget, apply()
totality/fail-closed behavior, and length/render correctness."""

from __future__ import annotations

import itertools

import pytest

from assay.genres.seqrule import dsl
from assay.genres.seqrule.dsl import ALL_OPS, OP_COUNT, Op, apply, enumerate_programs, length, render


def test_op_count_matches_brief_target():
    # The brief targets "~38 total" -- this asserts the DSL we actually built lands there, and
    # is a design invariant of our own _FAMILY_PARAM_SETS, not a claim about anything external.
    assert OP_COUNT == 38
    assert len(ALL_OPS) == OP_COUNT


def test_all_ops_are_unique():
    assert len(set(ALL_OPS)) == len(ALL_OPS)


def test_programs_at_depth_exactly_3_matches_op_count_cubed():
    depth3_only = sum(1 for _ in itertools.product(ALL_OPS, repeat=3))
    assert depth3_only == OP_COUNT ** 3


def test_enumerate_programs_total_at_max_depth_3():
    total = sum(1 for _ in enumerate_programs(3))
    assert total == OP_COUNT + OP_COUNT ** 2 + OP_COUNT ** 3


def test_enumerate_programs_rejects_depth_above_3():
    with pytest.raises(ValueError):
        list(enumerate_programs(4))


def test_enumerate_programs_rejects_nonpositive_depth():
    with pytest.raises(ValueError):
        list(enumerate_programs(0))
    with pytest.raises(ValueError):
        list(enumerate_programs(-1))


def test_enumerate_programs_is_deterministic():
    first = list(enumerate_programs(2))
    second = list(enumerate_programs(2))
    assert first == second


def test_length_is_node_count():
    prog = (Op("reverse", ()), Op("map_add", (3,)), Op("take", (2,)))
    assert length(prog) == 3
    assert length(()) == 0
    assert length((Op("reverse", ()),)) == 1


# ---------------------------------------------------------------------------
# apply() totality: never raises on a well-formed Program, for any input sequence, including
# every documented edge case (empty, too-short-for-take/drop, all-duplicate, single-element).
# ---------------------------------------------------------------------------

_EDGE_CASE_SEQS = [
    (),
    (0,),
    (1,),
    (-1,),
    (1, 2),
    (1, 1, 1),
    (5, -5, 5, -5),
    tuple(range(20)),
]


def test_apply_never_raises_on_any_well_formed_program_at_depth_3():
    # A large deterministic sample (not the full 54872-program enumeration -- this is a
    # correctness/totality smoke test, not a perf test) across every edge-case sequence.
    sample = list(itertools.islice(enumerate_programs(3), 0, None, 977))  # every 977th program
    assert len(sample) > 50
    for prog in sample:
        for seq in _EDGE_CASE_SEQS:
            result = apply(prog, seq)
            assert isinstance(result, tuple)
            assert all(isinstance(x, int) for x in result)


def test_apply_is_pure_and_deterministic():
    prog = (Op("filter_even", ()), Op("sort_desc", ()))
    seq = (5, 2, 8, 1, 4, 9)
    assert apply(prog, seq) == apply(prog, seq)
    # input sequence itself must not be mutated
    seq_copy = tuple(seq)
    apply(prog, seq)
    assert seq == seq_copy


def test_take_beyond_length_is_identity():
    prog = (Op("take", (3,)),)
    assert apply(prog, (1, 2)) == (1, 2)


def test_drop_beyond_length_is_empty():
    prog = (Op("drop", (3,)),)
    assert apply(prog, (1, 2)) == ()


def test_take_and_drop_on_empty_sequence():
    assert apply((Op("take", (2,)),), ()) == ()
    assert apply((Op("drop", (2,)),), ()) == ()


def test_filter_negative_numbers_parity():
    prog = (Op("filter_even", ()),)
    assert apply(prog, (-4, -3, -2, -1, 0, 1, 2)) == (-4, -2, 0, 2)
    prog_odd = (Op("filter_odd", ()),)
    assert apply(prog_odd, (-4, -3, -2, -1, 0, 1, 2)) == (-3, -1, 1)


def test_select_even_odd_idx_on_empty_and_singleton():
    assert apply((Op("select_even_idx", ()),), ()) == ()
    assert apply((Op("select_odd_idx", ()),), ()) == ()
    assert apply((Op("select_even_idx", ()),), (7,)) == (7,)
    assert apply((Op("select_odd_idx", ()),), (7,)) == ()


def test_map_add_and_mul_on_empty_sequence():
    assert apply((Op("map_add", (5,)),), ()) == ()
    assert apply((Op("map_mul", (3,)),), ()) == ()


def test_reverse_and_sort_on_empty_and_singleton():
    for name in ("reverse", "sort_asc", "sort_desc"):
        assert apply((Op(name, ()),), ()) == ()
        assert apply((Op(name, ()),), (5,)) == (5,)


# ---------------------------------------------------------------------------
# fail-closed on malformed input
# ---------------------------------------------------------------------------


def test_apply_rejects_unknown_op_family():
    with pytest.raises(ValueError):
        apply((Op("not_a_real_family", ()),), (1, 2, 3))


def test_apply_rejects_out_of_range_param():
    with pytest.raises(ValueError):
        apply((Op("map_add", (999,)),), (1, 2, 3))
    with pytest.raises(ValueError):
        apply((Op("take", (0,)),), (1, 2, 3))  # 0 not in the declared {1,2,3} range


def test_apply_rejects_wrong_arity():
    with pytest.raises(ValueError):
        apply((Op("reverse", (1,)),), (1, 2, 3))  # reverse takes no params
    with pytest.raises(ValueError):
        apply((Op("map_add", ()),), (1, 2, 3))  # map_add requires exactly one param


def test_apply_rejects_non_op_in_program():
    with pytest.raises(TypeError):
        apply(("not_an_op",), (1, 2, 3))


def test_apply_rejects_non_tuple_program():
    with pytest.raises(TypeError):
        apply([Op("reverse", ())], (1, 2, 3))


def test_length_and_render_reject_malformed_program():
    with pytest.raises(ValueError):
        length((Op("bogus", ()),))
    with pytest.raises(ValueError):
        render((Op("bogus", ()),))


# ---------------------------------------------------------------------------
# render()
# ---------------------------------------------------------------------------


def test_render_identity():
    assert "identity" in render(())


def test_render_contains_op_names_and_params():
    prog = (Op("map_add", (3,)), Op("filter_even", ()), Op("take", (2,)))
    text = render(prog)
    assert "map_add(3)" in text
    assert "filter_even" in text
    assert "take(2)" in text


def test_render_is_deterministic():
    prog = (Op("reverse", ()), Op("sort_asc", ()))
    assert render(prog) == render(prog)
