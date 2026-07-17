"""Tests for assay.genres.seqrule.semantics -- the behavior quotient.

Includes the collision test the brief asked for explicitly: seed known-distinct functions and
assert they get distinct keys against PROBE_BATTERY. One genuine collision was found this way
during development -- `sort_asc . reverse` and `sort_desc` share a key -- and it is documented
below as what it actually is: a TRUE semantic identity (stability is unobservable on tuples of
plain ints, so "sort ascending then reverse" and "sort descending" really are the same function
over int sequences), not a false merge caused by a weak probe battery. It is asserted as a
redundancy-collapse case, alongside the DSL-level redundant twins, rather than excluded silently.

ALSO includes the adequacy invariant an independent critic's break exposed a gap in: checking
that hand-picked known-distinct programs get distinct keys (above) checks "distinct keys implies
distinct functions" -- the CONVERSE of what actually matters, and it structurally cannot find a
false merge, because a false merge is a property of the FULL enumeration, not of a hand-picked
sample. The real invariant is "same key implies same function", checked exhaustively: partition
ALL depth<=3 programs by behavior_key, and for every class with more than one member, cross-check
every member against the representative by DIRECT EXECUTION on a set of probes that were never
used to build PROBE_BATTERY (ADEQUACY_PROBES below). Checking quotient()'s representatives alone
cannot find this either -- quotient() returns exactly one representative per class by
construction, so the colliding second member is excluded before any check ever sees it. See
test_no_false_merges_at_depth3_against_fresh_probes.

The concrete break that motivated this (reproduced here as a regression fixture):
    filter_lt(-2)  vs  filter_lt(-2) |> take(3)
had the same behavior_key under the original 20-probe PROBE_BATTERY, because no probe in that
battery ever contained more than 3 elements below -2 -- so the two programs were
indistinguishable ON THE BATTERY while being different functions on an ordinary 6-element
sequence with 4+ elements below -2. PROBE_BATTERY was grown below specifically to guarantee, for
every filter_gt/filter_lt threshold the DSL offers, at least one probe with strictly more than
max(take/drop k)=3 elements passing that filter -- derived from the DSL's own declared parameter
ranges (_FILTER_CMP_VALUES, _TAKE_DROP_VALUES), not hand-tuned against this one repro.
"""

from __future__ import annotations

import time
from collections import defaultdict

import pytest

from assay.genres.seqrule import dsl, semantics
from assay.genres.seqrule.dsl import Op, length
from assay.genres.seqrule.semantics import PROBE_BATTERY, behavior_key, build_and_report, quotient

# ---------------------------------------------------------------------------
# Fresh, out-of-battery probes for the adequacy cross-check. These must never be added to
# PROBE_BATTERY itself -- their entire value is that they were NOT used to build the keys being
# checked, so a battery that overfits to PROBE_BATTERY's specific values cannot pass by accident.
# A mix of seeded-random sequences (random.Random(31337), varied length 0..14 and value range
# spanning [-25, 25]) plus a few structured edge cases (empty, singleton, exact-threshold runs).
# ---------------------------------------------------------------------------

ADEQUACY_PROBES: tuple[tuple[int, ...], ...] = (
    (-6, 4, -14, -9, -10, -5, -12, 2, -2, 3),
    (6, 0, -4, -2, 4, 13, 11, 17, 16, 1, -4, 18, 0, 10),
    (-9, -4, -3, -8, -4, 3, -10, -9, -4, -3, -13, -1),
    (3, 3),
    (-5, -19, -9, -6, 0, 7),
    (4, 8, 24),
    (-25, -23, -24),
    (-9, -2),
    (-9, -15, -10, -14, -14, -14, -11, -11, -12, -9),
    (13, 14, 15, 14, 13, 15, 14, 14, 13, 13, 14, 14, 15, 14),
    (22, 22, 22, 16, 12, 13, 24, 21),
    (-10, -22, -11, -16, -18, -15, -11, -13, -17, -15, -20),
    (14, 25, 16, 25, 20, 15, 23, 16, 14, 21, 23),
    (-10, -7, -8, -8, -10, -7, -10, -7, -7, -7, -10),
    (15, 11, 11, 13, 11, 12, 14, 11, 11),
    (2, 1, 2, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1),
    (-11, -16, -5, -16),
    (-10, -5, -12, 0, 1),
    (-7, -8, -8, -7, -5, -7, -5, -8, -5, -6),
    (-4, -10, -7, 1, 0, 0, -7),
    (),  # structured: empty
    (0,),  # structured: singleton at a filter threshold
    (2, 2, 2, 2, 2),  # structured: exact upper filter_gt/filter_lt threshold, repeated
    (-2, -2, -2, -2, -2),  # structured: exact lower filter_gt/filter_lt threshold, repeated
    (5, -3, 8, -3, -3, 5, -3, 8, -3),  # structured: repeated mixed-sign, length 9
)


def test_filter_lt_take_false_merge_regression():
    """The exact critic repro: filter_lt(-2) and filter_lt(-2) |> take(3) must NOT share a
    behavior_key once PROBE_BATTERY has adequate coverage, and must disagree by direct
    execution on the ordinary 6-element sequence that exposed the original bug."""
    p1 = (Op("filter_lt", (-2,)),)
    p2 = (Op("filter_lt", (-2,)), Op("take", (3,)))
    probe = (-3, -4, -5, -6, -1, 2)
    assert dsl.apply(p1, probe) == (-3, -4, -5, -6)
    assert dsl.apply(p2, probe) == (-3, -4, -5)
    assert dsl.apply(p1, probe) != dsl.apply(p2, probe)
    assert behavior_key(p1) != behavior_key(p2), (
        "false merge: filter_lt(-2) and filter_lt(-2)|>take(3) share a key despite computing "
        "different functions -- PROBE_BATTERY lacks a probe with >3 elements below -2"
    )


def test_no_false_merges_at_depth3_against_fresh_probes():
    """THE adequacy invariant, stated correctly: same behavior_key implies same function.
    Partitions all 56,354 depth<=3 programs by behavior_key, then for every class with more than
    one member, cross-checks every member against that class's representative by direct
    execution on ADEQUACY_PROBES (never used to build PROBE_BATTERY). Zero disagreements is the
    actual pass condition -- not "representatives look fine" and not "distinct keys stayed
    distinct", both of which are structurally blind to this exact failure mode."""
    classes: dict[bytes, list] = defaultdict(list)
    for prog in dsl.enumerate_programs(3):
        classes[behavior_key(prog)].append(prog)

    multi_member = {k: v for k, v in classes.items() if len(v) > 1}
    # Sanity: the DSL is still redundant (reverse.reverse == identity etc.), so multi-member
    # classes must still exist -- an empty multi_member here would mean PROBE_BATTERY collapsed
    # to being fully injective, which would itself be suspicious (it would mean the "shortest
    # representative" logic never has anything to do).
    assert multi_member, "expected at least one multi-member (redundant-twin) class"

    disagreements = []
    for key, members in multi_member.items():
        rep = members[0]
        rep_outputs = [dsl.apply(rep, probe) for probe in ADEQUACY_PROBES]
        for other in members[1:]:
            other_outputs = [dsl.apply(other, probe) for probe in ADEQUACY_PROBES]
            if rep_outputs != other_outputs:
                for probe, ro, oo in zip(ADEQUACY_PROBES, rep_outputs, other_outputs):
                    if ro != oo:
                        disagreements.append(
                            (dsl.render(rep), dsl.render(other), probe, ro, oo)
                        )

    assert disagreements == [], (
        f"{len(disagreements)} false-merge disagreements found across "
        f"{len(multi_member)} multi-member classes; first few: {disagreements[:5]}"
    )


def test_probe_battery_size_and_diversity():
    # Grew from an original 20 to ~87 after the false-merge fix (boundary-coverage,
    # mixed/narrow-range random, critical-value, and extremal-value probes -- see the module
    # docstring's FALSE-MERGE FIX note). The size floor documents that growth actually happened;
    # the real adequacy bar is test_no_false_merges_at_depth3_against_fresh_probes, not a count.
    assert 60 <= len(PROBE_BATTERY) <= 150
    lengths = {len(p) for p in PROBE_BATTERY}
    assert len(lengths) >= 8, "battery should span many distinct sequence lengths"
    assert 0 in lengths, "battery must include the empty sequence"
    assert any(len(p) >= 8 for p in PROBE_BATTERY), "battery must include a long sequence"
    all_values = [x for p in PROBE_BATTERY for x in p]
    assert any(x < 0 for x in all_values)
    assert any(x > 0 for x in all_values)
    assert any(x == 0 for x in all_values)


def test_behavior_key_is_deterministic():
    prog = (Op("map_add", (3,)), Op("filter_even", ()))
    assert behavior_key(prog) == behavior_key(prog)


def test_behavior_key_returns_bytes():
    assert isinstance(behavior_key(()), bytes)
    assert len(behavior_key(())) == 32  # sha256 digest


# ---------------------------------------------------------------------------
# redundancy collapse: syntactic twins the DSL is expected to produce (see dsl.py's module
# docstring) must land on the SAME behavior key.
# ---------------------------------------------------------------------------


def test_map_add_zero_collapses_to_identity():
    assert behavior_key(()) == behavior_key((Op("map_add", (0,)),))


def test_reverse_reverse_collapses_to_identity():
    assert behavior_key(()) == behavior_key((Op("reverse", ()), Op("reverse", ())))


def test_sort_asc_sort_asc_collapses_to_sort_asc():
    assert behavior_key((Op("sort_asc", ()),)) == behavior_key(
        (Op("sort_asc", ()), Op("sort_asc", ()))
    )


def test_take_beyond_max_probe_length_collapses_to_identity():
    # take(3) is only ever "identity" for sequences of length <= 3; PROBE_BATTERY includes
    # sequences longer than 3, so take(3) must NOT collapse to identity here -- this is a
    # negative check that the battery is doing its job (it must be able to tell take(3) apart
    # from identity, since most probes are longer than 3 elements).
    assert behavior_key(()) != behavior_key((Op("take", (3,)),))


def test_sort_asc_then_reverse_equals_sort_desc():
    # Documented true identity (see module docstring), not a probe-battery weakness: stability
    # is unobservable on tuples of indistinguishable equal ints, so these really are the same
    # function over int sequences.
    prog_a = (Op("sort_asc", ()), Op("reverse", ()))
    prog_b = (Op("sort_desc", ()),)
    assert behavior_key(prog_a) == behavior_key(prog_b)
    # and independently, by direct execution over every probe (not just the hashed key):
    for probe in PROBE_BATTERY:
        assert dsl.apply(prog_a, probe) == dsl.apply(prog_b, probe)


# ---------------------------------------------------------------------------
# known-distinct functions must get distinct keys -- the brief's explicit collision check.
# `sort_asc_then_reverse` is deliberately excluded from this set (see test above): it is a real
# duplicate of sort_desc, not an independent function, so including it here would be asserting
# something false.
# ---------------------------------------------------------------------------

_KNOWN_DISTINCT_PROGRAMS: dict[str, tuple] = {
    "identity": (),
    "reverse": (Op("reverse", ()),),
    "sort_asc": (Op("sort_asc", ()),),
    "sort_desc": (Op("sort_desc", ()),),
    "map_add_3": (Op("map_add", (3,)),),
    "map_add_neg3": (Op("map_add", (-3,)),),
    "map_mul_2": (Op("map_mul", (2,)),),
    "map_mul_5": (Op("map_mul", (5,)),),
    "filter_even": (Op("filter_even", ()),),
    "filter_odd": (Op("filter_odd", ()),),
    "filter_gt_0": (Op("filter_gt", (0,)),),
    "filter_lt_0": (Op("filter_lt", (0,)),),
    "take_1": (Op("take", (1,)),),
    "take_2": (Op("take", (2,)),),
    "take_3": (Op("take", (3,)),),
    "drop_1": (Op("drop", (1,)),),
    "drop_2": (Op("drop", (2,)),),
    "drop_3": (Op("drop", (3,)),),
    "select_even_idx": (Op("select_even_idx", ()),),
    "select_odd_idx": (Op("select_odd_idx", ()),),
    "reverse_then_take2": (Op("reverse", ()), Op("take", (2,))),
    "map_add3_then_map_mul2": (Op("map_add", (3,)), Op("map_mul", (2,))),
    "filter_even_then_sort_asc": (Op("filter_even", ()), Op("sort_asc", ())),
    "take2_then_drop1": (Op("take", (2,)), Op("drop", (1,))),
    "drop1_then_take2": (Op("drop", (1,)), Op("take", (2,))),
}


def test_known_distinct_functions_get_distinct_keys():
    keys_seen: dict[bytes, str] = {}
    collisions = []
    for name, prog in _KNOWN_DISTINCT_PROGRAMS.items():
        k = behavior_key(prog)
        if k in keys_seen:
            collisions.append((name, keys_seen[k]))
        else:
            keys_seen[k] = name
    assert collisions == [], f"unexpected false-merge collisions against known-distinct set: {collisions}"
    assert len(keys_seen) == len(_KNOWN_DISTINCT_PROGRAMS)


# ---------------------------------------------------------------------------
# quotient()
# ---------------------------------------------------------------------------


def test_quotient_keeps_shortest_representative(tmp_path):
    q = quotient(2, cache_dir=tmp_path, use_cache=True)
    identity_key = behavior_key(())
    # map_add(0) (depth 1) and reverse.reverse (depth 2) both collapse to identity; the
    # depth-1 representative must be the one kept.
    assert identity_key in q
    assert length(q[identity_key]) == 1
    assert q[identity_key] == (Op("map_add", (0,)),)


def test_quotient_collapses_fewer_behaviors_than_raw_programs(tmp_path):
    q = quotient(2, cache_dir=tmp_path, use_cache=True)
    total_programs = sum(1 for _ in dsl.enumerate_programs(2))
    assert len(q) < total_programs


def test_quotient_every_representative_is_well_formed(tmp_path):
    q = quotient(1, cache_dir=tmp_path, use_cache=True)
    for key, prog in q.items():
        assert dsl.length(prog) >= 1
        assert behavior_key(prog) == key


def test_quotient_disk_cache_round_trips(tmp_path):
    first = quotient(1, cache_dir=tmp_path, use_cache=True)
    cache_files = list(tmp_path.glob("*.pkl"))
    assert len(cache_files) == 1
    second = quotient(1, cache_dir=tmp_path, use_cache=True)
    assert first == second


def test_quotient_cache_is_invalidated_by_depth():
    # depth=1 and depth=2 must produce different cache files, not collide.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        cache_dir = Path(d)
        quotient(1, cache_dir=cache_dir, use_cache=True)
        quotient(2, cache_dir=cache_dir, use_cache=True)
        files = list(cache_dir.glob("*.pkl"))
        assert len(files) == 2


def test_build_and_report_stats_are_internally_consistent(tmp_path):
    stats = build_and_report(2, cache_dir=tmp_path, use_cache=True)
    assert stats.op_count == dsl.OP_COUNT
    expected_total = sum(1 for _ in dsl.enumerate_programs(2))
    assert stats.programs_enumerated == expected_total
    assert stats.distinct_behaviors <= stats.programs_enumerated
    assert stats.distinct_behaviors > 0
    assert stats.collapse_ratio == pytest.approx(
        stats.programs_enumerated / stats.distinct_behaviors
    )
    assert stats.build_seconds >= 0
    assert stats.from_cache is False

    # second call against the same cache dir should report from_cache=True
    stats2 = build_and_report(2, cache_dir=tmp_path, use_cache=True)
    assert stats2.from_cache is True
    assert stats2.distinct_behaviors == stats.distinct_behaviors
