"""Genre B's semantic quotient -- the load-bearing part of this genre.

THE PROBLEM WITH SYNTACTIC UNIQUENESS

The naive predicate for "this decoy rule is inducible" is "exactly one Program in the DSL fits
the examples." That predicate is wrong, because dsl.py's DSL is massively redundant by
construction: `reverse . reverse == identity`, `map_add(0) == identity`, `sort_asc . sort_asc ==
sort_asc`, `take(k)` beyond a sequence's length == identity, and so on. Every genuinely distinct
*rule* has hundreds of syntactic twins scattered across the enumeration. Require raw program
uniqueness and the search essentially never terminates with a single match -- not because the
DSL is too small to express a unique rule, but because the DSL is too redundant to ever assign a
rule a syntactically unique representative. A generator built on that predicate would spin
forever and the wrong conclusion ("the DSL is too small") would follow from a broken predicate,
not from the DSL.

THE FIX: a semantic quotient

Two programs are the SAME decoy rule if they compute the same function -- not if they are the
same syntax tree. `behavior_key()` fingerprints a Program by its outputs across a fixed
PROBE_BATTERY of sequences; `quotient()` partitions the whole enumeration space into behavior
classes and keeps exactly one representative per class: the SHORTEST one (ties broken by
enumeration order, which is itself depth-ascending then lexicographic over dsl.ALL_OPS -- so the
kept representative is deterministic). Shortest matters specifically because `dsl.length()` is
what makes "the decoy rule D is shorter than the induced rule R" meaningful; the quotient's whole
job is to hand callers the simplest program per distinct behavior, not an arbitrary one.

PROBE BATTERY DESIGN IS THE THING THAT CAN GO WRONG HERE

A quotient is only as good as its probe battery. Too few or too narrow probes and two
GENUINELY DIFFERENT functions collide on the same key -- a false merge that silently treats two
distinct rules as interchangeable, which is worse than the syntactic-uniqueness bug it replaces
because it fails silently instead of spinning forever. PROBE_BATTERY below is deliberately
diverse: it spans lengths 0-10, includes already-ascending and already-descending sequences (so
`reverse` and `sort_desc` are forced to disagree on sequences where they would otherwise produce
the same output), duplicate-heavy and all-distinct sequences, negative/zero/positive values, and
lengths that straddle every take/drop k in {1,2,3}. test_seqrule_semantics.py seeds a battery of
known-distinct hand-picked functions and asserts their keys are pairwise distinct against this
exact battery -- that test is the actual falsifiable check on the design below, not this
docstring.
"""

from __future__ import annotations

import hashlib
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

from assay.genres.seqrule.dsl import ALL_OPS, Op, Program, apply, enumerate_programs, length

# ---------------------------------------------------------------------------
# The probe battery: fixed sequences, varied in length (0..10), value range, sign, and ordering
# (already-ascending / already-descending / unsorted / duplicate-heavy). This is a literal
# tuple, not something regenerated from a seeded RNG at import time -- a probe battery that
# could silently shift between runs would make behavior_key() non-reproducible, which defeats
# the entire point of using it as a quotient key.
#
# FALSE-MERGE FIX (post-hoc, after an independent critic broke the original 20-probe battery):
# filter_lt(-2) and filter_lt(-2) |> take(3) shared a behavior_key under the original battery,
# because no probe in it ever contained more than 3 elements below -2 -- so the two programs
# were indistinguishable ON THE BATTERY while being different functions on an ordinary
# 6-element input. The fix is not "add one probe that happens to break that example" (that just
# moves the bug to the next threshold nobody thought of) -- it's the _BOUNDARY_COVERAGE block
# below, which is DERIVED from the DSL's own declared parameter ranges (_FILTER_GT_THRESHOLDS,
# _FILTER_LT_THRESHOLDS, _MIN_FILTER_PASS, all read off dsl.ALL_OPS, not hand-typed), plus a
# test (tests/test_seqrule_semantics.py::test_probe_battery_satisfies_filter_boundary_coverage)
# that asserts the coverage requirement actually holds -- so if the DSL's filter/take/drop
# ranges ever change, that test fails loudly instead of silently reintroducing this bug.
# ---------------------------------------------------------------------------

#: Every filter_gt / filter_lt threshold this DSL actually offers, read off ALL_OPS rather than
#: hand-copied from dsl.py's private constants -- if dsl.py's ranges ever change, these follow.
_FILTER_GT_THRESHOLDS: tuple[int, ...] = tuple(
    sorted({op.params[0] for op in ALL_OPS if op.name == "filter_gt"})
)
_FILTER_LT_THRESHOLDS: tuple[int, ...] = tuple(
    sorted({op.params[0] for op in ALL_OPS if op.name == "filter_lt"})
)

#: The largest k any take/drop op offers. A probe must have MORE than this many elements pass a
#: given filter for filter_*(t) and filter_*(t) |> take(k)/drop(k) to be distinguishable at
#: every k this DSL offers -- this is exactly the quantity the false merge above got wrong.
_MAX_TAKE_DROP_K: int = max(op.params[0] for op in ALL_OPS if op.name in ("take", "drop"))
_MIN_FILTER_PASS: int = _MAX_TAKE_DROP_K + 1  # strictly more than the largest k


def _shuffled(values: tuple[int, ...], seed: int) -> tuple[int, ...]:
    """Deterministic (seeded) permutation of `values`. Boundary-coverage probes need the RIGHT
    VALUES to clear filter thresholds, but if those values are left in sorted (or any other
    accidentally-monotonic) order, order-sensitive ops downstream of a filter -- e.g. `sort_asc`
    appended after `filter_lt(-2)` -- produce the same output as leaving the filtered order
    alone, which silently defeats exactly the kind of coverage this block exists to add (found
    empirically: an earlier version of this function used bare `range()`, which is already
    ascending, and every filter_*(t) vs filter_*(t)|>sort_asc pair collided on it as a result)."""
    import random

    rng = random.Random(seed)
    pool = list(values)
    rng.shuffle(pool)
    return tuple(pool)


# Boundary-coverage probes. filter_gt's hardest case is its HIGHEST threshold (fewest values
# clear a high bar); filter_lt's hardest case is its LOWEST threshold (fewest values clear a low
# bar). A run of values strictly beyond the hardest threshold automatically clears every easier
# threshold too (x > max(thresholds) implies x > any smaller threshold), so one such run per
# direction covers every filter_gt/filter_lt threshold at once. Parity-filtered variants cover
# filter_even/filter_odd chained with a threshold filter. The narrow-band run covers pairs of
# opposing filters (filter_gt(g) |> filter_lt(l)) landing on a single interior value -- the
# tightest possible chained-filter case, since e.g. filter_gt(-2)|>filter_lt(0) isolates exactly
# the value -1. Every run is shuffled (see _shuffled) so downstream order-sensitive ops
# (reverse, sort_asc, sort_desc, take/drop-from-the-front) are also separable, not just the
# filters themselves.
#
# RUN_LEN is NOT just _MIN_FILTER_PASS + a small margin -- a depth<=3 Program can chain up to
# TWO length-reducing ops (filter_even/odd/gt/lt, select_even_idx/odd_idx) before a third op
# reads the result (e.g. `filter_even |> select_odd_idx |> drop(3)`), and each reducer can remove
# roughly half its input. A first-round pass count of only _MIN_FILTER_PASS (4) survives a
# SECOND ~50% reduction to ~2, which is <= max k again -- reintroducing the same class of false
# merge one composition level deeper (found empirically: `map_mul(2)|>filter_odd`, which is
# provably always-empty, collided with several two-reducer chains that only ever happened to be
# empty ON THE BATTERY). RUN_LEN is sized so a run survives two successive halvings and still
# clears _MIN_FILTER_PASS: RUN_LEN / 4 > _MIN_FILTER_PASS.
_RUN_LEN = _MIN_FILTER_PASS * 8  # currently 32 -- comfortably survives two chained ~50% reductions

_BOUNDARY_HI = max(_FILTER_GT_THRESHOLDS)
_BOUNDARY_LO = min(_FILTER_LT_THRESHOLDS)

_BOUNDARY_COVERAGE: tuple[tuple[int, ...], ...] = (
    _shuffled(tuple(range(_BOUNDARY_HI + 1, _BOUNDARY_HI + 1 + _RUN_LEN)), seed=101),  # > every gt threshold
    _shuffled(tuple(range(_BOUNDARY_LO - _RUN_LEN, _BOUNDARY_LO)), seed=102),           # < every lt threshold
    _shuffled(tuple(2 * k for k in range(_BOUNDARY_HI + 2, _BOUNDARY_HI + 2 + _RUN_LEN)), seed=103),      # even, > hi
    _shuffled(tuple(2 * k + 1 for k in range(_BOUNDARY_HI + 1, _BOUNDARY_HI + 1 + _RUN_LEN)), seed=104),  # odd, > hi
    _shuffled(tuple(2 * k for k in range(_BOUNDARY_LO - _RUN_LEN, _BOUNDARY_LO)), seed=105),              # even, < lo
    _shuffled(tuple(2 * k + 1 for k in range(_BOUNDARY_LO - _RUN_LEN, _BOUNDARY_LO)), seed=106),          # odd, < lo
    # narrow interior bands: RUN_LEN copies of every integer strictly between the two innermost
    # thresholds -- isolates each interior value under a pair of opposing filters (e.g.
    # filter_gt(-2)|>filter_lt(0) keeps only -1 out of this probe), with enough copies of that
    # single isolated value to also survive a THIRD reducer (select_even_idx/odd_idx) chained
    # after the two opposing filters.
    _shuffled(
        tuple(
            v
            for v in range(min(_FILTER_GT_THRESHOLDS) + 1, max(_FILTER_LT_THRESHOLDS))
            for _ in range(_RUN_LEN)
        ),
        seed=107,
    ),
    # a second, independently-shuffled copy of the two dominant runs, so a probe with the SAME
    # value-multiset but a DIFFERENT permutation exists too -- covers the case where one
    # particular shuffle happens to still look sorted after some other transform in the chain.
    _shuffled(tuple(range(_BOUNDARY_HI + 1, _BOUNDARY_HI + 1 + _RUN_LEN)), seed=201),
    _shuffled(tuple(range(_BOUNDARY_LO - _RUN_LEN, _BOUNDARY_LO)), seed=202),
    # mixed parity within a single extreme-value run: half even/half odd, ALL beyond every
    # gt/lt threshold at once (via a value range spanning both directions) -- covers chains that
    # apply filter_even/odd, then select_even_idx/odd_idx, then a threshold filter, in any order.
    _shuffled(
        tuple(range(_BOUNDARY_HI + 1, _BOUNDARY_HI + 1 + _RUN_LEN))
        + tuple(range(_BOUNDARY_LO - _RUN_LEN, _BOUNDARY_LO)),
        seed=303,
    ),
)

assert all(len(p) >= _MIN_FILTER_PASS * 4 for p in _BOUNDARY_COVERAGE[:6]), (
    "boundary-coverage probes must comfortably survive two chained ~50% reductions -- "
    "regenerate if DSL ranges changed"
)

# Long, heterogeneous, seeded-random probes (length ~27-45, values in [-30, 30]) -- these exist
# because _BOUNDARY_COVERAGE above is uniform (every element of a given run equally clears every
# threshold in its direction), which is exactly wrong for separating ops whose relative ORDER
# matters: e.g. `filter_gt(-1) |> take(1)` vs `take(3) |> filter_gt(-2) |> take(1)` only disagree
# when SOME early elements fail a filter and some later ones pass it -- a property a uniform run
# can never exhibit (on a uniform run, every element passes, so "filter then take-early" and
# "take-early then filter" always agree). A long, freely-mixed random sequence has elements on
# both sides of every threshold at effectively every position with overwhelming probability, so
# it separates this whole class of ordering-dependent programs at once instead of requiring a
# hand-derived probe per pair of ops. Found empirically: this block was added after
# _BOUNDARY_COVERAGE alone still left 228/8839 multi-member classes disagreeing with fresh
# out-of-battery probes (see test_no_false_merges_at_depth3_against_fresh_probes).
def _seeded_random_probe(seed: int, n: int) -> tuple[int, ...]:
    import random

    rng = random.Random(seed)
    return tuple(rng.randint(-30, 30) for _ in range(n))


def _seeded_random_probe_range(seed: int, n: int, lo: int, hi: int) -> tuple[int, ...]:
    import random

    rng = random.Random(seed)
    return tuple(rng.randint(lo, hi) for _ in range(n))


# Wide-range random probes: broad value spread [-30, 30] separates most ordering-dependent
# programs (filter-then-truncate vs truncate-then-filter, at any threshold).
_MIXED_RANDOM: tuple[tuple[int, ...], ...] = tuple(
    _seeded_random_probe(seed, n)
    for seed, n in (
        (7001, 27), (7002, 41), (7003, 45), (7004, 28), (7005, 37), (7006, 35),
        (8001, 33), (8002, 32), (8003, 22), (8004, 30), (8005, 19), (8006, 37),
        (8007, 29), (8008, 31), (8009, 31), (8010, 22), (8011, 27), (8012, 20),
        (8013, 17), (8014, 29),
    )
)

# Narrow-range random probes: values confined to [-4, 4], i.e. tightly around every
# filter_gt/filter_lt threshold this DSL offers ({-2,-1,0,1,2}). A wide-range probe's first few
# elements are unlikely to straddle a specific threshold pair by chance; a narrow-range probe
# straddles EVERY threshold pair at nearly every position, which is exactly what's needed to
# separate programs like `filter_lt(-2)|>take(1)` from `filter_lt(1)|>take(1)|>filter_lt(-2)` --
# these only disagree when an early element clears the loose threshold but not the strict one,
# and that is a near-certainty in a short narrow-range sequence.
_NARROW_RANDOM: tuple[tuple[int, ...], ...] = tuple(
    _seeded_random_probe_range(seed, n, -4, 4)
    for seed, n in (
        (9001, 20), (9002, 18), (9003, 16), (9004, 22), (9005, 14), (9006, 24),
        (9007, 12), (9008, 26), (9009, 15), (9010, 21), (9011, 13), (9012, 19),
    )
)

# Front-loaded critical-value probes -- derived from ALL_OPS, not hand-picked. A `map_add(c)`
# ahead of `filter_gt(t)`/`filter_lt(t)` shifts every element by c before the filter is applied,
# so a filter_gt(t) vs filter_gt(t') disagreement (or a map_add(c)|>filter_gt(t) vs
# map_add(c')|>filter_gt(t) disagreement) at position 0 -- the position take(1) reads -- only
# shows up on an input whose FIRST element equals the exact critical value v = t - c (it clears
# one threshold and not the other only at that one integer). A wide- or narrow-range random
# probe hits this by chance at low probability per probe; enumerating v across every (c, t) pair
# the DSL actually offers and placing it at position 0 makes it certain instead of probabilistic.
# Found empirically: after _MIXED_RANDOM + _NARROW_RANDOM, exactly this class of disagreement
# (map_add(c)|>filter_gt(t)|>take(k) vs map_add(c)|>filter_gt(t+/-1)|>take(k), and reorderings
# with take(k) moved earlier) was the entire remaining false-merge set.
_MAP_ADD_OFFSETS: tuple[int, ...] = tuple(
    sorted({op.params[0] for op in ALL_OPS if op.name == "map_add"})
)
_CRITICAL_VALUES: tuple[int, ...] = tuple(
    sorted(
        {t - c for t in _FILTER_GT_THRESHOLDS for c in _MAP_ADD_OFFSETS}
        | {t - c for t in _FILTER_LT_THRESHOLDS for c in _MAP_ADD_OFFSETS}
    )
)


def _front_loaded_probe(v: int, seed: int, tail_len: int = 10) -> tuple[int, ...]:
    """`v` at position 0 (what take(1) reads), `v` again at position 1 and 2 too (so take(2) and
    take(3) windows are ALSO guaranteed to contain the critical value, not just take(1)),
    followed by an unrelated random tail so the probe isn't degenerately uniform."""
    return (v, v, v) + _seeded_random_probe(seed, tail_len)


_CRITICAL_VALUE_PROBES: tuple[tuple[int, ...], ...] = tuple(
    _front_loaded_probe(v, seed=10_000 + i) for i, v in enumerate(_CRITICAL_VALUES)
)

# Extremal-value probes: `sort_desc |> take(1)` reads the sequence's MAXIMUM (not its front
# element), so front-loading (above) cannot separate e.g. `sort_desc|>take(1)|>filter_lt(-2)`
# from `sort_desc|>take(1)|>filter_lt(-1)` -- that pair only disagrees when the sequence's max
# is exactly -2 (clears filter_lt(-1) but not filter_lt(-2)). Symmetric case for `sort_asc` and
# the sequence's MINIMUM. One probe per threshold, forcing the max (resp. min) to land exactly
# on that threshold, covers this directly instead of relying on a random max/min to land there.
_THRESHOLD_UNION: tuple[int, ...] = tuple(
    sorted(set(_FILTER_GT_THRESHOLDS) | set(_FILTER_LT_THRESHOLDS))
)


def _max_equals_probe(t: int, seed: int, tail_len: int = 8) -> tuple[int, ...]:
    tail = tuple(t - 1 - abs(x) for x in _seeded_random_probe(seed, tail_len))  # all strictly < t
    return _shuffled((t,) + tail, seed=seed + 1)


def _min_equals_probe(t: int, seed: int, tail_len: int = 8) -> tuple[int, ...]:
    tail = tuple(t + 1 + abs(x) for x in _seeded_random_probe(seed, tail_len))  # all strictly > t
    return _shuffled((t,) + tail, seed=seed + 1)


_EXTREMAL_VALUE_PROBES: tuple[tuple[int, ...], ...] = tuple(
    _max_equals_probe(t, seed=11_000 + i) for i, t in enumerate(_THRESHOLD_UNION)
) + tuple(
    _min_equals_probe(t, seed=12_000 + i) for i, t in enumerate(_THRESHOLD_UNION)
)

PROBE_BATTERY: tuple[tuple[int, ...], ...] = (
    (),                                    # empty -- every op family must be total over this
    (0,),                                  # single zero
    (7,),                                  # single positive, odd
    (-7,),                                 # single negative, odd
    (1, 2),                                # length 2, ascending
    (2, 1),                                # length 2, descending
    (3, 1, 2),                             # length 3, unsorted -- separates reverse from sort_desc
    (1, 2, 3, 4),                          # length 4, ascending -- straddles take/drop k=1..3
    (4, 3, 2, 1),                          # length 4, descending
    (5, -3, 8, -1, 0),                     # length 5, mixed sign, unsorted
    (2, 2, 2, 2),                          # length 4, all-duplicate
    (1, 1, 2, 2, 3, 3),                    # length 6, paired duplicates
    (-5, -4, -3, -2, -1),                  # length 5, negative ascending
    (10, 20, 30, 40, 50, 60),              # length 6, large positive ascending
    (-10, 5, -3, 8, -7, 2, 0),             # length 7, random mixed sign
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),        # length 10, strictly descending
    (0, 1, 0, 1, 0, 1, 0, 1),              # length 8, alternating parity
    (100, -100, 50, -50, 25, -25),         # length 6, large magnitude, mixed sign
    (3,),                                  # single positive, odd (distinct value from probe 3)
    (-2, -2, 3, 3, -2, 3, -2),             # length 7, repeated mix, odd count
) + _BOUNDARY_COVERAGE + _MIXED_RANDOM + _NARROW_RANDOM + _CRITICAL_VALUE_PROBES + _EXTREMAL_VALUE_PROBES


def behavior_key(prog: Program) -> bytes:
    """Fingerprint `prog` by its outputs across the whole PROBE_BATTERY. Two programs with the
    same key compute the same function on every probe -- i.e. they are the same decoy rule, up
    to this battery's ability to distinguish functions (see the collision test in
    test_seqrule_semantics.py for the falsifiable check on that ability).

    Encoding: each probe's output tuple is rendered as a comma-joined string of its ints
    (negative signs and all digits survive verbatim, and no int width limit -- Python ints are
    unbounded so there is no truncation risk), probes are joined with a separator byte that
    cannot appear inside an int's repr, and the whole thing is SHA-256'd. Fixed-width digest
    bytes rather than a raw string keeps `quotient()`'s dict keys small and uniform regardless of
    how long a program's outputs get.
    """
    parts = []
    for probe in PROBE_BATTERY:
        out = apply(prog, probe)
        parts.append(",".join(str(x) for x in out))
    canonical = "|".join(parts).encode("utf-8")
    return hashlib.sha256(canonical).digest()


def _dsl_fingerprint() -> str:
    """Short fingerprint of the exact DSL + probe battery a cached quotient was built from, so a
    stale cache from a prior DSL/probe-battery revision is never silently reused."""
    from assay.genres.seqrule.dsl import ALL_OPS

    h = hashlib.sha256()
    h.update(repr(ALL_OPS).encode("utf-8"))
    h.update(repr(PROBE_BATTERY).encode("utf-8"))
    return h.hexdigest()[:16]


_DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "_cache"


@dataclass(frozen=True)
class QuotientStats:
    """Measured (not estimated) stats from a quotient() build -- see build_and_report()."""

    max_depth: int
    op_count: int
    programs_enumerated: int
    distinct_behaviors: int
    collapse_ratio: float  # programs_enumerated / distinct_behaviors
    build_seconds: float
    from_cache: bool


def quotient(
    max_depth: int,
    *,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> dict[bytes, Program]:
    """Build (or load from disk cache) the behavior -> shortest-program quotient over every
    Program of length 1..max_depth. Keeps the SHORTEST representative per distinct behavior;
    ties are broken by enumeration order (depth-ascending, so a shorter program is always seen
    before any longer one that would tie with it -- `length(prog) < length(existing)` is a
    strict comparison specifically so the first-seen, already-shortest program is never displaced
    by an equally-short later one).

    Cached to `cache_dir` (default: a `_cache/` directory next to this module, gitignored) keyed
    by both max_depth and a fingerprint of the exact DSL + probe battery, so edits to either
    invalidate stale cache files automatically instead of silently serving stale results.
    """
    if cache_dir is None:
        cache_dir = _DEFAULT_CACHE_DIR
    cache_path = cache_dir / f"quotient_depth{max_depth}_{_dsl_fingerprint()}.pkl"

    if use_cache and cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    result: dict[bytes, Program] = {}
    for prog in enumerate_programs(max_depth):
        key = behavior_key(prog)
        existing = result.get(key)
        if existing is None or length(prog) < length(existing):
            result[key] = prog

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        with open(tmp_path, "wb") as f:
            pickle.dump(result, f)
        tmp_path.replace(cache_path)  # atomic on POSIX -- no partial cache file ever visible

    return result


def build_and_report(
    max_depth: int,
    *,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> QuotientStats:
    """Build the quotient at max_depth and return MEASURED stats about the build: real op count,
    real enumerated-program count, real distinct-behavior count, real collapse ratio, real
    wall-clock. Nothing here is estimated -- every field is read off the actual run."""
    from assay.genres.seqrule.dsl import OP_COUNT

    if cache_dir is None:
        cache_dir = _DEFAULT_CACHE_DIR
    cache_path = cache_dir / f"quotient_depth{max_depth}_{_dsl_fingerprint()}.pkl"
    from_cache = use_cache and cache_path.exists()

    programs_enumerated = sum(1 for _ in enumerate_programs(max_depth))

    start = time.monotonic()
    q = quotient(max_depth, cache_dir=cache_dir, use_cache=use_cache)
    elapsed = time.monotonic() - start

    distinct_behaviors = len(q)
    collapse_ratio = programs_enumerated / distinct_behaviors if distinct_behaviors else 0.0

    return QuotientStats(
        max_depth=max_depth,
        op_count=OP_COUNT,
        programs_enumerated=programs_enumerated,
        distinct_behaviors=distinct_behaviors,
        collapse_ratio=collapse_ratio,
        build_seconds=elapsed,
        from_cache=from_cache,
    )
