"""Genre separation must be enforced DIRECTLY, not just incidentally via verifier_digest.

The hazard this file guards against: `assert_same_verifier()` only ever checks
`verifier_digest` equality. Two rows from two DIFFERENT problem genres -- e.g. genre A =
circuit minimization, scored by gate count (lower is better, unbounded range), and genre B =
rule induction, scored binary pass/fail (0 or 1) -- are today distinguishable ONLY because
their respective `verify_fn`'s source text happens to differ, which is what makes
`compute_verifier_digest` produce different digests for them. Nothing checks genre identity
directly.

That is a latent, silent, catastrophic-by-construction bug: any process that changes how
`verifier_digest` is computed (a canonicalization reconciliation like assay/canon.py's -- see
its docstring -- a bugfix, a copy-paste verify_fn between genres, anything) COULD make two
different genres compute the same digest. Nothing today would catch that. A gate count and a
binary pass rate would get silently pooled into one variance decomposition -- a meaningless
number, produced confidently, with a green test suite.

This test constructs EXACTLY that scenario -- two genres, an artificially coincident
verifier_digest, simulating precisely the kind of reconciliation risk described above -- and
proves `rows_to_grid()` / `decompose(grid, rows=...)` refuse it via `assert_same_genre()`
(assay/analysis/schema.py). Before `genre_id` existed on `LadderRow` and this check existed,
this failure case was not even EXPRESSIBLE as a test -- that is itself the point: a green test
suite is not evidence of safety if the hazard it should catch has no test that can fail.

CORRECTION (post-review): the first version of this file only ever set a distinct, explicit,
NON-EMPTY genre_id on both sides of every mismatch case. That covers the coincident-digest
hazard above, but leaves the *default* path completely unguarded: two rows from genuinely
different genres that both simply OMIT genre_id both fall back to the same "" and compared
equal, passing `assert_same_genre` -- exactly the hazard this file exists to catch, just
reached through the field's default instead of a coincident digest, and a much MORE common
path (a producer that doesn't set an optional field is the normal case, not the exotic one).
An independent review executed this exact repro against the first version and got a real
2x2 grid back with no exception. `assert_same_genre()` now fails closed on an unset genre_id
for every row -- see its docstring in assay/analysis/schema.py -- and
`test_two_different_genres_both_omitting_genre_id_still_raises` below is that reviewer's exact
repro, kept as a permanent regression test.
"""

from __future__ import annotations

import numpy as np
import pytest

from assay.analysis.schema import (
    Elicitation,
    GenreMismatch,
    LadderRow,
    VerifierMismatch,
    assert_same_genre,
)
from assay.analysis.variance import decompose, rows_to_grid

# The hazard: two DIFFERENT genres that, by coincidence (or by a canonicalization bug),
# compute the SAME verifier_digest. In reality this would require verify_fn's source text
# (plus params) to hash identically across genres -- astronomically unlikely by accident, but
# exactly the kind of thing a shared canonicalization implementation could introduce a bug
# into without anyone noticing, which is the risk this test exists to make un-silent.
_COINCIDENT_DIGEST = "c0ffee" + "0" * 58


def _row(genre_id, instance_id, model, gate_count, verifier_digest=_COINCIDENT_DIGEST):
    return LadderRow(
        instance_id=instance_id, n=8, model=model,
        elicitation=Elicitation(scaffold="cot", k=1, tools=False),
        price_tier_usd=10.0, compute_core_seconds=1000.0, best_gate_count=gate_count, bound=100,
        verifier_digest=verifier_digest, date="2026-07-16", solved=True, genre_id=genre_id,
    )


def test_genre_id_defaults_to_empty_string_for_backward_compatibility():
    """A LadderRow built without genre_id (every row written before this field existed)
    defaults to "" -- this is what makes the schema change backward compatible rather than a
    breaking change to every pre-existing row's CONSTRUCTION. Note this is deliberately just
    about construction: assert_same_genre() (below) refuses to treat "" as a usable genre once
    rows actually get pooled -- see test_two_different_genres_both_omitting_genre_id_still_raises."""
    row = LadderRow(
        instance_id="i0", n=8, model="m0",
        elicitation=Elicitation(scaffold="cot", k=1, tools=False),
        price_tier_usd=10.0, compute_core_seconds=1000.0, best_gate_count=5, bound=100,
        verifier_digest=_COINCIDENT_DIGEST, date="2026-07-16", solved=True,
    )
    assert row.genre_id == ""
    assert row.to_dict()["genre_id"] == ""


def test_assert_same_genre_passes_when_all_equal():
    rows = [_row("circuit-min-v1", "i0", "m0", 10), _row("circuit-min-v1", "i1", "m0", 8)]
    assert assert_same_genre(rows) == "circuit-min-v1"


def test_assert_same_genre_raises_on_mismatch():
    rows = [_row("circuit-min-v1", "i0", "m0", 10), _row("rule-induction-v1", "i1", "m0", 1)]
    with pytest.raises(GenreMismatch):
        assert_same_genre(rows)


def test_assert_same_genre_raises_on_a_single_unset_genre_id():
    """An unset genre_id is refused even when it's the ONLY row -- "no genre declared" is
    itself the error, not something that only matters once there's a second row to disagree
    with."""
    rows = [_row("circuit-min-v1", "i0", "m0", 10), _row("", "i1", "m0", 8)]
    with pytest.raises(GenreMismatch):
        assert_same_genre(rows)


def test_two_different_genres_both_omitting_genre_id_still_raises():
    """THE independent reviewer's exact repro. Two rows from genuinely DIFFERENT real-world
    genres (circuit-min gate counts vs. rule-induction binary pass/fail) that both simply
    OMIT genre_id -- the normal case for a producer that doesn't set an optional field, not an
    exotic one. Both default to "". Before the fix, `{"", ""}` has one element, so
    assert_same_genre saw "no mismatch" and let it through: `rows_to_grid` returned a real 2x2
    grid, and `decompose(grid, rows=mixed)` returned a VarianceComponents with no exception --
    a gate count silently averaged with a binary pass rate. Confirmed executed against the
    pre-fix code. Must raise now."""
    circuit_min_row_a = LadderRow(
        instance_id="i0", n=8, model="m0",
        elicitation=Elicitation(scaffold="cot", k=1, tools=False),
        price_tier_usd=10.0, compute_core_seconds=1000.0, best_gate_count=10, bound=100,
        verifier_digest=_COINCIDENT_DIGEST, date="2026-07-16", solved=True,
        # genre_id omitted entirely -- defaults to ""
    )
    circuit_min_row_b = LadderRow(
        instance_id="i1", n=8, model="m0",
        elicitation=Elicitation(scaffold="cot", k=1, tools=False),
        price_tier_usd=10.0, compute_core_seconds=1000.0, best_gate_count=8, bound=100,
        verifier_digest=_COINCIDENT_DIGEST, date="2026-07-16", solved=True,
    )
    rule_induction_row_a = LadderRow(
        instance_id="i0", n=8, model="m1",
        elicitation=Elicitation(scaffold="cot", k=1, tools=False),
        price_tier_usd=10.0, compute_core_seconds=1000.0, best_gate_count=1, bound=1,
        verifier_digest=_COINCIDENT_DIGEST, date="2026-07-16", solved=True,
        # genre_id omitted entirely -- defaults to "" too, same as circuit_min's rows above,
        # even though this is a completely different genre
    )
    rule_induction_row_b = LadderRow(
        instance_id="i1", n=8, model="m1",
        elicitation=Elicitation(scaffold="cot", k=1, tools=False),
        price_tier_usd=10.0, compute_core_seconds=1000.0, best_gate_count=0, bound=1,
        verifier_digest=_COINCIDENT_DIGEST, date="2026-07-16", solved=True,
    )
    mixed = [circuit_min_row_a, circuit_min_row_b, rule_induction_row_a, rule_induction_row_b]

    # Sanity check the hazard is real: both the naive "all genre_id equal" check AND
    # verifier_digest equality see nothing wrong here -- both genres coincide on "".
    assert {r.genre_id for r in mixed} == {""}

    with pytest.raises(GenreMismatch):
        assert_same_genre(mixed)
    with pytest.raises(GenreMismatch):
        rows_to_grid(mixed)
    grid = np.array([[10.0, 1.0], [8.0, 0.0]])
    with pytest.raises(GenreMismatch):
        decompose(grid, rows=mixed)


def test_genre_mismatch_is_a_verifier_mismatch_and_a_value_error():
    """GenreMismatch subclasses VerifierMismatch (itself a ValueError) -- callers who already
    catch VerifierMismatch or ValueError broadly must catch this too without modification."""
    rows = [_row("circuit-min-v1", "i0", "m0", 10), _row("rule-induction-v1", "i1", "m0", 1)]
    with pytest.raises(VerifierMismatch):
        assert_same_genre(rows)
    with pytest.raises(ValueError):
        assert_same_genre(rows)


# ---------------------------------------------------------------------------
# The actual hazard: rows_to_grid() / decompose() must refuse a mixed-genre pool even when
# verifier_digest is (artificially, here) IDENTICAL across the two genres.
# ---------------------------------------------------------------------------


def test_rows_to_grid_raises_on_mixed_genre_even_with_coincident_verifier_digest():
    """The core regression: genre A (circuit-min, gate counts) and genre B (rule-induction,
    binary pass/fail) rows sharing one (artificially coincident) verifier_digest must NOT
    silently build one grid. Before assert_same_genre() existed, assert_same_verifier() alone
    would let this through -- the digests match, so the old check sees nothing wrong."""
    rows = [
        _row("circuit-min-v1", "i0", "m0", 10),
        _row("circuit-min-v1", "i1", "m0", 8),
        _row("rule-induction-v1", "i0", "m1", 1),
        _row("rule-induction-v1", "i1", "m1", 0),
    ]
    # Sanity check the hazard is real: verifier_digest alone does NOT catch this.
    digests = {r.verifier_digest for r in rows}
    assert len(digests) == 1, "test setup must reproduce a genuinely coincident verifier_digest"

    with pytest.raises(GenreMismatch):
        rows_to_grid(rows)


def test_rows_to_grid_raises_on_mixed_genre_before_reaching_the_incomplete_grid_check():
    """Even when the (instance_id, model) pairs WOULD form a complete, balanced grid --
    i.e. nothing else about the input looks malformed -- a genre mismatch must still be caught.
    This rules out the failure mode where genre mismatch only gets caught as an accidental
    side effect of some other check."""
    rows = [
        _row("circuit-min-v1", "i0", "m0", 10),
        _row("circuit-min-v1", "i1", "m1", 8),
        _row("rule-induction-v1", "i2", "m0", 1),
        _row("rule-induction-v1", "i3", "m1", 0),
    ]
    with pytest.raises(GenreMismatch):
        rows_to_grid(rows)


def test_decompose_with_rows_raises_on_mixed_genre_even_with_coincident_verifier_digest():
    """decompose()'s optional `rows=` defense-in-depth path must independently catch the same
    hazard for a caller who builds `grid` through some path other than rows_to_grid()."""
    rows = [
        _row("circuit-min-v1", "i0", "m0", 10),
        _row("circuit-min-v1", "i1", "m0", 8),
        _row("rule-induction-v1", "i0", "m1", 1),
        _row("rule-induction-v1", "i1", "m1", 0),
    ]
    grid = np.array([[10.0, 1.0], [8.0, 0.0]])  # a syntactically valid 2x2 grid either way
    with pytest.raises(GenreMismatch):
        decompose(grid, rows=rows)


def test_decompose_without_rows_is_unaffected_fully_backward_compatible():
    """decompose(grid) with no `rows` argument -- every pre-existing call site in this package
    and its test suite -- must behave exactly as before this change: no genre check is even
    attempted, since there is no row identity to check against."""
    grid = np.array([[10.0, 12.0], [8.0, 9.0]])
    vc = decompose(grid)  # must not raise
    assert vc.n_instances == 2 and vc.n_models == 2


def test_rows_to_grid_happy_path_same_genre_still_works():
    """The fix must not have been over-strict: same-genre rows with a real shared
    verifier_digest still build a grid exactly as before."""
    rows = [
        _row("circuit-min-v1", "i0", "m0", 10, verifier_digest="a" * 64),
        _row("circuit-min-v1", "i0", "m1", 12, verifier_digest="a" * 64),
        _row("circuit-min-v1", "i1", "m0", 8, verifier_digest="a" * 64),
        _row("circuit-min-v1", "i1", "m1", 9, verifier_digest="a" * 64),
    ]
    grid, instances, models = rows_to_grid(rows)
    assert grid.shape == (2, 2)
    assert instances == ["i0", "i1"]
    assert models == ["m0", "m1"]
