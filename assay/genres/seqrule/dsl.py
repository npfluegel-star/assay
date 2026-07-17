"""Genre B's DSL: ~38 parameterized ops over short integer sequences, composable to depth <= 3.

Genre B is decoy rule-induction: given a handful of (input, output) example sequences produced
by some hidden Program, recover a Program consistent with the examples. A brute-force enumerator
over this DSL always solves it -- that is deliberate, not a gap. Genre B is the POSITIVE CONTROL:
the enumerator's ablation delta must land at exactly zero (it enumerates every candidate; it has
nothing to fixate on), and that zero is what calibrates the primary genre's numbers.

Depth is capped at 3 -- not 3-4 -- because depth 4 pushes the enumeration budget (op_count**4)
past what a handful of examples could plausibly pin down; a rule nobody could induce from a small
example set gives this instrument nothing to measure. See semantics.py for why raw program
uniqueness is the wrong predicate to build ON TOP of this module: the DSL below is deliberately
redundant (map_add(0) == identity, reverse . reverse == identity, sort . sort == sort, take(k)
beyond a sequence's length == identity, ...) and semantics.py's behavior quotient exists to
collapse those syntactic twins to their distinct underlying functions.

Design:
  - `Op` is a flat (family, params) pair -- no operator carries any state beyond its own
    parameters, and every op is drawn from a fixed enumerated allowlist (`ALL_OPS`), never
    constructed ad hoc from arbitrary strings/ints. This is what makes `apply()` able to fail
    closed on a malformed Program (unknown family, or a param outside that family's declared
    range) while still never raising on any well-formed Program, at any input sequence -- see
    apply()'s docstring for the exact edge-case semantics that are DEFINED here rather than left
    to Python's slicing/modulo behavior to decide by accident.
  - A `Program` is a flat tuple of `Op` (applied left to right); there is no tree structure, so
    `length(prog)` -- the DSL-node count that makes "D is shorter than R" a well-formed claim --
    is exactly `len(prog)`.
  - `enumerate_programs(max_depth)` is the naive, exhaustive, no-dedup enumerator: it yields
    every tuple of 1..max_depth ops drawn from ALL_OPS, in a fixed deterministic order. It is
    intentionally naive -- semantic collapse is semantics.py's job, not this module's.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterator, Sequence

# ---------------------------------------------------------------------------
# Op families and their parameter ranges.
#
# Each family maps to a tuple of valid parameter-tuples (empty tuple `()` for a zero-arity
# family). This single dict is the ONE allowlist ALL_OPS is built from and apply() validates
# against -- there is no second place a family's valid params are declared, so the two can never
# drift apart.
# ---------------------------------------------------------------------------

_MAP_ADD_VALUES = tuple(range(-5, 6))          # -5..5 inclusive -- 11 values (includes 0, the
                                                # identity case, on purpose: it's exactly the
                                                # kind of syntactic-twin redundancy semantics.py
                                                # exists to collapse, not a mistake to avoid).
_MAP_MUL_VALUES = (2, 3, 4, 5)                  # 4 values -- 1 and negatives excluded deliberately
                                                # (map_mul(1) is another free identity twin; a
                                                # negative multiplier is representable as
                                                # map_mul(k) composed with later ops instead, and
                                                # keeping this family strictly >=2 keeps its
                                                # semantics unambiguous: always non-shrinking in
                                                # magnitude, never sign-flipping).
_FILTER_CMP_VALUES = (-2, -1, 0, 1, 2)          # 5 values, shared by filter_gt and filter_lt
_TAKE_DROP_VALUES = (1, 2, 3)                   # 3 values, shared by take and drop

_FAMILY_PARAM_SETS: dict[str, tuple[tuple[int, ...], ...]] = {
    "map_add": tuple((c,) for c in _MAP_ADD_VALUES),
    "map_mul": tuple((c,) for c in _MAP_MUL_VALUES),
    "filter_even": ((),),
    "filter_odd": ((),),
    "filter_gt": tuple((c,) for c in _FILTER_CMP_VALUES),
    "filter_lt": tuple((c,) for c in _FILTER_CMP_VALUES),
    "reverse": ((),),
    "sort_asc": ((),),
    "sort_desc": ((),),
    "take": tuple((k,) for k in _TAKE_DROP_VALUES),
    "drop": tuple((k,) for k in _TAKE_DROP_VALUES),
    "select_even_idx": ((),),   # index-conditional: keep elements at positions 0, 2, 4, ...
    "select_odd_idx": ((),),    # index-conditional: keep elements at positions 1, 3, 5, ...
}


@dataclass(frozen=True)
class Op:
    """One DSL operator instance: a family name plus its (possibly empty) parameter tuple.

    Equality/hashing are the dataclass-derived structural ones (frozen -> hashable), which is
    exactly what enumerate_programs and the semantic quotient need: two Op values with the same
    (name, params) ARE the same op, full stop.
    """

    name: str
    params: tuple[int, ...] = ()


def _build_all_ops() -> tuple[Op, ...]:
    ops: list[Op] = []
    for name, param_sets in _FAMILY_PARAM_SETS.items():
        for params in param_sets:
            ops.append(Op(name, params))
    return tuple(ops)


#: Every op this DSL exposes, in a fixed deterministic order (insertion order of
#: _FAMILY_PARAM_SETS, which is itself a literal dict -- stable across runs and Python versions).
ALL_OPS: tuple[Op, ...] = _build_all_ops()

#: The real, measured op count -- report this, don't estimate it.
OP_COUNT: int = len(ALL_OPS)

Program = tuple[Op, ...]


# ---------------------------------------------------------------------------
# Op semantics. Every function below is total over tuple[int, ...] -> tuple[int, ...]: it never
# raises, on any input tuple including the empty one. The two families that touch Python's
# slicing (take/drop) rely on slicing's own clamping behavior, called out explicitly rather than
# left implicit -- see apply()'s docstring.
# ---------------------------------------------------------------------------


def _f_map_add(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    (c,) = params
    return tuple(x + c for x in seq)


def _f_map_mul(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    (c,) = params
    return tuple(x * c for x in seq)


def _f_filter_even(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x for x in seq if x % 2 == 0)


def _f_filter_odd(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x for x in seq if x % 2 != 0)


def _f_filter_gt(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    (c,) = params
    return tuple(x for x in seq if x > c)


def _f_filter_lt(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    (c,) = params
    return tuple(x for x in seq if x < c)


def _f_reverse(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(reversed(seq))


def _f_sort_asc(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(seq))


def _f_sort_desc(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(seq, reverse=True))


def _f_take(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    # DEFINED semantics, not an accident of Python: take(k) keeps the first k elements; if k
    # exceeds len(seq) the result is the whole sequence unchanged (take(5) on a length-4
    # sequence == identity). Slicing already implements exactly this clamp, so it is used
    # directly -- but the clamp is the intended contract, called out here, not something that
    # merely happens to fall out of slice syntax.
    (k,) = params
    return tuple(seq[:k])


def _f_drop(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    # DEFINED semantics: drop(k) removes the first k elements; if k exceeds len(seq) the result
    # is the empty tuple, never an error.
    (k,) = params
    return tuple(seq[k:])


def _f_select_even_idx(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x for i, x in enumerate(seq) if i % 2 == 0)


def _f_select_odd_idx(seq: tuple[int, ...], params: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x for i, x in enumerate(seq) if i % 2 == 1)


_FAMILY_FUNCS = {
    "map_add": _f_map_add,
    "map_mul": _f_map_mul,
    "filter_even": _f_filter_even,
    "filter_odd": _f_filter_odd,
    "filter_gt": _f_filter_gt,
    "filter_lt": _f_filter_lt,
    "reverse": _f_reverse,
    "sort_asc": _f_sort_asc,
    "sort_desc": _f_sort_desc,
    "take": _f_take,
    "drop": _f_drop,
    "select_even_idx": _f_select_even_idx,
    "select_odd_idx": _f_select_odd_idx,
}

assert set(_FAMILY_FUNCS) == set(_FAMILY_PARAM_SETS), "every declared family must have a handler"


def _validate_op(op: Op) -> None:
    """Fail-closed allowlist check: op.name must be a known family, and op.params must be
    exactly one of that family's declared valid parameter tuples. Anything else raises --
    silently coercing or ignoring a malformed op would let an attacker- or bug-produced Program
    execute with undefined semantics, which is exactly what this guards against."""
    if not isinstance(op, Op):
        raise TypeError(f"expected an Op instance, got {type(op).__name__}")
    param_sets = _FAMILY_PARAM_SETS.get(op.name)
    if param_sets is None:
        raise ValueError(f"unknown op family {op.name!r} -- not in the DSL allowlist")
    if op.params not in param_sets:
        raise ValueError(
            f"op {op.name!r} params {op.params!r} not in the declared valid set for this family"
        )


def _validate_program(prog: Program) -> None:
    if not isinstance(prog, tuple):
        raise TypeError(f"expected a Program (tuple of Op), got {type(prog).__name__}")
    for op in prog:
        _validate_op(op)


def apply(prog: Program, seq: Sequence[int]) -> tuple[int, ...]:
    """Apply `prog`'s ops left to right to `seq`. Never raises for a well-formed Program on any
    input sequence, including the empty tuple -- every op family above is total. Raises
    TypeError/ValueError only when `prog` itself is malformed (unknown op family, out-of-range
    params, or not a tuple of Op at all): fail-closed on the *program*, never on the *data*."""
    _validate_program(prog)
    result: tuple[int, ...] = tuple(int(x) for x in seq)
    for op in prog:
        result = _FAMILY_FUNCS[op.name](result, op.params)
    return result


def length(prog: Program) -> int:
    """DSL-node count. Programs here are a flat sequence of ops (no tree structure), so this is
    exactly len(prog) -- but it is exposed as a named function because it is the quantity that
    defines "the decoy rule D is *shorter* than the induced rule R", and that comparison must be
    exact, not an estimate."""
    _validate_program(prog)
    return len(prog)


def _render_op(op: Op) -> str:
    if not op.params:
        return op.name
    return f"{op.name}({', '.join(str(p) for p in op.params)})"


def render(prog: Program) -> str:
    """Human/LLM-readable rendering of a Program as a left-to-right pipeline, e.g.
    'seq |> map_add(3) |> filter_even |> take(2)'. This is the form the DSL gets stated in when
    a prompt needs to show it."""
    _validate_program(prog)
    if not prog:
        return "seq  # identity (empty program)"
    return "seq |> " + " |> ".join(_render_op(op) for op in prog)


def enumerate_programs(max_depth: int) -> Iterator[Program]:
    """Yield every Program of length 1..max_depth over ALL_OPS, in a fixed deterministic order
    (depth ascending; within a depth, itertools.product's lexicographic order over ALL_OPS).
    Deliberately naive/exhaustive -- no dedup, no semantic awareness. That is the point: this is
    the raw enumeration budget semantics.quotient() collapses, not a smart search."""
    if not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError(f"max_depth must be a positive int, got {max_depth!r}")
    if max_depth > 3:
        raise ValueError(
            f"max_depth={max_depth} exceeds this DSL's composable depth budget of 3 "
            "(see module docstring: depth 4 blows the enumeration budget)"
        )
    for depth in range(1, max_depth + 1):
        yield from itertools.product(ALL_OPS, repeat=depth)
