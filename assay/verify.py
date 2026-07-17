"""assay's exhaustive circuit verifier.

STANCE: performance. This is the hot path — it runs over ALL 2^n inputs, for every candidate
netlist, at every rung of a price ladder, across many instances. A naive per-assignment loop
is O(2^n * gate_count) *Python-level* interpreter steps. That does not scale past small n and
it is exactly what would cap how far up n this whole project stays measurable.

The optimization: represent each wire as a single 2^n-bit Python integer (arbitrary precision)
-- column i of the truth table across all assignments simultaneously. AND/OR/XOR/NOT become one
big-int op per gate, evaluating every one of the 2^n rows at once. Input x_j's column is a fixed
bit pattern computed in closed form (no python-level loop over 2^n at all). This turns
O(2^n * gate_count) into O(gate_count) big-int ops (each op costs O(2^n / 64) machine words under
the hood, done in C, not in the Python interpreter loop). tests/test_bench.py measures the real
win; see the numbers reported there rather than trusting this docstring.

Reused from keel's execution-grounded verifier contract (keel/keel/verifier.py, keel/keel/exec.py):
  - a single small frozen result dataclass returned from one entrypoint (keel: Verdict/RunResult;
    here: VerifyResult) instead of raising exceptions out to the caller.
  - fail-closed by construction: every reject path returns correct=False with a `reason` string;
    nothing returns correct=True from inside an `except` clause, on a timeout, or on an
    unrecognized construct. keel's exec.run() never lets a timeout or stray exception read as
    `ok=True`; verify() applies the same rule to timeouts and to malformed/adversarial netlists.
  - a wall-clock deadline enforced the same way keel's exec.run() enforces a subprocess timeout
    (there it's subprocess.run(timeout=...); here, since a single evaluation is one pass over an
    already-parsed gate list with no subprocess to bound, it's a periodic time.monotonic() check).
  - no bare `except: pass` anywhere on the accept path -- the outermost except in verify() is
    narrow in intent (fail closed on *anything* unexpected) but always returns a reason, never
    silently swallows.

Fail-closed is a hard requirement independent of speed: allowlist the valid grammar, reject
everything else. See the REJECT list in verify()'s docstring.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

VERIFIER_VERSION = "assay-verify/0.1.0"

# Safety ceilings -- these exist so "oversized n or netlist" has a concrete, allowlisted meaning
# rather than an unbounded resource sink.
#
# MAX_N=26 is a structural ceiling (2^26-bit truth tables, ~8MB per wire), NOT a performance
# claim -- measured, n=26 is NOT generously in-bounds for a p0 hot path: a single
# evaluate_bitparallel pass at n=26 takes ~5.4s, and verify()'s two-pass determinism check
# (evaluated twice, see verify()'s docstring) actually exceeds DEFAULT_TIMEOUT_S=10.0 and times
# out (~11s measured) against the trivial 1-gate circuit. The real measured comfortable window
# for verify() against DEFAULT_TIMEOUT_S is n <= ~22 (n=22: ~0.28s single pass). Treat n in
# 23..26 as accepted-but-slow, not "in-bounds"; a caller running many instances at that size
# should raise timeout or drop MAX_N rather than trust this ceiling as a performance budget.
MAX_N = 26
MAX_GATES = 200_000
DEFAULT_TIMEOUT_S = 10.0

_GATE_LINE = re.compile(r"^(g[0-9]+) = ([A-Za-z][A-Za-z0-9_]*)\s*(.*)$")
_OUT_LINE = re.compile(r"^out = (\S+)$")
_OPERAND = re.compile(r"^(g[0-9]+|x[0-9]+|[01])$")

_ARITY = {"AND": 2, "OR": 2, "XOR": 2, "NOT": 1}


class RejectError(Exception):
    """Internal control-flow for a structural rejection. Always caught inside verify() and
    turned into a VerifyResult(correct=False, ...) -- never allowed to escape to the caller."""


@dataclass(frozen=True)
class VerifyResult:
    correct: bool
    gate_count: int
    reason: str


def _column(j: int, n: int) -> int:
    """The 2^n-bit column vector for input x_j: bit i of the result is bit j of i, for every
    assignment i in [0, 2^n). Closed-form -- no Python-level loop over the 2^n rows.

    Construction: one period is `2^j` zero-bits followed by `2^j` one-bits (width 2^(j+1)),
    tiled across the full 2^n-bit width. Tiling a k-bit block to width `total` (an exact
    multiple of k) is `block * ((2^total - 1) // (2^k - 1))` -- repeated-block multiplication,
    one big-int multiply instead of 2^n/2^(j+1) Python-level repeats.
    """
    half = 1 << j
    period = half << 1
    total_bits = 1 << n
    block = ((1 << half) - 1) << half  # zeros in the low half, ones in the high half
    period_mask = (1 << period) - 1
    total_mask = (1 << total_bits) - 1
    return block * (total_mask // period_mask)


def _parse(netlist: str, n: int):
    """Allowlist parse + structural validation. Returns (gate_defs, out_ref).

    gate_defs is an ordered list of (gate_id, op, operand_tuple). Every operand is checked
    against the set of identifiers already known at that point in the file -- since gates are
    only ever added to `known` *after* being fully validated, a self-reference or a reference to
    a gate defined later in the file is structurally indistinguishable from "undefined", and is
    rejected as such. That is also why no *cycle* can ever form: nothing can reference a gate
    id before that id exists in `known`, so there is no back-edge available to close one with.
    """
    lines = [ln.strip() for ln in netlist.splitlines()]
    lines = [ln for ln in lines if ln]  # blank lines are the only thing allowed to vanish silently
    if not lines:
        raise RejectError("empty or unparseable netlist")

    known = {f"x{i}" for i in range(n)} | {"0", "1"}
    gate_defs: list[tuple[str, str, tuple]] = []
    out_ref = None

    for line in lines:
        if out_ref is not None:
            raise RejectError(f"out must be the final line; trailing line found: {line!r}")

        m_out = _OUT_LINE.match(line)
        if m_out:
            ref = m_out.group(1)
            if not _OPERAND.match(ref):
                raise RejectError(f"out references an invalid operand token: {ref!r}")
            if ref not in known:
                raise RejectError(f"out references an undefined or forward reference: {ref!r}")
            out_ref = ref
            continue

        m = _GATE_LINE.match(line)
        if not m:
            raise RejectError(f"malformed or unparseable line: {line!r}")
        gid, op, rest = m.groups()

        if op not in _ARITY:
            raise RejectError(f"unknown gate op: {op!r} in line {line!r}")

        operands = tuple(rest.split())
        if len(operands) != _ARITY[op]:
            raise RejectError(
                f"wrong operand count for {op}: expected {_ARITY[op]}, got {len(operands)} in {line!r}"
            )

        if gid in known:
            raise RejectError(f"duplicate gate id: {gid!r}")

        for operand in operands:
            if not _OPERAND.match(operand):
                raise RejectError(f"invalid operand token: {operand!r}")
            if operand not in known:
                raise RejectError(f"undefined or forward reference: {operand!r}")

        gate_defs.append((gid, op, operands))
        known.add(gid)

        if len(gate_defs) > MAX_GATES:
            raise RejectError(f"oversized netlist: exceeds {MAX_GATES} gates")

    if out_ref is None:
        raise RejectError("missing out line")

    return gate_defs, out_ref


def _evaluate(gate_defs, out_ref: str, n: int, deadline: float) -> int:
    """One bit-parallel pass: O(gate_count) big-int ops, each op covering all 2^n rows at once."""
    total_bits = 1 << n
    full_mask = (1 << total_bits) - 1
    values: dict[str, int] = {f"x{i}": _column(i, n) for i in range(n)}
    values["0"] = 0
    values["1"] = full_mask

    for count, (gid, op, operands) in enumerate(gate_defs):
        if count % 256 == 0 and time.monotonic() > deadline:
            raise RejectError("timeout")
        if op == "NOT":
            (a,) = operands
            values[gid] = (~values[a]) & full_mask  # mask required -- unmasked ~ silently corrupts
        elif op == "AND":
            a, b = operands
            values[gid] = values[a] & values[b]
        elif op == "OR":
            a, b = operands
            values[gid] = values[a] | values[b]
        elif op == "XOR":
            a, b = operands
            values[gid] = values[a] ^ values[b]
        else:  # pragma: no cover -- _parse already rejects unknown ops before we get here
            raise RejectError(f"unknown gate op: {op!r}")

    return values[out_ref] & full_mask


def evaluate_bitparallel(netlist: str, n: int, timeout: float | None = None) -> int:
    """Return the raw 2^n-bit truth table the netlist computes. Raises RejectError on a
    malformed netlist or timeout -- this is the un-wrapped evaluator, used by verify() and by
    the differential test / benchmark; it is not itself the fail-closed public contract.

    timeout defaults to None so DEFAULT_TIMEOUT_S is read from the module namespace at CALL
    time, not captured into the signature at def time -- same bug class already found and
    fixed for MAX_GATES in this module (_parse reads MAX_GATES as a global rather than a
    captured default), applied here too so patching DEFAULT_TIMEOUT_S in a test actually takes
    effect instead of silently doing nothing.
    """
    if timeout is None:
        timeout = DEFAULT_TIMEOUT_S
    gate_defs, out_ref = _parse(netlist, n)
    deadline = time.monotonic() + timeout
    return _evaluate(gate_defs, out_ref, n, deadline)


def evaluate_naive(netlist: str, n: int) -> int:
    """Reference implementation: one Python-level pass per assignment, O(2^n * gate_count).
    Exists ONLY to be checked against evaluate_bitparallel in the differential test and the
    benchmark -- never on the hot path. Deliberately dumb: no bit tricks, no memoization beyond
    a per-assignment dict, so it can't share a bug with the optimized path."""
    gate_defs, out_ref = _parse(netlist, n)
    total_bits = 1 << n
    result = 0
    for i in range(total_bits):
        values: dict[str, int] = {f"x{j}": (i >> j) & 1 for j in range(n)}
        values["0"] = 0
        values["1"] = 1
        for gid, op, operands in gate_defs:
            if op == "NOT":
                (a,) = operands
                values[gid] = 1 - values[a]
            elif op == "AND":
                a, b = operands
                values[gid] = values[a] & values[b]
            elif op == "OR":
                a, b = operands
                values[gid] = values[a] | values[b]
            elif op == "XOR":
                a, b = operands
                values[gid] = values[a] ^ values[b]
        if values[out_ref]:
            result |= 1 << i
    return result


def verify(netlist: str, truth_table: int, n: int, timeout: float | None = None) -> VerifyResult:
    """Exhaustive verification over all 2^n input assignments, evaluated bit-parallel.

    Fail-closed. REJECTs (all return correct=False, gate_count=0 unless noted, with a reason):
      - malformed / unparseable line
      - unknown gate op
      - wrong operand count
      - undefined reference or forward reference (this also structurally rejects cycles --
        see _parse's docstring)
      - duplicate gate id
      - missing out line / out not the final line / more than one out line
      - oversized n or oversized netlist (gate_count > MAX_GATES)
      - invalid truth_table for the given n
      - timeout (checked periodically against a wall-clock deadline)
      - non-determinism: the netlist is evaluated twice; if the two results disagree, REJECT
        (gate_count is reported in this branch since parsing did succeed)

    No path returns correct=True on an exception, a timeout, or an unrecognized construct.

    timeout defaults to None so DEFAULT_TIMEOUT_S is read from the module namespace at CALL
    time rather than captured into the signature at def time -- same reasoning as
    evaluate_bitparallel above. Low severity on its own (timeout only ever REJECTs, so a stale
    captured default can only make verify() reject less eagerly, never accept something it
    shouldn't) but it made DEFAULT_TIMEOUT_S unfalsifiable under patch.object(), which is the
    actual defect: a guard nothing can test is not a guard.
    """
    if timeout is None:
        timeout = DEFAULT_TIMEOUT_S
    try:
        if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n > MAX_N:
            return VerifyResult(False, 0, f"oversized or invalid n: {n!r} (must be 1..{MAX_N})")

        total_bits = 1 << n
        full_mask = (1 << total_bits) - 1
        if not isinstance(truth_table, int) or isinstance(truth_table, bool) or truth_table < 0:
            return VerifyResult(False, 0, "invalid truth table: must be a non-negative int")
        if truth_table.bit_length() > total_bits:
            return VerifyResult(False, 0, f"invalid truth table: exceeds {total_bits} bits for n={n}")

        gate_defs, out_ref = _parse(netlist, n)
        gate_count = len(gate_defs)

        deadline = time.monotonic() + timeout
        result_1 = _evaluate(gate_defs, out_ref, n, deadline)
        result_2 = _evaluate(gate_defs, out_ref, n, deadline)
        if result_1 != result_2:
            return VerifyResult(False, gate_count, "non-deterministic evaluation -- rejected")

        if result_1 != (truth_table & full_mask):
            return VerifyResult(
                False, gate_count, "netlist output does not match truth table on all 2^n inputs"
            )

        return VerifyResult(True, gate_count, "exhaustively verified: output matches on all 2^n inputs")

    except RejectError as e:
        return VerifyResult(False, 0, str(e))
    except Exception as e:  # noqa: BLE001 -- fail closed on literally anything unforeseen
        return VerifyResult(False, 0, f"internal error, rejected fail-closed: {type(e).__name__}: {e}")
