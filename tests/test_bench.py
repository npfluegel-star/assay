"""Real measured naive-vs-bit-parallel numbers. Nothing here asserts a speedup that wasn't
actually measured in this run -- the numbers are timed live, printed, and only THEN checked."""

from __future__ import annotations

import time

from assay.verify import evaluate_bitparallel, evaluate_naive
from tests._circuits import random_netlist

# Sizes where both the naive O(2^n * gates) reference and the bit-parallel O(gates) evaluator
# are timed. Kept small enough that the naive side still finishes in a reasonable test run --
# the whole point is that bit-parallel does NOT need to be capped this way (see the
# bitparallel-only sizes below).
BOTH_SIZES = (8, 12, 16, 18)

# Sizes only the bit-parallel evaluator is timed at -- this is the regime the naive reference
# is not fit to run in during a test suite (2^22 Python-level iterations), and it's exactly the
# regime the optimization exists for.
BITPARALLEL_ONLY_SIZES = (20, 22)

GATE_COUNT = 40


def _time_once(fn, *args) -> tuple[float, int]:
    t0 = time.perf_counter()
    value = fn(*args)
    return time.perf_counter() - t0, value


def test_bitparallel_beats_naive_and_report_real_numbers():
    netlists = {n: random_netlist(n=n, gate_count=GATE_COUNT, seed=1234 + n) for n in BOTH_SIZES + BITPARALLEL_ONLY_SIZES}

    report = []
    for n in BOTH_SIZES:
        netlist = netlists[n]
        naive_s, naive_result = _time_once(evaluate_naive, netlist, n)
        fast_s, fast_result = _time_once(evaluate_bitparallel, netlist, n)
        assert naive_result == fast_result, f"result mismatch at n={n}"
        speedup = naive_s / fast_s if fast_s > 0 else float("inf")
        report.append((n, naive_s, fast_s, speedup))

    for n in BITPARALLEL_ONLY_SIZES:
        netlist = netlists[n]
        fast_s, _ = _time_once(evaluate_bitparallel, netlist, n)
        report.append((n, None, fast_s, None))

    print(f"\n{'n':>4} {'2^n rows':>12} {'naive (s)':>12} {'bitparallel (s)':>16} {'speedup':>10}")
    for n, naive_s, fast_s, speedup in report:
        rows = 1 << n
        naive_str = f"{naive_s:.4f}" if naive_s is not None else "  (skipped)"
        speedup_str = f"{speedup:.1f}x" if speedup is not None else "n/a"
        print(f"{n:>4} {rows:>12} {naive_str:>12} {fast_s:>16.6f} {speedup_str:>10}")

    # Only assert on rows that were actually measured on both sides, and only where naive's
    # cost (2^n * gates Python-level steps) is large enough for the comparison to be meaningful
    # rather than noise -- n=8 (256 rows) is dominated by fixed overhead on both sides.
    measured = [(n, naive_s, fast_s, sp) for n, naive_s, fast_s, sp in report if naive_s is not None]
    for n, naive_s, fast_s, speedup in measured:
        if n >= 12:
            assert fast_s < naive_s, f"expected bit-parallel to beat naive at n={n}, got fast={fast_s} naive={naive_s}"
