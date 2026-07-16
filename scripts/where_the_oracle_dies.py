#!/usr/bin/env python3
"""Empirically measure where SAT-based exact circuit synthesis stops being
able to PROVE the optimum within a sane timeout.

This does not forecast a good puzzle size for the rest of the `assay`
project -- it measures the real solver, on real random instances, and
reports the real wall-clock times. The n at which `proven` collapses is the
n at which the puzzle begins.

Usage:
    python scripts/where_the_oracle_dies.py [--n-min 2] [--n-max 8]
        [--trials 5] [--timeout 20] [--max-gates 12] [--seed 0]
        [--out out/oracle_death.json]

Stops (early) once every trial at some n fails to prove (times out or
exhausts max_gates unproven), having already recorded that n's numbers --
i.e. it reports the cliff, it does not stop before reaching it.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from assay.exact import exact_synthesize  # noqa: E402


def run_sweep(n_min, n_max, trials, timeout, max_gates, seed, solver_name="glucose3"):
    table = []
    for n in range(n_min, n_max + 1):
        n_rows = []
        for trial in range(trials):
            rng = random.Random(f"{seed}-{n}-{trial}")
            tt = [rng.randint(0, 1) for _ in range(1 << n)]
            wall_start = time.time()
            result = exact_synthesize(
                tt, n, max_gates=max_gates, timeout=timeout, solver_name=solver_name
            )
            wall_elapsed = time.time() - wall_start
            row = {
                "n": n,
                "trial": trial,
                "optimal_gate_count": result.optimal_gate_count,
                "proven": result.proven,
                "timed_out": result.timed_out,
                "solver_time_s": round(result.solver_time, 4),
                "wall_time_s": round(wall_elapsed, 4),
                "gate_counts_tried": result.gate_counts_tried,
                "detail": result.detail,
            }
            n_rows.append(row)
            print(
                f"n={n} trial={trial}: proven={result.proven} "
                f"k*={result.optimal_gate_count} timed_out={result.timed_out} "
                f"solver_time={result.solver_time:.3f}s wall={wall_elapsed:.3f}s",
                flush=True,
            )
        table.extend(n_rows)
        proven_count = sum(1 for r in n_rows if r["proven"])
        print(
            f"--- n={n} summary: {proven_count}/{trials} trials proven optimal "
            f"within {timeout}s/level ---",
            flush=True,
        )
        if proven_count == 0:
            print(
                f"--- oracle death observed at n={n}: 0/{trials} trials proven "
                f"within timeout={timeout}s/level, max_gates={max_gates}. Stopping sweep. ---",
                flush=True,
            )
            break
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-min", type=int, default=2)
    ap.add_argument("--n-max", type=int, default=8)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=20.0, help="per-k-level timeout, seconds")
    ap.add_argument("--max-gates", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--solver", type=str, default="glucose3")
    ap.add_argument("--out", type=str, default="out/oracle_death.json")
    args = ap.parse_args()

    start = time.time()
    table = run_sweep(
        args.n_min, args.n_max, args.trials, args.timeout, args.max_gates, args.seed, args.solver
    )
    total = time.time() - start

    os.makedirs(os.path.dirname(args.out), exist_ok=True) if os.path.dirname(args.out) else None
    payload = {
        "params": vars(args),
        "total_wall_time_s": round(total, 2),
        "rows": table,
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {args.out} ({len(table)} rows, {total:.1f}s total)")


if __name__ == "__main__":
    main()
