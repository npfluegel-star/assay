"""Shared test helper: random valid netlists for the differential test and the benchmark.

Not a test file itself (pytest won't collect it -- no test_ prefix), just a generator that
always emits grammar-valid netlists (every operand references something already defined,
matching assay/verify.py's no-forward-ref rule) so the netlists it produces are exactly the
kind of input verify()/evaluate_bitparallel() are meant to accept.
"""

from __future__ import annotations

import random

_BINARY_OPS = ("AND", "OR", "XOR")


def random_netlist(n: int, gate_count: int, seed: int) -> str:
    """A random valid netlist over n inputs with exactly gate_count gate lines, plus a final
    `out = ...` line. Each gate's operands are drawn only from identifiers already defined
    (inputs, constants, or earlier gates) -- so it's always accepted by the grammar."""
    rng = random.Random(seed)
    known: list[str] = [f"x{i}" for i in range(n)] + ["0", "1"]
    lines: list[str] = []
    for g in range(gate_count):
        gid = f"g{g}"
        op = rng.choice(_BINARY_OPS + ("NOT",))
        if op == "NOT":
            a = rng.choice(known)
            lines.append(f"{gid} = NOT {a}")
        else:
            a = rng.choice(known)
            b = rng.choice(known)
            lines.append(f"{gid} = {op} {a} {b}")
        known.append(gid)
    out_ref = rng.choice(known)
    lines.append(f"out = {out_ref}")
    return "\n".join(lines) + "\n"
