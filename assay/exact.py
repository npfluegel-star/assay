"""SAT-based exact circuit synthesis.

Answers: "does an n-input circuit with EXACTLY k gates, over the basis
{AND, OR, XOR} (2-input) and {NOT} (1-input), with constants 0/1 available
as operands, compute this truth table?" -- encoded as CNF and handed to a
SAT solver. k is swept upward from 0; the first k that is SAT is the
*proven* optimum, because every smaller k was shown UNSAT first.

This is the classical "Boolean chain" / straight-line-program synthesis
encoding (see Knuth TAOCP 7.1.2, and the SAT-based exact synthesis
literature, e.g. Kojevnikov & Kulikov & Yaroslavtsev 2009). Each gate g
picks:
  - a type in {AND, OR, XOR, NOT}  (one-hot)
  - two operand signals sel1, sel2 drawn from {const 0, const 1,
    x0..x{n-1}, g0..g{g-1}}  (one-hot each; sel1 <= sel2 in a fixed
    enumeration order to kill the AND/OR/XOR commutative-operand
    symmetry, and sel2 forced == sel1 for NOT gates)
For every row of the truth table (every one of the 2^n input
assignments) and every gate, a "reified" clause set forces the gate's
per-row output variable to equal the selected operation applied to its
selected operands' per-row values -- constants are folded in directly,
gate-valued operands go through their own per-row variable.

The circuit's output is itself a selector over the same signal universe
(consts, inputs, gates), so k=0 solutions (the output is a bare input or
constant) fall out for free.

`proven` is only ever True when both the k-1 UNSAT and the k SAT calls
completed inside the wall-clock timeout. A timeout at any level makes the
whole call inconclusive (`proven=False`); the returned gate count, if any,
is an upper bound, never a claimed optimum.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from itertools import product

from pysat.formula import IDPool
from pysat.solvers import Solver

GATE_TYPES = ("AND", "OR", "XOR", "NOT")
# NOTE: as of python-sat 1.9.dev5, CaDiCaL's `interrupt()`/`solve_limited()`
# raise NotImplementedError -- and because that call happens on a background
# Timer thread, the exception is silently swallowed by Python's default
# thread-exception hook rather than propagating. The practical effect: a
# wall-clock timeout against a CaDiCaL backend does NOT stop the solve; it
# just runs to natural completion. That is exactly the "timeout masquerading
# as proof" failure mode this module exists to avoid, so CaDiCaL is
# deliberately excluded from the default/fallback list. glucose3, glucose4
# and minisat22 were verified (see tests) to actually honor interrupt().
DEFAULT_SOLVER = "glucose3"
FALLBACK_SOLVERS = ("glucose3", "glucose4", "minisat22")

_NO_LIT = object()      # constant operand already agrees with this row -> no literal needed
_IMPOSSIBLE = object()  # constant operand disagrees with this row -> this row can never fire


@dataclass
class ExactResult:
    n: int
    optimal_gate_count: int | None
    netlist: str | None
    proven: bool
    solver_time: float
    timed_out: bool
    gate_counts_tried: list = field(default_factory=list)
    detail: str = ""


def _apply(gate_type, b1, b2):
    if gate_type == "AND":
        return b1 & b2
    if gate_type == "OR":
        return b1 | b2
    if gate_type == "XOR":
        return b1 ^ b2
    if gate_type == "NOT":
        return 1 - b1
    raise ValueError(gate_type)


def _cond_lit(val, bit):
    """Literal that must be FALSE for `val` to equal `bit` on this row (used as
    part of the antecedent of an implication clause). Returns _NO_LIT if val is
    a constant that already equals bit (nothing to encode), _IMPOSSIBLE if val
    is a constant that can never equal bit (this whole row-combo is vacuous)."""
    if isinstance(val, bool):
        return _NO_LIT if int(val) == bit else _IMPOSSIBLE
    return -val if bit == 1 else val


def _out_lit(var, bit):
    return var if bit == 1 else -var


def _signal_name(sig):
    kind, idx = sig
    if kind == "const":
        return str(idx)
    if kind == "in":
        return f"x{idx}"
    return f"g{idx}"


def _gate_domain(n, g_index):
    """Signals available as an operand to gate g_index (0-based): constants,
    all primary inputs, and every gate defined strictly before g_index."""
    dom = [("const", 0), ("const", 1)]
    dom += [("in", j) for j in range(n)]
    dom += [("gate", gp) for gp in range(g_index)]
    return dom


class _Encoder:
    """Builds the CNF for a fixed (n, k) instance."""

    def __init__(self, n, k):
        self.n = n
        self.k = k
        self.pool = IDPool()
        self.domain = [_gate_domain(n, g) for g in range(k)]
        self.out_domain = [("const", 0), ("const", 1)] + [("in", j) for j in range(n)] + [
            ("gate", g) for g in range(k)
        ]
        self.type_var = {}
        self.sel1_var = {}
        self.sel2_var = {}
        self.out_sel_var = {}
        self.gate_val = {}
        self.cnf = []
        self._alloc_vars()

    def _v(self, *key):
        return self.pool.id(key)

    def _alloc_vars(self):
        n, k = self.n, self.k
        for g in range(k):
            for t in GATE_TYPES:
                self.type_var[(g, t)] = self._v("type", g, t)
            for sig in self.domain[g]:
                self.sel1_var[(g, sig)] = self._v("sel1", g, sig)
                self.sel2_var[(g, sig)] = self._v("sel2", g, sig)
        for sig in self.out_domain:
            self.out_sel_var[sig] = self._v("outsel", sig)
        for g in range(k):
            for row in range(1 << n):
                self.gate_val[(g, row)] = self._v("gval", g, row)

    def _exactly_one(self, vs):
        vs = list(vs)
        self.cnf.append(list(vs))
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                self.cnf.append([-vs[i], -vs[j]])

    def _val_ref(self, sig, row):
        """Either a Python bool (constant / input under this row) or a pysat
        variable id (gate-valued operand)."""
        kind, idx = sig
        if kind == "const":
            return bool(idx)
        if kind == "in":
            return bool((row >> idx) & 1)
        return self.gate_val[(idx, row)]

    def build(self, truth_table):
        n, k = self.n, self.k
        rows = 1 << n
        assert len(truth_table) == rows, (
            f"truth table has {len(truth_table)} bits, expected 2^{n}={rows}"
        )

        for g in range(k):
            dom = self.domain[g]
            idx_of = {sig: i for i, sig in enumerate(dom)}
            self._exactly_one(self.type_var[(g, t)] for t in GATE_TYPES)
            self._exactly_one(self.sel1_var[(g, sig)] for sig in dom)
            self._exactly_one(self.sel2_var[(g, sig)] for sig in dom)

            # commutative-operand symmetry break: sel1's domain-index <= sel2's
            for s1 in dom:
                for s2 in dom:
                    if idx_of[s1] > idx_of[s2]:
                        self.cnf.append([-self.sel1_var[(g, s1)], -self.sel2_var[(g, s2)]])

            # NOT is unary: pin sel2 == sel1 so the single operand is unambiguous
            not_var = self.type_var[(g, "NOT")]
            for sig in dom:
                s1v, s2v = self.sel1_var[(g, sig)], self.sel2_var[(g, sig)]
                self.cnf.append([-not_var, -s1v, s2v])
                self.cnf.append([-not_var, -s2v, s1v])

            # per-row semantics
            for row in range(rows):
                out_var = self.gate_val[(g, row)]
                for i1, s1 in enumerate(dom):
                    for i2, s2 in enumerate(dom):
                        if i1 > i2:
                            continue  # excluded by the symmetry break above
                        val1 = self._val_ref(s1, row)
                        val2 = self._val_ref(s2, row)
                        for t in GATE_TYPES:
                            if t == "NOT" and s1 != s2:
                                continue
                            assumption = [
                                -self.sel1_var[(g, s1)],
                                -self.sel2_var[(g, s2)],
                                -self.type_var[(g, t)],
                            ]
                            free = []
                            if not isinstance(val1, bool):
                                free.append("a")
                            if t != "NOT" and not isinstance(val2, bool):
                                free.append("b")
                            for combo in product((0, 1), repeat=len(free)):
                                bits = dict(zip(free, combo))
                                b1 = int(val1) if isinstance(val1, bool) else bits["a"]
                                if t == "NOT":
                                    b2 = 0
                                else:
                                    b2 = int(val2) if isinstance(val2, bool) else bits["b"]
                                cond = []
                                l1 = _cond_lit(val1, b1)
                                if l1 is _IMPOSSIBLE:
                                    continue
                                if l1 is not _NO_LIT:
                                    cond.append(l1)
                                if t != "NOT":
                                    l2 = _cond_lit(val2, b2)
                                    if l2 is _IMPOSSIBLE:
                                        continue
                                    if l2 is not _NO_LIT:
                                        cond.append(l2)
                                desired = _apply(t, b1, b2)
                                self.cnf.append(assumption + cond + [_out_lit(out_var, desired)])

        self._exactly_one(self.out_sel_var[sig] for sig in self.out_domain)

        for sig in self.out_domain:
            for row in range(rows):
                desired = int(truth_table[row])
                val = self._val_ref(sig, row)
                if isinstance(val, bool):
                    if int(val) != desired:
                        self.cnf.append([-self.out_sel_var[sig]])
                        break  # this output choice is dead for every row; one clause suffices
                else:
                    self.cnf.append([-self.out_sel_var[sig], _out_lit(val, desired)])

        return self.cnf

    def decode(self, model):
        true_lits = set(l for l in model if l > 0)

        def is_true(var):
            return var in true_lits

        lines = []
        for g in range(self.k):
            dom = self.domain[g]
            gtype = next(t for t in GATE_TYPES if is_true(self.type_var[(g, t)]))
            s1 = next(sig for sig in dom if is_true(self.sel1_var[(g, sig)]))
            if gtype == "NOT":
                lines.append(f"g{g} = NOT {_signal_name(s1)}")
            else:
                s2 = next(sig for sig in dom if is_true(self.sel2_var[(g, sig)]))
                lines.append(f"g{g} = {gtype} {_signal_name(s1)} {_signal_name(s2)}")
        out_sig = next(sig for sig in self.out_domain if is_true(self.out_sel_var[sig]))
        lines.append(f"out = {_signal_name(out_sig)}")
        return "\n".join(lines) + "\n"


def _open_solver(solver_name):
    if solver_name is not None:
        return Solver(name=solver_name), solver_name
    for name in FALLBACK_SOLVERS:
        try:
            return Solver(name=name), name
        except Exception:
            continue
    raise RuntimeError("no usable SAT backend found in python-sat")


def _solve_k(truth_table, n, k, timeout, solver_name):
    """Returns (sat: bool, model: list[int] | None, elapsed: float, timed_out: bool)."""
    encoder = _Encoder(n, k)
    cnf = encoder.build(truth_table)
    solver, resolved_name = _open_solver(solver_name)
    try:
        solver.append_formula(cnf)
        timer = None
        interrupt_broken = []  # populated from the timer thread if interrupt() is a no-op
        if timeout is not None and timeout > 0:
            def _fire():
                try:
                    solver.interrupt()
                except NotImplementedError:
                    interrupt_broken.append(True)

            timer = threading.Timer(timeout, _fire)
            timer.daemon = True
            timer.start()
        start = time.time()
        result = solver.solve_limited(expect_interrupt=True)
        elapsed = time.time() - start
        if timer is not None:
            timer.cancel()
        if interrupt_broken:
            # The timer fired (timeout genuinely elapsed) but the backend
            # could not honor the interrupt -- solve() kept running past the
            # requested budget. Reporting whatever it eventually returned as
            # "within timeout" would be exactly the dishonest-proof failure
            # mode this module must avoid, so fail loudly instead.
            raise RuntimeError(
                f"solver backend '{resolved_name}' does not support wall-clock "
                f"interrupt (timeout could not be enforced) -- use one of "
                f"{FALLBACK_SOLVERS} instead"
            )
        if result is None:
            solver.clear_interrupt()
            return False, None, elapsed, True
        if result:
            model = solver.get_model()
            return True, encoder.decode(model), elapsed, False
        return False, None, elapsed, False
    finally:
        solver.delete()


def exact_synthesize(truth_table, n, max_gates=8, timeout=30.0, solver_name=DEFAULT_SOLVER):
    """Sweep k = 0, 1, ..., max_gates. First SAT is the proven optimum (every
    smaller k was UNSAT). A timeout at any level makes the result
    inconclusive: proven=False, and any gate count returned is an upper
    bound, not a claim of optimality.

    Args:
        truth_table: sequence of 2^n bits (0/1), truth_table[row] is the
            output for the input assignment whose bit j is (row >> j) & 1.
        n: number of primary inputs.
        max_gates: largest k to try before giving up (a proven lower bound,
            not a timeout, if every k in range is UNSAT within timeout).
        timeout: wall-clock seconds allotted to *each* k-level SAT/UNSAT call.
        solver_name: pysat backend name (default cadical195).

    Returns:
        ExactResult
    """
    tried = []
    total_time = 0.0
    for k in range(0, max_gates + 1):
        tried.append(k)
        sat, netlist, elapsed, timed_out = _solve_k(truth_table, n, k, timeout, solver_name)
        total_time += elapsed
        if timed_out:
            return ExactResult(
                n=n,
                optimal_gate_count=None,
                netlist=None,
                proven=False,
                solver_time=total_time,
                timed_out=True,
                gate_counts_tried=tried,
                detail=(
                    f"timed out at k={k} after {elapsed:.3f}s (per-level timeout={timeout}s); "
                    f"k=0..{k - 1} were proven UNSAT, k={k} is inconclusive -- no upper bound "
                    f"established at this k"
                ),
            )
        if sat:
            return ExactResult(
                n=n,
                optimal_gate_count=k,
                netlist=netlist,
                proven=True,
                solver_time=total_time,
                timed_out=False,
                gate_counts_tried=tried,
                detail=f"proven optimal: UNSAT for k=0..{k - 1}, SAT at k={k}",
            )
    return ExactResult(
        n=n,
        optimal_gate_count=None,
        netlist=None,
        proven=False,
        solver_time=total_time,
        timed_out=False,
        gate_counts_tried=tried,
        detail=(
            f"UNSAT for every k=0..{max_gates} within timeout (not a timeout -- a proven lower "
            f"bound of {max_gates + 1}); raise max_gates to find the true optimum"
        ),
    )


def simulate(netlist_text, n):
    """Independent re-simulation of a pinned-format netlist, for self-checking.
    Returns the 2^n-bit truth table the netlist computes. Raises ValueError on
    any format violation (undefined reference, no output line, etc.) -- this
    is a convenience double-check for this module's own tests, not a
    substitute for the project's real verifier."""
    lines = [l.strip() for l in netlist_text.strip().splitlines() if l.strip()]
    values = {}  # name -> tuple of bits, one per row
    rows = 1 << n
    for j in range(n):
        values[f"x{j}"] = tuple((r >> j) & 1 for r in range(rows))
    values["0"] = tuple(0 for _ in range(rows))
    values["1"] = tuple(1 for _ in range(rows))

    out_ref = None
    for line in lines:
        lhs, rhs = (p.strip() for p in line.split("=", 1))
        parts = rhs.split()
        if lhs == "out":
            if out_ref is not None:
                raise ValueError("multiple out lines")
            out_ref = parts[0]
            if out_ref not in values:
                raise ValueError(f"out references undefined signal {out_ref}")
            continue
        op = parts[0]
        if op == "NOT":
            (a,) = parts[1:]
            if a not in values:
                raise ValueError(f"{lhs} references undefined signal {a}")
            values[lhs] = tuple(1 - b for b in values[a])
        elif op in ("AND", "OR", "XOR"):
            a, b = parts[1:]
            if a not in values or b not in values:
                raise ValueError(f"{lhs} references undefined signal(s)")
            va, vb = values[a], values[b]
            if op == "AND":
                values[lhs] = tuple(x & y for x, y in zip(va, vb))
            elif op == "OR":
                values[lhs] = tuple(x | y for x, y in zip(va, vb))
            else:
                values[lhs] = tuple(x ^ y for x, y in zip(va, vb))
        else:
            raise ValueError(f"unknown gate type {op}")
    if out_ref is None:
        raise ValueError("no out line")
    return values[out_ref]


def gate_count(netlist_text):
    """Number of gate-definition lines (excludes the `out =` line)."""
    n = 0
    for line in netlist_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        lhs = line.split("=", 1)[0].strip()
        if lhs != "out":
            n += 1
    return n
