"""
Invariant test: no hardness assertion in any output string.

assay never claims "AI can't solve X" (a Pi-1, unprovable claim). This module scans
the source of every file in assay/analysis (the analysis layer this brief built) for
banned phrases, and separately exercises the modules' actual runtime output surface
(exception messages, dataclass reprs, docstrings-as-returned-by-help) to make sure
none of it emits a hardness assertion either.
"""

import pathlib
import re

import numpy as np
import pytest

from assay.analysis import monotonicity, schema, variance
from assay.analysis.monotonicity import find_violations, generate_synthetic_ladder, violations_per_instance
from assay.analysis.schema import Elicitation, LadderRow, SchemaError, validate
from assay.analysis.variance import decompose, generate_synthetic_grid, min_sample_size_for_ci

ANALYSIS_DIR = pathlib.Path(__file__).resolve().parent.parent / "assay" / "analysis"

BANNED_PHRASES = [
    "cannot solve",
    "can't solve",
    "cant solve",
    "unsolvable",
    "impossible",
    "too hard for",
]

_BANNED_RE = re.compile("|".join(re.escape(p) for p in BANNED_PHRASES), re.IGNORECASE)


def _scan(text: str, source_label: str):
    m = _BANNED_RE.search(text)
    assert m is None, f"banned hardness phrase {m.group(0)!r} found in {source_label}"


def test_module_source_files_contain_no_hardness_assertion():
    py_files = sorted(ANALYSIS_DIR.glob("*.py"))
    assert py_files, "expected to find analysis module source files"
    for f in py_files:
        _scan(f.read_text(encoding="utf-8"), str(f))


def test_test_files_in_this_suite_contain_no_hardness_assertion():
    # The tests themselves shouldn't assert hardness either -- the invariant is
    # about the project's output surface as a whole, not just library code.
    tests_dir = pathlib.Path(__file__).resolve().parent
    for f in sorted(tests_dir.glob("*.py")):
        if f.name == pathlib.Path(__file__).name:
            continue  # this file necessarily contains the banned phrases as data, not assertions
        _scan(f.read_text(encoding="utf-8"), str(f))


def test_runtime_error_messages_contain_no_hardness_assertion():
    """Exercise every error path we can trigger cheaply and scan the exception
    text -- error messages are exactly the kind of output string this invariant is
    guarding, and they're hand-written prose most likely to slip."""
    messages = []

    bad_rows = [
        {},
        {"instance_id": "", "n": 0, "model": "", "elicitation": {}, "price_tier_usd": -1,
         "compute_core_seconds": -1, "best_gate_count": -1, "bound": 0, "verifier_digest": "",
         "date": "bad", "solved": "no"},
        [1, 2, 3],
        {"instance_id": "i", "n": 1, "model": "m",
         "elicitation": {"scaffold": "c", "k": 1, "tools": False}, "price_tier_usd": 1.0,
         "compute_core_seconds": 100.0, "best_gate_count": None, "bound": 1,
         "verifier_digest": "1" * 64, "date": "2026-07-16", "solved": True},
    ]
    for raw in bad_rows:
        try:
            validate([raw])
        except SchemaError as e:
            messages.append(str(e))

    try:
        decompose(np.zeros((1, 1)))
    except ValueError as e:
        messages.append(str(e))

    try:
        decompose(np.array([[1.0, np.nan], [2.0, 3.0]]))
    except ValueError as e:
        messages.append(str(e))

    row_a = LadderRow("i", 1, "m", Elicitation("c", 1, False), 1.0, 100.0, 5, 10, "1" * 64, "2026-07-16", True)
    row_b = LadderRow("i", 1, "m", Elicitation("c", 1, False), 5.0, 500.0, 5, 10, "2" * 64, "2026-07-16", True)
    try:
        find_violations([row_a, row_b])
    except Exception as e:
        messages.append(str(e))

    assert messages, "expected at least one exercised error path"
    for msg in messages:
        _scan(msg, "runtime exception message")


def test_synthetic_eval_outputs_contain_no_hardness_assertion():
    """Scan the actual structured outputs the eval machinery produces (violation
    reports, variance-component reports) -- stringified -- for banned phrases."""
    grid, truth = generate_synthetic_grid(20, 6, interaction_share=0.3, seed=0)
    vc = decompose(grid)
    _scan(str(vc), "VarianceComponents repr")
    _scan(str(truth), "synthetic grid truth dict")

    sweep = min_sample_size_for_ci(
        target_width=0.3, interaction_share=0.3,
        candidates=[(10, 4), (20, 8)], n_boot=50, n_trials=2, seed=0,
    )
    _scan(str(sweep), "min_sample_size_for_ci result")

    rows, ladder_truth = generate_synthetic_ladder(
        n_instances=5, n_models=3, price_tiers=[1, 5, 25], violation_rate=0.2, seed=0,
    )
    violations = find_violations(rows)
    _scan(str(violations), "violations list")
    _scan(str(violations_per_instance(rows)), "violations_per_instance result")
    _scan(str(ladder_truth), "synthetic ladder truth dict")
