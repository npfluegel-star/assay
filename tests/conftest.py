"""Shared, session-scoped fixtures for the test suite.

`seqrule_matched_pairs` generates the (decoy_on, decoy_off) pairs both
tests/test_seqrule_generate.py and tests/test_seqrule_enumerate_solver.py assert invariants
over. Session-scoped and generated exactly once (each pair costs a real semantic
well-posedness check against all 13,025 depth<=3 quotient representatives, so generating it
twice -- once per test file -- would roughly double an otherwise-unnecessary chunk of wall
time) so both files see the identical population instead of each paying for and drawing a
different sample.
"""

from __future__ import annotations

import pytest

from assay.genres.seqrule.generate import generate_matched_pairs

#: >=100 decoy_on instances (clause tests) AND >=50 matched pairs (enumerator delta test) --
#: 120 comfortably clears both floors from one shared generation run.
N_SEQRULE_PAIRS = 120
SEQRULE_SEED = 20260716


@pytest.fixture(scope="session")
def seqrule_matched_pairs():
    return generate_matched_pairs(N_SEQRULE_PAIRS, seed=SEQRULE_SEED)
