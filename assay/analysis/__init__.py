"""assay.analysis -- the analysis layer over the price ladder.

This package OWNS the ladder-output schema (schema.py). The ladder itself (p3) does
not exist yet; that is deliberate. We define the contract here, validate it against
synthetic data with planted ground truth, and p3 must honor it when it lands.

Modules:
  schema.py        -- the ladder-output row contract: dataclass + fail-closed validator
                       + canonical JSONL serialization + content-addressed verifier digest.
  compute_norm.py  -- price decays with hardware; core-seconds-at-a-pinned-baseline does
                       not. Demonstrates why $-only comparisons across dates can be false.
  variance.py      -- item x model variance-components decomposition (is difficulty a
                       scalar, or an item x solver interaction?), validated on planted data.
  monotonicity.py  -- the strategic-instrument canary: more price can never make the
                       result worse; violations are the cheapest available red flag.

Invariant enforced everywhere in this package: NO HARDNESS ASSERTION IN ANY OUTPUT
STRING. See tests/test_no_hardness_assertions.py.
"""
