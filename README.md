# assay

*An assay measures what's actually in the ore. It doesn't assert.*

A two-day experiment in **authoring puzzles designed to be hard for AI, then testing whether they actually are.**
The short answer, measured honestly: **you cannot author hardness.** Both puzzles built here fall to frontier
models once the measurement is done correctly. That is not a failure of the build — it is the founding thesis,
confirmed.

## The thesis

"AI cannot solve X" is a **Π₁ claim** — to prove it you'd have to check every attempt over an unbounded,
adversarially-searchable space of prompts × scaffolds × tools × fine-tunes × future compute. There is no proof
procedure. The frontier-safety field spent ~two years trying to make inability arguments rigorous and formally
abandoned them (Clymer et al. rated inability "scalability: weak"; Anthropic deleted its capability-threshold
machinery in RSP v3.0; UK AISI's sandbagging audit scored *worse than random*).

So `assay` never makes that claim. Its output is a **Σ₁ claim** instead:

> Here is a problem with a machine-checkable answer. No system beat bound B at ≤ $C, as of date D,
> under elicitation budget E. Standing offer.

Dated. Priced. Falsifiable. It degrades gracefully — when someone beats it at $C, you learn something real
instead of watching a benchmark silently die. A runtime guard (`assay/guard.py`) refuses to serialize any
hardness assertion in any output — it fired on its own author three times during this build.

## The two genres

**Genre A — planted-structure circuit minimization** (`assay/genres/planted/`).
A random Boolean function on n=6–7 variables, given as its 2ⁿ-bit truth table. We plant a circuit with deliberately
shared subterms, compile it *without* common-subexpression elimination to get a naive bound B, and prove real slack
by beating B ourselves with a cheap value-numbering pass — so headroom is a *construction*, not a hope. The verifier
(`assay/verify.py`) is exhaustive over all 2ⁿ inputs, fail-closed, bit-parallel. The intended lever: the truth table
*says what it means* (every bit honest) but the *factoring* — which determines gate count — is invisible to any
table-only invariant.

**Genre B — decoy rule induction** (`assay/genres/seqrule/`).
A hidden rule R over integer sequences, from a 38-op DSL (56k programs → 13k distinct behaviors after a
semantically-validated quotient). k examples, a test input, and a *decoy* D: a shorter rule that fits k−1 examples
but fails the last one and gives a different test answer. The lever: myopia — fixate on the parsimonious early
hypothesis, fail to backtrack. A brute-force enumerator is the positive control; its ablation Δ must be exactly 0.

## What actually happened (the honest result)

Measured on frontier Claude tiers (opus / sonnet / haiku), scored by execution only — no LLM judge:

| | result |
|---|---|
| **Genre A** (beat the bound, direct reasoning, no tools) | opus 6/8, sonnet 5/8 — **frontier models solve it** |
| **Genre B** (decoy off vs on) | Δ = 0, 95% CI [0,0] — **the decoy is inert on frontier models** |
| **Classical baselines** (free) | Genre A CSE beats B 8/8; Genre B enumerator 8/8 both variants, Δ=0 |

**Both puzzles fall to frontier models.** The decoy that dramatically fooled Opus in a single-instance pilot did
not replicate across 8 instances. Neither genre is hard-for-AI. (Haiku's Genre A score is *unmeasured* — it emitted
invalid 3-operand gates, a format failure, not a capability read.)

### The autopsy (this is the actual finding)

The most important result in this repo is a mistake and its correction:

1. The first Genre A grid reported **0/8 — "robust LLM-specific difficulty."** It was wrong.
2. The truth table was rendered MSB-first (`format(tt,'064b')`) but *described to the models as LSB-first*. The
   models correctly solved the function **as described**; the verifier checked the opposite bit order and marked
   them all wrong. Re-scored against the described function, they were right 10/13.
3. It was caught by running **one more check against the real artifact** before spending further — not by any
   passing test suite, not by agreement between models, not by the author's confidence.

This is the same bit-order / encoding confound that struck the project three separate times. Every real defect in
the build — a semantic-quotient false-merge (4,064 cases), a hardness guard that was 80% dead and passed 81 tests,
two independent builders shipping a byte-identical bug that majority-vote would have blessed — was found the same
way: **execution against an invariant, never review or agreement.**

The through-line: *you cannot author hardness, and you cannot review your way to correctness either.* The only thing
that reliably separated truth from plausible-fiction — for the models and for the author — was the exhaustive check
against enough data. The verifier was the one load-bearing thing, and it was load-bearing against its own author.

## Layout

```
assay/
  verify.py          exhaustive, fail-closed, bit-parallel circuit verifier (the core)
  guard.py           runtime hardness-assertion guard (refuses Π₁ claims in any output)
  claim.py           the Σ₁ Claim object
  canon.py           canonical JSON + content-hash verifier digest (dedup'd)
  ledger.py          hash-linked tamper-evident chain
  integrity.py       Ed25519 publish gate; keys live in $ASSAY_HOME, never in the repo
  exact.py           SAT exact-synthesis baseline + the measured oracle-death table (dies at n=5)
  genres/planted/    Genre A: plant families, margin proof, attack battery
  genres/seqrule/    Genre B: DSL, semantic quotient, decoy generator, enumerator control
  analysis/          variance decomposition, ordinal trend, monotonicity canary, compute-norm
  harness/           model-dispatch harness (execution-scored, no LLM judge)
results/             the frozen instances, raw model answers, and the honest verdict
```

649 tests. `python3 -m pytest tests/ -q`. Some tests need `numpy` / `cryptography` / `python-sat`
(see `pyproject.toml`); the pysat-dependent ones skip cleanly if it's absent.

## Status

Research artifact, kept for reference. Local git only during the build; this is the first push. No claim is made
that either puzzle is hard for AI — the record states plainly that both are solvable by frontier models.
