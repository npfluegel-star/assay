# assay

An assay measures what's actually in the ore. It doesn't assert.

## Thesis

You cannot author hardness. You can author a **verifier** and a **price**, and neither decays.

"AI cannot solve X" is a Π₁ claim — you would have to check every attempt over an unbounded,
adversarially-searchable space. There is no proof procedure. The frontier safety apparatus spent
two years confirming this and abandoned the argument.

So `assay` never makes that claim. It emits a Σ₁ claim instead:

> Here is a problem with a machine-checkable answer. No system has beaten bound B
> at ≤ $C, as of date D, under elicitation budget E. Standing offer.

Dated. Priced. Falsifiable. And it **degrades gracefully** — when someone beats it at $C,
you learn something real instead of watching your benchmark die.

## Genre: circuit minimization

- **Instance**: a random Boolean function on n variables, as its 2^n-bit truth table.
- **Existence is free by construction.** A DNF always exists — the same way every group
  element has an inverse, which is why Rubik never doubted his cube was solvable.
- **We hold a feasible witness, not the optimal one.** Rubik held a 100-move scramble path;
  God's number was 20. Optimal circuit minimization is genuinely open.
- **The verifier is exhaustive.** All 2^n inputs — not a test suite, the entire domain.
  Nothing to leak, no PR to retrieve, no answer key to decrypt.
- **Gradability is free.** Gate count. "Better than B" is checkable without knowing the optimum.

## Invariants

- generator ≠ evaluator
- the verifier fails **CLOSED**
- the generator never searches for the optimum
- no LLM judge — execution only
- **no hardness assertion in any output string** (there is a test for this)
