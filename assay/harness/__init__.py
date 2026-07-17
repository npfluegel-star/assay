"""assay.harness -- the model-dispatch harness for the two-genre experiment.

See assay/harness/run.py for the actual contract: build_prompt / score / run_cell. This
package never calls a model or a subagent itself -- every entrypoint here takes a plain
`solver: Callable[[str], str]` and is fully exercised by a mock in the test suite, at zero
spend. The coordinator wires a real model in as `solver` later; that wiring never lives here.
"""

from __future__ import annotations
