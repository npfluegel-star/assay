"""Canonical serialization primitives, shared by every module that hashes content.

Three petals (assay/ledger.py, assay/integrity.py, assay/analysis/schema.py) independently
built byte-for-byte-identical copies of `canonical_json` / `sha256_hex` / `_reject_floats` --
each one needed a deterministic hash input (a ledger entry hash, a cook-certificate digest, a
verifier content-address) and each rolled its own rather than share one. That worked only
because all three copies happened to agree; a single-character drift in any one of them would
silently make hashes computed by different modules incomparable, with no test able to catch it
short of a byte-for-byte diff. This module is the one shared implementation; ledger.py,
integrity.py, and analysis/schema.py all import from here now instead of each keeping a copy.

`VerifierMismatch` also lives here for the same reason: assay.integrity and
assay.analysis.schema each independently defined a `VerifierMismatch` class -- integrity's
subclassed `Exception` directly, schema's subclassed `ValueError`. Two classes with the same
name and different bases means `except ValueError` behaves differently depending on which
module raised it -- a caller who legitimately wants to catch "these two things can't be
compared" broadly (via ValueError, since a mismatched verifier IS a value-level input problem)
gets inconsistent behavior depending on which petal's code path produced the exception. There
is now exactly one `VerifierMismatch`, it subclasses `ValueError` (the schema petal's choice --
a verifier mismatch is fundamentally "these values are not comparable", the same family as
`SchemaError` in that module), and both assay.integrity and assay.analysis.schema import and
re-export the same object so `except ValueError` — and `except VerifierMismatch` — behave
identically no matter which module raised it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


class VerifierMismatch(ValueError):
    """Raised when two values were checked against different verifier_digests and therefore
    cannot be meaningfully compared or concatenated onto one curve without silently plotting
    incomparable measurements together. Subclasses ValueError: a verifier mismatch is a
    value-level input problem, not a distinct exception family a caller has to special-case
    to catch broadly.
    """


def _reject_floats(obj: Any) -> None:
    """Floats have no portably-deterministic repr (0.1 vs 0.10000000000000001 across
    platforms/versions), so they can't be hashed reproducibly -- reject them outright rather
    than silently accept ambiguous input into a hash. Recurses through dicts/lists/tuples;
    dict keys must be strings (canonical_json's sort_keys requires homogeneous, comparable
    keys)."""
    if isinstance(obj, float):
        raise TypeError(
            f"canonical_json: floats are not canonically serializable (ambiguous repr): {obj!r} "
            "— use an int (e.g. nanoseconds instead of seconds) or a string"
        )
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"canonical_json requires string keys, got {k!r}")
            _reject_floats(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _reject_floats(v)


def canonical_json(obj: Any) -> str:
    """Deterministic serialization used as hash input: sorted keys, compact separators, no
    float ambiguity. Two calls with equal data ALWAYS produce byte-identical output -- this is
    the property every content-addressed digest in the package (ledger entry hashes, cook
    certificate digests, verifier digests) depends on."""
    _reject_floats(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
