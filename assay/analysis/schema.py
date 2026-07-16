"""
assay/analysis/schema.py

The ladder-output row schema. This is the contract the (not-yet-built) price ladder
(p3) must honor: one row per

    (instance_id, n) x (model, elicitation) x price_tier_usd -> best_gate_count vs bound

Core invariant: FAIL CLOSED. `validate()` / `load()` never guess a malformed row into
existence. A row is accepted only if it matches the allowlisted shape exactly --
default-deny, allowlist the valid, never assume-good. Anything else raises
SchemaError (the default) or is reported and dropped (partial mode, opt-in only).

`verifier_version` identifies the instrument used to check a submitted circuit.
README.md's own invariant list says "the verifier fails CLOSED" -- the corollary is
that two rows carrying different verifier_version values are not the same
instrument and must never be silently compared or plotted on one curve (a verifier
bugfix, a tightened tolerance, or a rewritten checker changes what "beat bound B"
means). `assert_same_verifier()` makes that a checked precondition instead of a
convention someone has to remember. `compute_verifier_digest()` is an optional
convenience for producing a verifier_version value that changes automatically when
the verifier's source or parameters change (sha256 of source + params) -- useful,
but not required; any non-empty string is a valid verifier_version.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass
from datetime import date as _date
from typing import Any, Callable, Iterable, Optional


class SchemaError(ValueError):
    """Raised when one or more rows fail validation. Fail-closed by default: a
    malformed row is never silently coerced, dropped, or assumed-good."""


class VerifierMismatch(ValueError):
    """Raised when rows carrying different verifier_version values are compared or
    concatenated onto the same price_curve / decomposition. Plotting results from
    two different verifier instruments on one curve is a silent staleness bug."""


_ALLOWED_ROW_FIELDS = frozenset({
    "instance_id", "n", "model", "elicitation", "price_tier_usd",
    "best_gate_count", "bound", "verifier_version", "date", "solved",
})

_ALLOWED_ELICITATION_FIELDS = frozenset({"scaffold", "k", "tools"})


# --------------------------------------------------------------------------- #
# Elicitation
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Elicitation:
    """The elicitation budget applied to a model attempt: scaffold identity, the
    attempt/sample count k, and whether tool use was permitted."""
    scaffold: str
    k: int
    tools: bool

    def to_dict(self) -> dict:
        return {"scaffold": self.scaffold, "k": self.k, "tools": self.tools}

    @staticmethod
    def from_dict(d: Any) -> "Elicitation":
        if not isinstance(d, dict):
            raise SchemaError(f"elicitation must be an object, got {type(d).__name__}")
        extra = set(d.keys()) - _ALLOWED_ELICITATION_FIELDS
        if extra:
            raise SchemaError(f"elicitation has unknown fields (default-deny): {sorted(extra)}")
        missing = _ALLOWED_ELICITATION_FIELDS - set(d.keys())
        if missing:
            raise SchemaError(f"elicitation missing required fields: {sorted(missing)}")
        scaffold, k, tools = d["scaffold"], d["k"], d["tools"]
        if not isinstance(scaffold, str) or not scaffold.strip():
            raise SchemaError(f"elicitation.scaffold must be a non-empty str, got {scaffold!r}")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise SchemaError(f"elicitation.k must be an int >= 1, got {k!r}")
        if not isinstance(tools, bool):
            raise SchemaError(f"elicitation.tools must be a bool, got {tools!r}")
        return Elicitation(scaffold=scaffold, k=k, tools=tools)


# --------------------------------------------------------------------------- #
# Verifier identity -- optional content-digest helper + the consistency check
# --------------------------------------------------------------------------- #

def compute_verifier_digest(verify_fn: Callable, params: Optional[dict] = None) -> str:
    """sha256(source of verify_fn + canonical_json(params)) as a hex digest.
    Optional convenience for producing a `verifier_version` value that changes
    automatically whenever the verifier's source or parameters change -- a plain
    label only prevents staleness by someone remembering to bump it; this makes it
    a structural fact instead. Not required: any non-empty string is a valid
    verifier_version."""
    src = inspect.getsource(verify_fn)
    canon = json.dumps(params or {}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((src + canon).encode("utf-8")).hexdigest()


def assert_same_verifier(rows: Iterable["LadderRow"]) -> str:
    """Return the shared verifier_version across `rows`, or raise VerifierMismatch.
    Call this before comparing two rows or concatenating points onto one
    price_curve / variance decomposition -- never assume two rows are on the same
    instrument just because they happen to be adjacent in a file."""
    rows = list(rows)
    versions = {r.verifier_version for r in rows}
    if not versions:
        raise VerifierMismatch("no rows to compare -- cannot assert a shared verifier")
    if len(versions) > 1:
        raise VerifierMismatch(
            f"rows span {len(versions)} distinct verifier_version values: {sorted(versions)} "
            "-- these are not the same instrument and cannot be compared or plotted "
            "on one price_curve"
        )
    return next(iter(versions))


# --------------------------------------------------------------------------- #
# LadderRow
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LadderRow:
    instance_id: str
    n: int
    model: str
    elicitation: Elicitation
    price_tier_usd: float
    best_gate_count: Optional[int]
    bound: int
    verifier_version: str
    date: str            # ISO 8601, YYYY-MM-DD
    solved: bool          # did anything verify at all (not: did it beat bound)

    def to_dict(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "n": self.n,
            "model": self.model,
            "elicitation": self.elicitation.to_dict(),
            "price_tier_usd": self.price_tier_usd,
            "best_gate_count": self.best_gate_count,
            "bound": self.bound,
            "verifier_version": self.verifier_version,
            "date": self.date,
            "solved": self.solved,
        }


@dataclass(frozen=True)
class RowError:
    index: int
    reason: str
    raw: Any


# --------------------------------------------------------------------------- #
# Validation -- fail closed
# --------------------------------------------------------------------------- #

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaError(msg)


def _finite(x: float) -> bool:
    return x == x and x not in (float("inf"), float("-inf"))  # NaN != NaN


def _validate_one(raw: Any, index: int) -> LadderRow:
    _require(isinstance(raw, dict), f"row {index}: must be an object, got {type(raw).__name__}")

    extra = set(raw.keys()) - _ALLOWED_ROW_FIELDS
    _require(not extra, f"row {index}: unknown fields (default-deny): {sorted(extra)}")
    missing = _ALLOWED_ROW_FIELDS - set(raw.keys())
    _require(not missing, f"row {index}: missing required fields: {sorted(missing)}")

    instance_id = raw["instance_id"]
    _require(isinstance(instance_id, str) and instance_id.strip(),
              f"row {index}: instance_id must be a non-empty str, got {instance_id!r}")

    n = raw["n"]
    _require(isinstance(n, int) and not isinstance(n, bool) and n >= 1,
              f"row {index}: n must be an int >= 1, got {n!r}")

    model = raw["model"]
    _require(isinstance(model, str) and model.strip(),
              f"row {index}: model must be a non-empty str, got {model!r}")

    try:
        elicitation = Elicitation.from_dict(raw["elicitation"])
    except SchemaError as e:
        raise SchemaError(f"row {index}: {e}") from e

    price_tier_usd = raw["price_tier_usd"]
    _require(isinstance(price_tier_usd, (int, float)) and not isinstance(price_tier_usd, bool)
              and price_tier_usd >= 0 and _finite(price_tier_usd),
              f"row {index}: price_tier_usd must be a finite number >= 0, got {price_tier_usd!r}")

    best_gate_count = raw["best_gate_count"]
    _require(best_gate_count is None or (
                isinstance(best_gate_count, int) and not isinstance(best_gate_count, bool)
                and best_gate_count >= 0),
              f"row {index}: best_gate_count must be None or an int >= 0, got {best_gate_count!r}")

    bound = raw["bound"]
    _require(isinstance(bound, int) and not isinstance(bound, bool) and bound >= 1,
              f"row {index}: bound must be an int >= 1, got {bound!r}")

    verifier_version = raw["verifier_version"]
    _require(isinstance(verifier_version, str) and verifier_version.strip(),
              f"row {index}: verifier_version must be a non-empty str, got {verifier_version!r}")

    date_str = raw["date"]
    _require(isinstance(date_str, str), f"row {index}: date must be a str, got {date_str!r}")
    try:
        _date.fromisoformat(date_str)
    except ValueError as e:
        raise SchemaError(f"row {index}: date must be ISO-8601 (YYYY-MM-DD), got {date_str!r} ({e})") from e

    solved = raw["solved"]
    _require(isinstance(solved, bool), f"row {index}: solved must be a bool, got {solved!r}")

    # Consistency invariant: solved and best_gate_count must agree with each other.
    # solved=True means something verified at all, so a gate count must be present.
    # solved=False means nothing verified, so there is no gate count to report.
    if solved:
        _require(best_gate_count is not None,
                  f"row {index}: solved=True but best_gate_count is None -- inconsistent")
    else:
        _require(best_gate_count is None,
                  f"row {index}: solved=False but best_gate_count={best_gate_count!r} -- inconsistent")

    return LadderRow(
        instance_id=instance_id, n=n, model=model, elicitation=elicitation,
        price_tier_usd=float(price_tier_usd),
        best_gate_count=best_gate_count, bound=bound, verifier_version=verifier_version,
        date=date_str, solved=solved,
    )


def validate(rows: Iterable[Any], strict: bool = True):
    """Validate raw row dicts against the allowlisted ladder-output schema.

    strict=True (default, FAIL CLOSED): the first malformed row raises SchemaError
    immediately. Returns list[LadderRow]. Nothing partial -- either every row is
    valid or you get an exception, never a silently-truncated dataset.

    strict=False (explicit opt-in, for triaging a dirty batch): collect every error
    instead of raising. Returns (list[LadderRow], list[RowError]). Malformed rows
    still never make it into the valid list -- only the allowlisted shape does.
    """
    if strict:
        return [_validate_one(raw, i) for i, raw in enumerate(rows)]

    valid: list[LadderRow] = []
    errors: list[RowError] = []
    for i, raw in enumerate(rows):
        try:
            valid.append(_validate_one(raw, i))
        except SchemaError as e:
            errors.append(RowError(index=i, reason=str(e), raw=raw))
    return valid, errors


def load(lines: Iterable[str], strict: bool = True):
    """Parse + validate a JSONL source (an iterable of JSON-object-per-line strings,
    e.g. an open file handle or `path.read_text().splitlines()`). Fails closed the
    same way `validate()` does: a line that isn't valid JSON is itself a malformed
    row, not silently skipped.
    """
    raws = []
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            raws.append(json.loads(line))
        except json.JSONDecodeError as e:
            if strict:
                raise SchemaError(f"line {i}: not valid JSON ({e})") from e
            raws.append({"__unparseable_json__": line, "__line__": i})
    return validate(raws, strict=strict)


def load_path(path: str, strict: bool = True):
    with open(path, "r", encoding="utf-8") as f:
        return load(f, strict=strict)


def dumps(rows: Iterable[LadderRow]) -> str:
    """Canonical JSONL serialization: one row per line, sorted keys, so a diff of
    two ladder-output files is a real diff and not a key-ordering artifact."""
    lines = [json.dumps(r.to_dict(), sort_keys=True, separators=(",", ":")) for r in rows]
    return "\n".join(lines) + ("\n" if lines else "")


def dump(rows: Iterable[LadderRow], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps(rows))
