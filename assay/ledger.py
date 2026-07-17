"""The ledger IS the primitive.

`assay`'s standing offer ("no system has beaten bound B as of date D") is not a claim about
one measurement — it is a claim about the ENTIRE HISTORY of attempts against a genre. That
history is only trustworthy if it is tamper-evident: today, nothing stops someone with
filesystem access from deleting or editing an inconvenient prior entry, and nothing would
notice. This module is a hash-linked, append-only ledger that makes tampering DETECTABLE
and names exactly where it happened.

Design, taken literally rather than metaphorically from the "Bitcoin feedback loop" framing:

  * Every entry carries `prev_hash = sha256(canonical(prev_entry))`, chaining it to its
    predecessor. Every entry also carries its OWN `entry_hash` (the hash of its own content),
    recomputed and checked at verify time — this is what lets `verify_chain` pin the exact
    tampered index instead of merely noticing "a link somewhere doesn't match".
  * A chain is keyed by `(genre_id, verifier_digest)`. A rotated verifier gets a FRESH chain
    (its own file, index 0, prev_hash=None) rather than silently appending to the old one.
    Chain identity IS that pair, so there is no code path that appends a differently-digested
    entry onto an existing chain — routing to the wrong file cannot happen by construction, and
    `append()` additionally refuses (raises `ChainMismatch`) if a chain file is ever found to
    contain foreign entries.
  * `verify_chain()` walks the whole chain and returns a `ChainVerdict` naming the exact
    `break_index` on failure — never "chain broken somewhere".
  * Canonical serialization (`canonical_json`) is deterministic: sorted keys, and floats are
    REJECTED outright (their string repr is not portably deterministic) — timestamps are
    stored as integer nanoseconds for exactly this reason.

Reuse vs. keel: keel's `.keel/ledger.jsonl` (see ~/keel/keel/ledger.py) is a flat, single
append-only-by-convention JSONL file with no hash chaining and no verify function — trust by
convention. This module keeps keel's basic shape (one JSONL file, one JSON object per line,
`os.makedirs` + append) but adds everything keel doesn't have: canonical serialization, the
prev_hash/entry_hash chain, per-(genre_id, verifier_digest) chain partitioning, and
`verify_chain()` with exact-index break reporting. It is a strict superset, not a rewrite.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

__all__ = [
    "LEDGER_DIR",
    "canonical_json",
    "sha256_hex",
    "LedgerEntry",
    "ChainVerdict",
    "ChainMismatch",
    "chain_id",
    "chain_path",
    "read_chain",
    "append",
    "verify_chain",
]

LEDGER_DIR = ".assay/ledger"


class ChainMismatch(Exception):
    """Raised when an append target's chain file already contains entries for a DIFFERENT
    (genre_id, verifier_digest) pair. This should be structurally unreachable (routing is by
    that pair), but the check is here as defense in depth: never silently extend a foreign
    chain — refuse and force a fresh one."""


def _reject_floats(obj: Any) -> None:
    """Canonical serialization must be deterministic or the hashes are meaningless. Float
    repr is not portably deterministic (0.1 vs 0.10000000000000001 across platforms/versions)
    so floats are rejected outright rather than silently accepted into the hash input."""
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
    float ambiguity. Two calls with equal data ALWAYS produce byte-identical output."""
    _reject_floats(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LedgerEntry:
    """One entry in a hash-linked chain.

    entry_hash is the hash of every OTHER field (genre_id, verifier_digest, index, payload,
    ts, prev_hash) — computed at append time and re-verified at read time. Storing it
    explicitly (rather than only in the next entry's prev_hash) is what lets verify_chain
    pin tampering to this exact entry's index, independent of its neighbors.
    """

    genre_id: str
    verifier_digest: str
    index: int
    payload: dict
    ts: int  # nanoseconds since epoch — an int, never a float (see canonical_json)
    prev_hash: Optional[str]
    entry_hash: str = field(compare=False)

    def content_fields(self) -> dict:
        return {
            "genre_id": self.genre_id,
            "verifier_digest": self.verifier_digest,
            "index": self.index,
            "payload": self.payload,
            "ts": self.ts,
            "prev_hash": self.prev_hash,
        }

    def recomputed_hash(self) -> str:
        return sha256_hex(canonical_json(self.content_fields()))

    def to_dict(self) -> dict:
        d = self.content_fields()
        d["entry_hash"] = self.entry_hash
        return d


@dataclass(frozen=True)
class ChainVerdict:
    ok: bool
    length: int
    break_index: Optional[int] = None
    reason: str = ""


def chain_id(genre_id: str, verifier_digest: str) -> str:
    return f"{genre_id}::{verifier_digest}"


def _safe_name(genre_id: str, verifier_digest: str) -> str:
    raw = chain_id(genre_id, verifier_digest)
    safe = "".join(c for c in raw if c.isalnum() or c in "-_.") or "chain"
    return safe[:200]


def chain_path(ledger_dir: str, genre_id: str, verifier_digest: str) -> str:
    return os.path.join(ledger_dir, _safe_name(genre_id, verifier_digest) + ".jsonl")


def _read_raw(ledger_dir: str, genre_id: str, verifier_digest: str) -> list:
    path = chain_path(ledger_dir, genre_id, verifier_digest)
    if not os.path.exists(path):
        return []
    raw = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw.append(json.loads(line))
    return raw


def read_chain(ledger_dir: str, genre_id: str, verifier_digest: str) -> list:
    """Return the chain's entries as LedgerEntry objects, exactly as currently stored on
    disk (i.e. reflecting any tampering — this does NOT verify, see verify_chain)."""
    entries = []
    for d in _read_raw(ledger_dir, genre_id, verifier_digest):
        entries.append(LedgerEntry(
            genre_id=d["genre_id"], verifier_digest=d["verifier_digest"], index=d["index"],
            payload=d["payload"], ts=d["ts"], prev_hash=d["prev_hash"], entry_hash=d["entry_hash"],
        ))
    return entries


def append(ledger_dir: str, genre_id: str, verifier_digest: str, payload: dict, ts: Optional[int] = None) -> LedgerEntry:
    """Append a new entry to the chain identified by (genre_id, verifier_digest).

    Chain identity IS that pair: appending under a different verifier_digest resolves to a
    completely different file — a fresh chain (index 0, prev_hash=None) — never an extension
    of the old one. There is no parameter that lets a caller force an entry with a mismatched
    verifier_digest onto an existing chain.
    """
    os.makedirs(ledger_dir, exist_ok=True)
    path = chain_path(ledger_dir, genre_id, verifier_digest)
    raw = _read_raw(ledger_dir, genre_id, verifier_digest)
    if raw:
        last = raw[-1]
        if last["genre_id"] != genre_id or last["verifier_digest"] != verifier_digest:
            raise ChainMismatch(
                f"chain file {path!r} contains entries for a different (genre_id, verifier_digest) "
                "pair; refusing to append onto it — start a fresh chain instead"
            )
        index = last["index"] + 1
        prev_hash = last["entry_hash"]
    else:
        index = 0
        prev_hash = None

    content = {
        "genre_id": genre_id,
        "verifier_digest": verifier_digest,
        "index": index,
        "payload": payload,
        "ts": ts if ts is not None else time.time_ns(),
        "prev_hash": prev_hash,
    }
    entry_hash = sha256_hex(canonical_json(content))
    entry = LedgerEntry(entry_hash=entry_hash, **content)

    with open(path, "a") as f:
        f.write(json.dumps(entry.to_dict(), sort_keys=True) + "\n")
    return entry


def verify_chain(ledger_dir: str, genre_id: str, verifier_digest: str) -> ChainVerdict:
    """Walk the chain on disk and check, per entry i:

      1. its declared `index` equals its position i in the file (catches deletion / reordering:
         removing entry k shifts everything after it, so the FIRST mismatch appears at index k),
      2. its `entry_hash` matches a fresh hash of its own content fields (catches in-place
         mutation of entry k's payload/ts/etc — this fails AT index k, before any neighbor is
         even examined),
      3. its `prev_hash` matches the previous entry's (verified) entry_hash (catches a forged
         link that individually looks self-consistent but doesn't connect to its predecessor),
      4. it belongs to this chain's (genre_id, verifier_digest).

    On the first failure, returns a ChainVerdict(ok=False, break_index=i, reason=...) naming
    the exact index — never a vague "chain broken somewhere". On success, ok=True.
    """
    raw = _read_raw(ledger_dir, genre_id, verifier_digest)
    prev_hash = None
    for i, d in enumerate(raw):
        required = {"genre_id", "verifier_digest", "index", "payload", "ts", "prev_hash", "entry_hash"}
        missing = required - set(d.keys())
        if missing:
            return ChainVerdict(ok=False, length=len(raw), break_index=i,
                                 reason=f"entry missing field(s): {sorted(missing)}")

        if d["index"] != i:
            return ChainVerdict(ok=False, length=len(raw), break_index=i,
                                 reason=f"declared index {d['index']} != position {i} in chain "
                                        "(an entry was deleted, inserted, or reordered)")

        content = {
            "genre_id": d["genre_id"], "verifier_digest": d["verifier_digest"], "index": d["index"],
            "payload": d["payload"], "ts": d["ts"], "prev_hash": d["prev_hash"],
        }
        recomputed = sha256_hex(canonical_json(content))
        if recomputed != d["entry_hash"]:
            return ChainVerdict(ok=False, length=len(raw), break_index=i,
                                 reason="entry content does not match its recorded entry_hash "
                                        "(the entry was mutated in place)")

        if d["prev_hash"] != prev_hash:
            return ChainVerdict(ok=False, length=len(raw), break_index=i,
                                 reason=f"prev_hash {d['prev_hash']!r} does not match the previous "
                                        f"entry's hash {prev_hash!r}")

        if d["genre_id"] != genre_id or d["verifier_digest"] != verifier_digest:
            return ChainVerdict(ok=False, length=len(raw), break_index=i,
                                 reason="entry's (genre_id, verifier_digest) does not match this chain")

        prev_hash = d["entry_hash"]

    return ChainVerdict(ok=True, length=len(raw))
