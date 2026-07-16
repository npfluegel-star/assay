"""Make "never cook-checked" UNREPRESENTABLE.

Chess composition has had a law for this since before any of us: Codex Article 9 — a "cook"
is a solution differing from the composer's intended one; a cooked problem is unsound, and
the fault is the COMPOSER's. So the composer must not be the one who certifies the problem is
clean. Nothing today stops a composer writing an empty dict into a "cook_report" field and
shipping. This module fixes that with types, not discipline:

  * `DraftClaim` — everything about a standing offer EXCEPT the cook certificate. It has no
    `.publish()` method — not "raises", the attribute simply does not exist on the class.
  * `CookCertificate` — producible only by `issue_cook_certificate()`, which requires the
    cook-checker's Ed25519 PRIVATE key. That key lives outside the composer's reach (honoring
    `$ASSAY_HOME`, default `~/.assay`, exactly the way keel's contract key lives outside the
    agent's repo) — the composer's code path never touches it.
  * `Claim` — adds the mandatory `cook_cert`. Its `__post_init__` cryptographically verifies
    the certificate on EVERY construction (not just when going through `.publish()`), so even
    a direct `Claim(...)` call gets the same hard check. `Claim.publish(draft, cook_cert)` is
    the ergonomic, documented entry point; it is additionally gated by a private module-level
    token so casual direct construction is rejected before verification even runs. Tamper,
    forge, or omit the cert -> `IntegrityError`, always a hard exception, never a silent no-op.
  * The construction path is not the only path in. `pickle`, `copy.copy`, and
    `copy.deepcopy` all rebuild an object via `cls.__new__(cls)` + `__setstate__(state)` and
    NEVER call `__init__`/`__post_init__` — a `__post_init__`-only gate is invisible to them.
    `Claim.__getstate__`/`__setstate__` route deserialization through the SAME `_verify_cert`
    gate, so a hand-built certless/forged Claim (`Claim.__new__(Claim)` + `object.__setattr__`)
    raises `IntegrityError` the moment it comes back through `pickle.loads`/`copy.copy`/
    `copy.deepcopy`, instead of round-tripping intact. `Claim.load(dict)` / `Claim.from_json`
    are the equivalent verifying path for plain-dict/JSON storage (e.g. a ledger payload).
    `dataclasses.replace()` was checked separately and needs no fix: it always calls the class
    constructor, so it already runs `__post_init__` (a replace that drops or invalidates the
    cert, or edits a cert-covered field without a fresh cert, hits the same digest-mismatch
    check and raises).

Reuse vs. keel: this lifts keel's exact integrity pattern from ~/keel/keel/integrity.py —
`home()` honoring an env var, `keygen()`/`_priv()`/`_trusted_pub_hex()`, Ed25519 sign/verify,
and a `ContractError`-style hard-fail exception (`IntegrityError` here) — rather than
inventing a second contract mechanism. It also lifts keel's sha256-of-source pattern
(`_referenced_files` in keel/integrity.py, lines ~76-84: hash the .py source referenced by a
contract so tampering is detectable) and applies it to verifiers: `verifier_digest` hashes
`inspect.getsource(verify_fn)` together with the canonicalized params, so a verifier's
IDENTITY is a content fact the code computes, not a version label a human has to remember to
bump. `compare()` refuses to compare two Claims checked against different verifier_digests.

Claim's defining property stays NEGATIVE, same as keel's contract: no field, method, or
serialization on any class in this module can carry a hardness assertion. Every field here is
about the standing offer (genre, verifier identity, bound, price, date, elicitation budget,
and the certificate that the problem was checked clean) — never a verdict on what AI can or
cannot do.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

__all__ = [
    "IntegrityError",
    "VerifierMismatch",
    "home",
    "keygen",
    "verifier_digest",
    "DraftClaim",
    "CookCertificate",
    "Claim",
    "issue_cook_certificate",
    "compare",
]

_RAW = serialization.Encoding.Raw
_PRIV_FMT = serialization.PrivateFormat.Raw
_PUB_FMT = serialization.PublicFormat.Raw
_NOENC = serialization.NoEncryption()


class IntegrityError(Exception):
    """A cook-certificate / Claim integrity violation. Always a hard exception — a tampered,
    forged, missing, or unsigned certificate must never fall through as a silent no-op."""


class VerifierMismatch(Exception):
    """Raised when two values were checked against different verifier_digests and therefore
    cannot be meaningfully compared without silently plotting incomparable measurements on
    one curve."""


def _reject_floats(obj: Any) -> None:
    if isinstance(obj, float):
        raise TypeError(
            f"canonical_json: floats are not canonically serializable (ambiguous repr): {obj!r}"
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
    """Deterministic serialization: sorted keys, compact separators, floats rejected outright
    (their repr is not portably deterministic, so they can't be hashed reproducibly)."""
    _reject_floats(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verifier_digest(verify_fn: Callable, params: Optional[dict] = None) -> str:
    """A verifier's content-addressed identity: sha256(source(verify_fn) + canonical(params)).

    A version LABEL only prevents staleness by convention — someone forgets to bump it and two
    incomparable claims get plotted together silently. A content HASH makes staleness a FACT
    the code computes: flip one byte of verify_fn's source and this digest changes, no
    discipline required. (Same pattern keel uses to hash referenced test files in
    keel/integrity.py — applied here to the verifier function's own source.)
    """
    src = inspect.getsource(verify_fn)
    return sha256_hex(src + canonical_json(params or {}))


# --------------------------------------------------------------------------------------
# Key / trust-store management — the cook-checker's key, honoring $ASSAY_HOME exactly the
# way keel honors $KEEL_HOME: a location the composer's process need not have write (or even
# read) access to in a real deployment. The composer's code path in this module never calls
# _priv() or keygen(); only issue_cook_certificate() (the cook-checker CLI's entry point) does.
# --------------------------------------------------------------------------------------

def home() -> str:
    return os.environ.get("ASSAY_HOME", os.path.expanduser("~/.assay"))


def _key_path() -> str:
    return os.path.join(home(), "keys", "assay_cookchecker_ed25519")


def keygen(force: bool = False) -> str:
    """Generate the cook-checker's Ed25519 keypair if it doesn't already exist. Run by the
    cook-checker's own setup, never by a composer authoring a DraftClaim."""
    os.makedirs(os.path.join(home(), "keys"), exist_ok=True)
    if os.path.exists(_key_path()) and not force:
        return _key_path() + ".pub"
    k = Ed25519PrivateKey.generate()
    with open(_key_path(), "wb") as f:
        f.write(k.private_bytes(_RAW, _PRIV_FMT, _NOENC))
    os.chmod(_key_path(), 0o600)
    with open(_key_path() + ".pub", "wb") as f:
        f.write(k.public_key().public_bytes(_RAW, _PUB_FMT))
    return _key_path() + ".pub"


def _priv() -> Ed25519PrivateKey:
    with open(_key_path(), "rb") as f:
        return Ed25519PrivateKey.from_private_bytes(f.read())


def _trusted_pub_hex() -> str:
    with open(_key_path() + ".pub", "rb") as f:
        return f.read().hex()


# --------------------------------------------------------------------------------------
# DraftClaim — everything except the cook certificate. No .publish() method exists on this
# class (not "raises" — the attribute is genuinely absent; see tests).
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DraftClaim:
    """Genre-agnostic draft of a standing offer, authored by the composer.

    genre_id          : which problem genre this is over (e.g. "circuit-min-v1").
    verifier_digest   : the content-addressed identity of the verifier this bound was checked
                        against (see verifier_digest()) — NOT circuit-specific.
    bound             : the best score B the current feasible witness achieves. Genre defines
                        what "better" means (e.g. lower gate count); this module doesn't care.
    price_curve       : the cost curve description at which B was reached (the "$C").
    date              : ISO date string D — the "as of" date for the standing offer.
    elicitation       : description of the elicitation budget E (what counts as an attempt).

    Deliberately has NO cook_cert field and NO publish() method. A DraftClaim cannot become a
    published Claim on its own — see Claim.publish().
    """

    genre_id: str
    verifier_digest: str
    bound: Any
    price_curve: str
    date: str
    elicitation: str

    def canonical_fields(self) -> dict:
        return {
            "genre_id": self.genre_id,
            "verifier_digest": self.verifier_digest,
            "bound": self.bound,
            "price_curve": self.price_curve,
            "date": self.date,
            "elicitation": self.elicitation,
        }

    def digest(self) -> str:
        return sha256_hex(canonical_json(self.canonical_fields()))


assert not hasattr(DraftClaim, "publish"), "DraftClaim must never grow a publish() method"


# --------------------------------------------------------------------------------------
# CookCertificate — producible only by issue_cook_certificate(), which requires the
# cook-checker's private key.
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CookCertificate:
    """An independent cook-checker's signed finding that a DraftClaim's problem is clean (no
    cook found — no solution beating the claimed witness was discovered during checking).

    draft_digest    : DraftClaim.digest() this certificate attests to (binds cert <-> draft).
    checker_report  : free-text/structured facts of what the cook-checker did (e.g. exhaustive
                      search description, tool used, coverage) — never a hardness verdict.
    ts              : issue time, integer nanoseconds (never a float — see canonical_json).
    pub             : hex Ed25519 public key that produced `sig`.
    sig             : hex Ed25519 signature over signing_payload().
    """

    draft_digest: str
    checker_report: dict
    ts: int
    pub: str
    sig: str

    def signing_payload(self) -> str:
        return canonical_json({
            "draft_digest": self.draft_digest,
            "checker_report": self.checker_report,
            "ts": self.ts,
            "pub": self.pub,
        })


def issue_cook_certificate(draft: DraftClaim, checker_report: dict, ts: Optional[int] = None) -> CookCertificate:
    """The cook-checker CLI's sole job: independently confirm a DraftClaim's problem is clean
    and sign that finding with a key the composer never holds.

    Requires the cook-checker's private key at $ASSAY_HOME/keys/assay_cookchecker_ed25519 —
    if that key doesn't exist in the caller's environment, this raises FileNotFoundError. A
    composer's process, deployed without that key, structurally cannot call this successfully.
    """
    if not isinstance(draft, DraftClaim):
        raise IntegrityError("issue_cook_certificate requires a DraftClaim")
    ts = ts if ts is not None else time.time_ns()
    d = draft.digest()
    pub = _trusted_pub_hex()
    payload = canonical_json({"draft_digest": d, "checker_report": dict(checker_report), "ts": ts, "pub": pub})
    sig = _priv().sign(payload.encode()).hex()
    return CookCertificate(draft_digest=d, checker_report=dict(checker_report), ts=ts, pub=pub, sig=sig)


def _verify_cert(draft: DraftClaim, cert: Any) -> None:
    """The actual gate. Raises IntegrityError on ANY problem — missing, wrong type, digest
    mismatch, untrusted key, forged/unsigned/invalid signature. Never a silent no-op."""
    if not isinstance(draft, DraftClaim):
        raise IntegrityError("cannot verify a cook certificate without a DraftClaim")
    if not isinstance(cert, CookCertificate):
        raise IntegrityError(f"cook_cert must be a CookCertificate, got {type(cert).__name__}")
    if cert.draft_digest != draft.digest():
        raise IntegrityError(
            "cook certificate does not match this draft (digest mismatch) — either forged, "
            "or issued against a different DraftClaim"
        )
    try:
        trusted = _trusted_pub_hex()
    except FileNotFoundError as e:
        raise IntegrityError(
            "no trusted cook-checker public key found — cannot verify this certificate"
        ) from e
    if cert.pub != trusted:
        raise IntegrityError("cook certificate signed by an untrusted key")
    try:
        pub_bytes = bytes.fromhex(cert.pub)
        sig_bytes = bytes.fromhex(cert.sig)
        Ed25519PublicKey.from_public_bytes(pub_bytes).verify(sig_bytes, cert.signing_payload().encode())
    except IntegrityError:
        raise
    except Exception as e:  # noqa: BLE001 — any crypto/format failure is a hard integrity failure
        raise IntegrityError(f"cook certificate signature invalid — tampering: {e}") from e


# --------------------------------------------------------------------------------------
# Claim — constructible only via Claim.publish(draft, cook_cert). __post_init__ verifies the
# certificate cryptographically on EVERY construction path (not merely inside publish), so the
# security property does not rely on nobody finding the private token below; the token only
# blocks the casual/accidental direct-construction shortcut, the crypto check is the real gate.
# --------------------------------------------------------------------------------------

_PUBLISH_TOKEN = object()  # private; only Claim.publish() closes over this reference


@dataclass(frozen=True)
class Claim:
    """A published, genre-agnostic standing offer. Adds the mandatory cook_cert to a
    DraftClaim's fields. Constructible only via Claim.publish(draft, cook_cert).

    Defining property (negative, same as the draft): no field, method, or serialization here
    can carry a hardness assertion — this class only ever renders the dated/priced/falsifiable
    standing-offer sentence.
    """

    genre_id: str
    verifier_digest: str
    bound: Any
    price_curve: str
    date: str
    elicitation: str
    cook_cert: CookCertificate
    _token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._token is not _PUBLISH_TOKEN:
            raise IntegrityError(
                "Claim cannot be constructed directly — use Claim.publish(draft, cook_cert); "
                "a Claim without an independently-signed cook certificate is unrepresentable"
            )
        draft = DraftClaim(
            genre_id=self.genre_id, verifier_digest=self.verifier_digest, bound=self.bound,
            price_curve=self.price_curve, date=self.date, elicitation=self.elicitation,
        )
        _verify_cert(draft, self.cook_cert)

    @staticmethod
    def publish(draft: DraftClaim, cook_cert: CookCertificate) -> "Claim":
        """The sole way to obtain a Claim. Verifies the certificate against the draft and the
        trusted cook-checker key before construction; raises IntegrityError on any mismatch."""
        if not isinstance(draft, DraftClaim):
            raise IntegrityError("Claim.publish requires a DraftClaim")
        _verify_cert(draft, cook_cert)  # fail fast with a clear error before dataclass __init__
        return Claim(
            genre_id=draft.genre_id, verifier_digest=draft.verifier_digest, bound=draft.bound,
            price_curve=draft.price_curve, date=draft.date, elicitation=draft.elicitation,
            cook_cert=cook_cert, _token=_PUBLISH_TOKEN,
        )

    def standing_offer(self) -> str:
        """Render the one sentence a Claim is allowed to say. No hardness language, ever."""
        return (
            f"No system has beaten bound B={self.bound} at price {self.price_curve}, "
            f"as of {self.date}, under elicitation budget {self.elicitation} "
            f"[genre={self.genre_id}]. Standing offer."
        )

    # ------------------------------------------------------------------------------
    # Deserialization surface. __post_init__ only runs on the __init__ path — pickle,
    # copy.copy, and copy.deepcopy all reconstruct an object via cls.__new__(cls) followed
    # by __setstate__(state), which NEVER calls __init__/__post_init__. Left undefined, that
    # is a live bypass of the entire cook-certificate gate: an attacker (or a bug) could hand
    # construct a certless Claim via __new__ + object.__setattr__, pickle it, and unpickle it
    # back into something that answers isinstance(x, Claim) True with cook_cert=None. Defining
    # __getstate__/__setstate__ routes ALL of pickle/copy/deepcopy through the same
    # _verify_cert() gate __post_init__ uses — deserialization goes THROUGH the gate, not
    # around it. dataclasses.replace() is unaffected by this and already safe: it calls the
    # class constructor (Claim(**fields)), which runs __post_init__ normally.
    # ------------------------------------------------------------------------------

    _STATE_FIELDS = ("genre_id", "verifier_digest", "bound", "price_curve", "date", "elicitation", "cook_cert")

    def __getstate__(self) -> dict:
        state = {}
        for name in self._STATE_FIELDS:
            if name not in self.__dict__:
                raise IntegrityError(
                    f"cannot serialize an incompletely-constructed Claim (missing {name!r}) — "
                    "this itself is evidence of a Claim built without going through Claim.publish()"
                )
            state[name] = self.__dict__[name]
        return state

    def __setstate__(self, state: dict) -> None:
        """THE deserialization gate. Runs on every pickle.loads / copy.copy / copy.deepcopy of
        a Claim. Re-derives the draft from the incoming state and re-verifies the cook
        certificate cryptographically before installing ANY attribute — raises IntegrityError
        on a missing, forged, mismatched, or unsigned cert. Never a silent no-op."""
        if not isinstance(state, dict):
            raise IntegrityError("Claim.__setstate__ requires a dict")
        missing = set(self._STATE_FIELDS) - set(state.keys())
        if missing:
            raise IntegrityError(f"Claim.__setstate__: missing field(s): {sorted(missing)}")
        draft = DraftClaim(
            genre_id=state["genre_id"], verifier_digest=state["verifier_digest"], bound=state["bound"],
            price_curve=state["price_curve"], date=state["date"], elicitation=state["elicitation"],
        )
        _verify_cert(draft, state["cook_cert"])  # raises IntegrityError on any problem
        for name in self._STATE_FIELDS:
            object.__setattr__(self, name, state[name])
        object.__setattr__(self, "_token", _PUBLISH_TOKEN)

    def to_dict(self) -> dict:
        """Plain-dict form for storage/transport (e.g. a ledger payload)."""
        cc = self.cook_cert
        return {
            "genre_id": self.genre_id, "verifier_digest": self.verifier_digest, "bound": self.bound,
            "price_curve": self.price_curve, "date": self.date, "elicitation": self.elicitation,
            "cook_cert": {
                "draft_digest": cc.draft_digest, "checker_report": cc.checker_report,
                "ts": cc.ts, "pub": cc.pub, "sig": cc.sig,
            },
        }

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @staticmethod
    def load(data: dict) -> "Claim":
        """The verifying load path for plain-dict data (e.g. read back from a ledger entry's
        payload, or off the wire). This — not direct construction — is how a Claim should be
        rehydrated from storage; it re-runs the full cook-certificate verification before
        returning anything. Missing/forged/mismatched cert -> IntegrityError, always."""
        if not isinstance(data, dict):
            raise IntegrityError("Claim.load requires a dict")
        required = {"genre_id", "verifier_digest", "bound", "price_curve", "date", "elicitation", "cook_cert"}
        missing = required - set(data.keys())
        if missing:
            raise IntegrityError(f"Claim.load: missing field(s): {sorted(missing)}")
        cert_data = data["cook_cert"]
        if not isinstance(cert_data, dict):
            raise IntegrityError("Claim.load: cook_cert must be a dict")
        cert_required = {"draft_digest", "checker_report", "ts", "pub", "sig"}
        cert_missing = cert_required - set(cert_data.keys())
        if cert_missing:
            raise IntegrityError(f"Claim.load: cook_cert missing field(s): {sorted(cert_missing)}")
        cert = CookCertificate(
            draft_digest=cert_data["draft_digest"], checker_report=cert_data["checker_report"],
            ts=cert_data["ts"], pub=cert_data["pub"], sig=cert_data["sig"],
        )
        draft = DraftClaim(
            genre_id=data["genre_id"], verifier_digest=data["verifier_digest"], bound=data["bound"],
            price_curve=data["price_curve"], date=data["date"], elicitation=data["elicitation"],
        )
        return Claim.publish(draft, cert)  # re-verifies; raises IntegrityError on any problem

    @staticmethod
    def from_json(text: str) -> "Claim":
        return Claim.load(json.loads(text))


def compare(a: "Claim", b: "Claim") -> int:
    """Compare two Claims' bounds. Returns -1 if a.bound < b.bound, 0 if equal, 1 if greater.
    "Better" is genre-dependent (this module doesn't know); callers interpret the sign.

    Raises VerifierMismatch if a and b were checked against different verifier_digests —
    comparing bounds across incomparable verifiers would silently plot unrelated measurements
    on one curve, which is exactly what per-(genre_id, verifier_digest) chains in
    assay.ledger exist to prevent at the storage layer. This is the same guard at the
    comparison layer.
    """
    if a.verifier_digest != b.verifier_digest:
        raise VerifierMismatch(
            f"cannot compare: verifier_digest {a.verifier_digest!r} != {b.verifier_digest!r} "
            "— these bounds were checked against different verifiers and are not comparable"
        )
    return (a.bound > b.bound) - (a.bound < b.bound)
