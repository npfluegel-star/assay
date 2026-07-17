"""Tests for assay/integrity.py — DraftClaim/CookCertificate/Claim, and the mutation-has-teeth
proof that the "publish without a valid cert always raises" guard is a real guard, not a
toothless assert.
"""

import copy
import dataclasses
import importlib
import importlib.util
import inspect
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import assay.integrity as integrity
from assay.integrity import (
    Claim,
    CookCertificate,
    DraftClaim,
    IntegrityError,
    VerifierMismatch,
    compare,
    issue_cook_certificate,
    verifier_digest,
)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSAY_HOME", str(tmp_path / ".assay"))
    integrity.keygen()
    yield


def _draft(**overrides):
    fields = dict(
        genre_id="circuit-min-v1",
        verifier_digest="deadbeef" * 8,
        bound=42,
        price_curve="$0 (local CPU, 1 core, <1s)",
        date="2026-07-16",
        elicitation="best-of-5, 10 min/attempt",
    )
    fields.update(overrides)
    return DraftClaim(**fields)


def _certified_claim(draft=None):
    draft = draft or _draft()
    cert = issue_cook_certificate(draft, {"method": "exhaustive-2^n-search", "cook_found": False})
    return Claim.publish(draft, cert)


# --- DraftClaim has no publish() method (not "raises" — absent) ---

def test_draftclaim_has_no_publish_attribute():
    assert not hasattr(DraftClaim, "publish")
    draft = _draft()
    assert not hasattr(draft, "publish")


def test_draftclaim_has_no_cook_cert_field():
    assert "cook_cert" not in DraftClaim.__dataclass_fields__


# --- happy path ---

def test_claim_publish_succeeds_with_valid_cert():
    claim = _certified_claim()
    assert claim.bound == 42
    assert isinstance(claim.cook_cert, CookCertificate)
    assert "Standing offer" in claim.standing_offer()


def test_claim_dataclass_fields_are_genre_agnostic():
    fields = set(Claim.__dataclass_fields__.keys()) - {"_token"}
    assert fields == {
        "genre_id", "verifier_digest", "bound", "price_curve", "date", "elicitation", "cook_cert",
    }


# --- the gate: fuzz missing / forged / unsigned certs -> always raises ---

def test_direct_construction_without_token_raises():
    draft = _draft()
    cert = issue_cook_certificate(draft, {"cook_found": False})
    with pytest.raises(IntegrityError):
        Claim(
            genre_id=draft.genre_id, verifier_digest=draft.verifier_digest, bound=draft.bound,
            price_curve=draft.price_curve, date=draft.date, elicitation=draft.elicitation,
            cook_cert=cert,
        )


def test_publish_with_missing_cert_raises():
    draft = _draft()
    with pytest.raises(IntegrityError):
        Claim.publish(draft, None)


def test_publish_with_wrong_type_cert_raises():
    draft = _draft()
    with pytest.raises(IntegrityError):
        Claim.publish(draft, {"draft_digest": draft.digest(), "sig": "not-a-real-cert"})


def test_publish_with_forged_signature_raises():
    draft = _draft()
    real_cert = issue_cook_certificate(draft, {"cook_found": False})
    forged = CookCertificate(
        draft_digest=real_cert.draft_digest,
        checker_report=real_cert.checker_report,
        ts=real_cert.ts,
        pub=real_cert.pub,
        sig="00" * 64,  # garbage signature, well-formed hex but not a valid signature
    )
    with pytest.raises(IntegrityError):
        Claim.publish(draft, forged)


def test_publish_with_unsigned_garbage_sig_raises():
    draft = _draft()
    real_cert = issue_cook_certificate(draft, {"cook_found": False})
    unsigned = CookCertificate(
        draft_digest=real_cert.draft_digest,
        checker_report=real_cert.checker_report,
        ts=real_cert.ts,
        pub=real_cert.pub,
        sig="not-hex-at-all",
    )
    with pytest.raises(IntegrityError):
        Claim.publish(draft, unsigned)


def test_publish_with_cert_for_a_different_draft_raises():
    draft_a = _draft(bound=42)
    draft_b = _draft(bound=1)  # different content -> different digest
    cert_for_b = issue_cook_certificate(draft_b, {"cook_found": False})
    with pytest.raises(IntegrityError):
        Claim.publish(draft_a, cert_for_b)


def test_publish_with_untrusted_key_raises(tmp_path, monkeypatch):
    draft = _draft()
    # sign with a DIFFERENT keypair than the trusted one (simulates the composer forging their
    # own key rather than using the cook-checker's)
    other_home = tmp_path / "other-home"
    monkeypatch.setenv("ASSAY_HOME", str(other_home))
    integrity.keygen()
    rogue_cert = issue_cook_certificate(draft, {"cook_found": False})
    # switch back to the real trusted home
    monkeypatch.delenv("ASSAY_HOME", raising=False)
    monkeypatch.setenv("ASSAY_HOME", str(tmp_path / ".assay"))
    with pytest.raises(IntegrityError):
        Claim.publish(draft, rogue_cert)


def test_composer_cannot_issue_certificates_without_the_checker_key(tmp_path, monkeypatch):
    """Models the Codex Article 9 requirement directly: a composer whose environment never has
    the cook-checker's private key structurally cannot produce a valid CookCertificate."""
    draft = _draft()
    monkeypatch.setenv("ASSAY_HOME", str(tmp_path / "composer-has-no-key"))
    with pytest.raises(FileNotFoundError):
        issue_cook_certificate(draft, {"cook_found": False})


# --- the gate must also hold on the DESERIALIZATION path (pickle/copy/deepcopy/replace), not
# just the __init__ path. __post_init__ alone does NOT cover this: pickle/copy/deepcopy all
# reconstruct via cls.__new__(cls) + __setstate__(state), never calling __init__. ---

def _hand_built_certless_claim():
    """Bypasses Claim.publish() entirely: constructs a Claim via __new__ + object.__setattr__,
    exactly the technique that defeats a __post_init__-only gate. Every field is populated
    (unlike a half-built object) EXCEPT cook_cert, which is None."""
    obj = Claim.__new__(Claim)
    for name, value in dict(
        genre_id="g", verifier_digest="d", bound=10, price_curve="$0",
        date="2026-01-01", elicitation="e", cook_cert=None,
    ).items():
        object.__setattr__(obj, name, value)
    return obj


def _hand_built_forged_cert_claim():
    """Same technique, but with a well-formed-looking CookCertificate whose signature was
    never produced by the trusted cook-checker key (forged pub+sig, real hex, wrong content)."""
    obj = Claim.__new__(Claim)
    forged_cert = CookCertificate(
        draft_digest="0" * 64, checker_report={"cook_found": False}, ts=0,
        pub="11" * 32, sig="22" * 64,
    )
    for name, value in dict(
        genre_id="g", verifier_digest="d", bound=10, price_curve="$0",
        date="2026-01-01", elicitation="e", cook_cert=forged_cert,
    ).items():
        object.__setattr__(obj, name, value)
    return obj


def test_certless_claim_bypasses_post_init_by_construction():
    """Sanity check that the attack technique itself actually dodges __post_init__ — i.e. that
    the following tests are exercising a REAL gap in __init__-only protection, not a strawman."""
    obj = _hand_built_certless_claim()
    assert isinstance(obj, Claim)
    assert obj.cook_cert is None  # __post_init__ never ran; nothing stopped this


def test_pickle_roundtrip_of_certless_claim_raises():
    obj = _hand_built_certless_claim()
    payload = pickle.dumps(obj)  # dumping is not the gate — __getstate__ only needs the fields present
    with pytest.raises(IntegrityError):
        pickle.loads(payload)


def test_pickle_roundtrip_of_forged_cert_claim_raises():
    obj = _hand_built_forged_cert_claim()
    payload = pickle.dumps(obj)
    with pytest.raises(IntegrityError):
        pickle.loads(payload)


def test_pickle_roundtrip_of_legit_claim_survives_intact():
    claim = _certified_claim()
    back = pickle.loads(pickle.dumps(claim))
    assert back == claim
    assert back.bound == claim.bound
    assert back.cook_cert.sig == claim.cook_cert.sig
    assert back.standing_offer() == claim.standing_offer()


def test_copy_copy_of_certless_claim_raises():
    obj = _hand_built_certless_claim()
    with pytest.raises(IntegrityError):
        copy.copy(obj)


def test_copy_deepcopy_of_certless_claim_raises():
    obj = _hand_built_certless_claim()
    with pytest.raises(IntegrityError):
        copy.deepcopy(obj)


def test_copy_copy_and_deepcopy_of_legit_claim_survive_intact():
    claim = _certified_claim()
    c1 = copy.copy(claim)
    c2 = copy.deepcopy(claim)
    assert c1 == claim
    assert c2 == claim
    assert c1.cook_cert.sig == claim.cook_cert.sig


def test_dataclasses_replace_clearing_cert_raises():
    claim = _certified_claim()
    with pytest.raises(IntegrityError):
        dataclasses.replace(claim, cook_cert=None)


def test_dataclasses_replace_changing_bound_without_new_cert_raises():
    """Changing a cert-covered field via replace() carries the OLD cert forward, which no
    longer matches the new draft digest — caught as a digest mismatch, same as any other
    tampering. A legitimate bound change must go through a fresh Claim.publish()."""
    claim = _certified_claim()
    with pytest.raises(IntegrityError):
        dataclasses.replace(claim, bound=claim.bound - 1)


def test_dataclasses_replace_of_untouched_fields_is_a_noop_and_stays_valid():
    """replace() with no actual changes re-verifies the (unchanged, still-valid) cert via
    __post_init__ and succeeds — confirms the gate isn't simply rejecting all replace() calls."""
    claim = _certified_claim()
    same = dataclasses.replace(claim)
    assert same == claim


def test_claim_load_roundtrip_from_to_dict():
    claim = _certified_claim()
    reloaded = Claim.load(claim.to_dict())
    assert reloaded == claim


def test_claim_from_json_roundtrip():
    claim = _certified_claim()
    reloaded = Claim.from_json(claim.to_json())
    assert reloaded == claim


def test_claim_load_with_missing_cert_key_raises():
    claim = _certified_claim()
    d = claim.to_dict()
    del d["cook_cert"]
    with pytest.raises(IntegrityError):
        Claim.load(d)


def test_claim_load_with_forged_cert_raises():
    claim = _certified_claim()
    d = claim.to_dict()
    d["cook_cert"] = dict(d["cook_cert"])
    d["cook_cert"]["sig"] = "00" * 64
    with pytest.raises(IntegrityError):
        Claim.load(d)


def test_claim_load_with_non_dict_raises():
    with pytest.raises(IntegrityError):
        Claim.load("not-a-dict")


# --- verifier_digest: content hash, not a version label ---

def _v1(x):
    return x + 1


def test_verifier_digest_is_deterministic():
    assert verifier_digest(_v1, {"a": 1}) == verifier_digest(_v1, {"a": 1})


def _load_module_from_source(tmp_path, name: str, source: str):
    """Write `source` to a real .py file and import it, so inspect.getsource() works on
    anything defined in it (exec()-into-a-dict loses the source-file association that
    inspect.getsource relies on)."""
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_flip_one_byte_of_source_changes_digest(tmp_path):
    src = inspect.getsource(_v1)
    mutated_src = src.replace("x + 1", "x + 2")
    assert mutated_src != src

    mutant_mod = _load_module_from_source(tmp_path, "assay_test_verifier_mutant", mutated_src)

    d_original = verifier_digest(_v1, {"a": 1})
    d_mutant = verifier_digest(mutant_mod._v1, {"a": 1})
    assert d_original != d_mutant


def test_verifier_digest_changes_with_params():
    assert verifier_digest(_v1, {"a": 1}) != verifier_digest(_v1, {"a": 2})


def test_compare_raises_on_verifier_mismatch():
    claim_a = _certified_claim(_draft(verifier_digest="digest-A", bound=10))
    claim_b = _certified_claim(_draft(verifier_digest="digest-B", bound=5))
    with pytest.raises(VerifierMismatch):
        compare(claim_a, claim_b)


def test_compare_ok_on_matching_verifier():
    claim_a = _certified_claim(_draft(verifier_digest="same-digest", bound=10))
    claim_b = _certified_claim(_draft(verifier_digest="same-digest", bound=5))
    assert compare(claim_a, claim_b) == 1
    assert compare(claim_b, claim_a) == -1
    assert compare(claim_a, claim_a) == 0


# --- no hardness assertion anywhere in this package's output surface ---

FORBIDDEN_PHRASES = [
    "cannot solve", "can't solve", "cant solve", "unsolvable", "ai can't", "ai cant",
    "impossible", "too hard for",
]


def _all_py_files():
    root = os.path.dirname(os.path.abspath(__import__("assay").__file__))
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


def test_no_hardness_assertion_anywhere_in_package():
    hits = []
    for path in _all_py_files():
        text = open(path, encoding="utf-8").read().lower()
        for phrase in FORBIDDEN_PHRASES:
            if phrase in text:
                hits.append((path, phrase))
    assert hits == [], f"hardness assertion phrase(s) found: {hits}"


# --- mutation-has-teeth: proves the "invalid cert always raises" tests are not toothless ---

def _load_mutant_integrity_module(tmp_path, mutated_source: str, name: str):
    """Write a (possibly mutated) copy of assay/integrity.py's source to a real file and load
    it as an isolated module (does NOT touch the real assay.integrity module used by the rest
    of the suite). A real file backing is required so the module's own dataclasses can resolve
    their (postponed) type annotations and so inspect.getsource works on anything inside it."""
    path = tmp_path / f"{name}.py"
    path.write_text(mutated_source)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_negative_guard_check(mod) -> bool:
    """Reimplements the essence of test_publish_with_forged_signature_raises against an
    arbitrary (possibly mutated) integrity module. Returns True if the module correctly
    raises on a forged certificate (guard alive), False if it wrongly allows it through
    (guard killed by the mutation)."""
    draft = mod.DraftClaim(
        genre_id="g", verifier_digest="d", bound=1, price_curve="$0", date="2026-01-01",
        elicitation="e",
    )
    real_cert = mod.issue_cook_certificate(draft, {"cook_found": False})
    forged = mod.CookCertificate(
        draft_digest=real_cert.draft_digest, checker_report=real_cert.checker_report,
        ts=real_cert.ts, pub=real_cert.pub, sig="00" * 64,
    )
    try:
        mod.Claim.publish(draft, forged)
        return False  # BUG: forged signature was accepted — guard has no teeth
    except mod.IntegrityError:
        return True  # guard correctly rejected the forgery


def test_mutation_has_teeth_signature_guard(tmp_path, monkeypatch):
    """Deleting the signature-verification guard must make the forged-cert test FAIL. This
    is the mutation-testability requirement made explicit and self-contained: we mutate our
    own module's source (removing the `Ed25519PublicKey...verify(...)` check from
    _verify_cert so it never raises on a bad signature) and confirm the negative test flips
    from pass to fail against that mutant — proving the real guard is load-bearing, not a
    toothless assert."""
    monkeypatch.setenv("ASSAY_HOME", str(tmp_path / ".assay"))

    src = inspect.getsource(integrity)

    # sanity: the guard is present in the real source
    assert "Ed25519PublicKey.from_public_bytes(pub_bytes).verify(sig_bytes" in src

    # mutant: neutralize the signature check inside _verify_cert (make it a no-op) —
    # simulates "someone deleted the guard".
    needle = "Ed25519PublicKey.from_public_bytes(pub_bytes).verify(sig_bytes, cert.signing_payload().encode())"
    assert src.count(needle) == 1
    mutated_src = src.replace(needle, "pass  # MUTANT: signature check removed")

    real_module = _load_mutant_integrity_module(
        tmp_path, src, "assay_integrity_control"
    )  # control: unmutated copy, same harness
    mutant_module = _load_mutant_integrity_module(
        tmp_path, mutated_src, "assay_integrity_mutant"
    )

    real_module.keygen()
    mutant_module.keygen()

    control_result = _run_negative_guard_check(real_module)
    mutant_result = _run_negative_guard_check(mutant_module)

    assert control_result is True, "control (unmutated) guard should reject a forged signature"
    assert mutant_result is False, (
        "mutation-has-teeth FAILED: removing the signature-verification guard did not change "
        "the outcome — the negative test would be toothless against this class of bug"
    )


def _run_negative_setstate_guard_check(mod) -> bool:
    """Hand-build a certless Claim (bypassing __init__/__post_init__ the same way __new__ +
    object.__setattr__ does in the real tests above), pickle round-trip it through the given
    module's Claim, and report whether unpickling correctly raised IntegrityError.

    True  = __setstate__'s re-verification is alive (unpickling a certless Claim raised).
    False = the guard was killed by the mutation (unpickling silently returned an object).
    """
    obj = mod.Claim.__new__(mod.Claim)
    for name, value in dict(
        genre_id="g", verifier_digest="d", bound=10, price_curve="$0",
        date="2026-01-01", elicitation="e", cook_cert=None,
    ).items():
        object.__setattr__(obj, name, value)

    payload = pickle.dumps(obj)
    try:
        back = pickle.loads(payload)
    except mod.IntegrityError:
        return True  # guard correctly rejected the certless object on the way back in
    return back.cook_cert is not None  # should never get here with cook_cert=None, but be safe


def test_mutation_has_teeth_setstate_guard(tmp_path, monkeypatch):
    """The pickle/copy/deepcopy bypass fix lives entirely in Claim.__setstate__'s call to
    _verify_cert(). This proves that call is load-bearing: deleting it (simulating "someone
    removed the deserialization guard") must flip a pickle round-trip of a hand-built certless
    Claim from raising to silently succeeding — i.e. the negative tests above
    (test_pickle_roundtrip_of_certless_claim_raises etc.) are not toothless against regressions
    in __setstate__ specifically, as distinct from the __post_init__ guard tested above."""
    monkeypatch.setenv("ASSAY_HOME", str(tmp_path / ".assay"))

    src = inspect.getsource(integrity)

    needle = '_verify_cert(draft, state["cook_cert"])  # raises IntegrityError on any problem'
    assert needle in src, "expected __setstate__ verification call not found in source"
    assert src.count(needle) == 1
    mutated_src = src.replace(needle, 'pass  # MUTANT: __setstate__ verification removed')

    real_module = _load_mutant_integrity_module(tmp_path, src, "assay_integrity_setstate_control")
    mutant_module = _load_mutant_integrity_module(tmp_path, mutated_src, "assay_integrity_setstate_mutant")

    real_module.keygen()
    mutant_module.keygen()

    control_result = _run_negative_setstate_guard_check(real_module)
    mutant_result = _run_negative_setstate_guard_check(mutant_module)

    assert control_result is True, "control (unmutated) __setstate__ should reject a certless Claim"
    assert mutant_result is False, (
        "mutation-has-teeth FAILED for __setstate__: removing its _verify_cert() call did not "
        "change the outcome — the pickle-bypass regression tests would be toothless"
    )
