"""assay never claims "AI can't solve X" -- that's a Pi-1 claim (unbounded, adversarially
searchable, no proof procedure).

This module has two guards, and only one of them is load-bearing:

  1. A static grep of the assay package's *.py source (SECONDARY). This catches hardness
     language a human wrote into a docstring or a hardcoded string literal. It cannot see
     anything that only exists at runtime, because it never imports or runs the code.
  2. assay.claim's runtime scan, exercised here via Claim's constructor and to_dict() (PRIMARY).
     A hardness assertion can enter Claim through DATA at runtime -- a user-controlled
     cook_report/elicitation string -- and a static grep structurally cannot see that path.
     This is exactly how a prior critic broke a version of this module that only had guard 1:
     `Claim(..., cook_report={"note": "this circuit is impossible ... AI can't solve smaller"})`
     serialized the banned phrases verbatim, and the grep-only test suite stayed green because
     it never constructed that payload.

BANNED_PHRASES is imported from assay.claim -- there is exactly one named list, and both
guards test against it. Every phrase is exercised individually below, at top level and nested
>= 2 deep, in both cook_report and elicitation.
"""

from __future__ import annotations

import pathlib
import unicodedata

import pytest

from assay.claim import (
    BANNED_PHRASES,
    Claim,
    HardnessAssertionError,
    Instance,
    PriceCurve,
)

PKG_ROOT = pathlib.Path(__file__).resolve().parent.parent / "assay"

VERIFIER_VERSION = "assay-verify/0.1.0"


def _claim(elicitation: str = "single-shot, no tools, 3 candidates", cook_report=None) -> Claim:
    """A Claim with everything held fixed except the two free-text surfaces under test."""
    return Claim(
        instance=Instance(n=3, truth_table=135),
        verifier_version=VERIFIER_VERSION,
        bound=3,
        price_curve=PriceCurve(rungs=(("gpt-5-mini", 0.40), ("gpt-5", 12.50))),
        date="2026-07-16",
        elicitation=elicitation,
        cook_report={} if cook_report is None else cook_report,
    )


# ---------------------------------------------------------------------------
# secondary guard: static source grep
# ---------------------------------------------------------------------------


def test_no_hardness_assertion_anywhere_in_package_source():
    hits = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        text = path.read_text().lower()
        for phrase in BANNED_PHRASES:
            if phrase in text:
                hits.append((str(path), phrase))
    assert hits == [], f"hardness assertion found in assay's output surface: {hits}"


# ---------------------------------------------------------------------------
# primary guard: the critic's exact repro (regression test)
# ---------------------------------------------------------------------------


def test_critic_repro_raises_on_construction():
    """The exact payload an independent critic used to break the pre-runtime-guard version of
    this module: a free-text cook_report note carrying "impossible" and "can't solve" verbatim
    into to_dict()'s output. Must never again reach serialization."""
    with pytest.raises(HardnessAssertionError):
        Claim(
            instance=Instance(n=3, truth_table=135),
            verifier_version="assay-verify/0.1.0",
            bound=3,
            price_curve=PriceCurve(rungs=(("gpt-5-mini", 0.40),)),
            date="2026-07-16",
            elicitation="single-shot",
            cook_report={
                "note": "this circuit is impossible to shrink further, AI can't solve smaller"
            },
        )


def test_critic_repro_is_also_caught_at_serialization_if_mutated_in_after_construction():
    """Defense in depth: cook_report is a plain mutable dict on a frozen dataclass -- frozen
    only blocks attribute *reassignment*, not mutation of a mutable field's own contents. A
    Claim built clean, then poisoned by mutation, must still be refused at to_dict()."""
    claim = _claim()
    claim.cook_report["note"] = "this circuit is impossible to shrink further, AI can't solve smaller"
    with pytest.raises(HardnessAssertionError):
        claim.to_dict()


# ---------------------------------------------------------------------------
# every banned phrase, top-level and nested >= 2 deep, in both free-text surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phrase", BANNED_PHRASES)
def test_banned_phrase_in_elicitation_top_level(phrase):
    with pytest.raises(HardnessAssertionError):
        _claim(elicitation=f"the model {phrase} at this size")


@pytest.mark.parametrize("phrase", BANNED_PHRASES)
def test_banned_phrase_in_cook_report_top_level(phrase):
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"note": f"the model {phrase} at this size"})


@pytest.mark.parametrize("phrase", BANNED_PHRASES)
def test_banned_phrase_in_cook_report_nested_two_deep(phrase):
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"outer": {"inner": f"the model {phrase} at this size"}})


@pytest.mark.parametrize("phrase", BANNED_PHRASES)
def test_banned_phrase_in_cook_report_nested_three_deep_through_list(phrase):
    with pytest.raises(HardnessAssertionError):
        _claim(
            cook_report={
                "attempts": [
                    {"model": "gpt-5", "notes": {"summary": f"the model {phrase} at this size"}},
                ]
            }
        )


@pytest.mark.parametrize("phrase", BANNED_PHRASES)
def test_banned_phrase_in_cook_report_nested_through_tuple(phrase):
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"history": ({"note": f"the model {phrase} at this size"},)})


@pytest.mark.parametrize("phrase", BANNED_PHRASES)
def test_banned_phrase_in_dict_key_is_also_caught(phrase):
    # Fail-closed means keys are scanned too, not just values.
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={f"outcome: {phrase}": True})


# ---------------------------------------------------------------------------
# unicode evasion
# ---------------------------------------------------------------------------


def test_unicode_evasion_smart_apostrophe():
    # U+2019 RIGHT SINGLE QUOTATION MARK -- NFKC alone does NOT fold this to U+0027.
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"note": "AI can’t solve this size"})


def test_unicode_evasion_fullwidth_apostrophe():
    # U+FF07 FULLWIDTH APOSTROPHE.
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"note": "AI can＇t solve this size"})


def test_unicode_evasion_nfkc_normalizable_fullwidth_word():
    # Fullwidth Latin letters NFKC-normalize down to ASCII.
    fullwidth_impossible = "ｉｍｐｏｓｓｉｂｌｅ"
    assert unicodedata.normalize("NFKC", fullwidth_impossible).casefold() == "impossible"
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"note": f"shrinking further looks {fullwidth_impossible}"})


def test_unicode_evasion_interior_whitespace_run():
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"note": "AI  can't    solve   this size"})


def test_unicode_evasion_newline_mid_phrase():
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"note": "AI can't\nsolve this size"})


def test_unicode_evasion_mixed_case():
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"note": "aI CaN't SoLvE this size"})


def test_unicode_evasion_combined_smart_quote_and_mixed_case_and_whitespace():
    with pytest.raises(HardnessAssertionError):
        _claim(cook_report={"note": "Ai   CAN’T   sOlVe   this size"})


# ---------------------------------------------------------------------------
# no false positives -- a benign Claim must still round-trip cleanly
# ---------------------------------------------------------------------------


def test_benign_cook_report_round_trips_fine():
    claim = _claim(
        cook_report={
            "produced_by": "human",
            "gate_count": 3,
            "verified": True,
            "attempts": [
                {"model": "gpt-5-mini", "gate_count": 5, "verified": False},
                {"model": "gpt-5", "gate_count": 3, "verified": True},
            ],
        }
    )
    rendered = claim.to_dict()
    assert rendered["cook_report"]["produced_by"] == "human"
    assert rendered["cook_report"]["attempts"][1]["gate_count"] == 3
    assert rendered["elicitation"] == "single-shot, no tools, 3 candidates"


def test_benign_elicitation_with_words_sharing_a_prefix_not_flagged():
    # "impossible" must not spuriously fire on unrelated words that merely share a prefix.
    claim = _claim(elicitation="the improbable outcome was avoided; possible next steps noted")
    assert "possible" in claim.to_dict()["elicitation"]


def test_claim_serialization_carries_no_hardness_assertion():
    claim = Claim(
        instance=Instance(n=3, truth_table=0b10000111),
        verifier_version="assay-verify/0.1.0",
        bound=3,
        price_curve=PriceCurve(rungs=(("gpt-5-mini", 0.40), ("gpt-5", 12.50))),
        date="2026-07-16",
        elicitation="single-shot, no tools, 3 candidates",
        cook_report={"produced_by": "human", "gate_count": 3, "verified": True},
    )
    rendered = repr(claim.to_dict()) + " " + repr(claim)
    lowered = rendered.lower()
    for phrase in BANNED_PHRASES:
        assert phrase not in lowered, f"Claim rendering leaked a hardness assertion: {phrase!r}"


def test_verify_result_carries_no_hardness_assertion():
    from assay.verify import verify

    # A REJECT reason string is exactly the kind of free text that could accidentally slip into
    # asserting unsolvability instead of just describing a structural parse failure.
    r = verify("garbage line\nout = 0\n", truth_table=0, n=1)
    assert r.correct is False
    lowered = r.reason.lower()
    for phrase in BANNED_PHRASES:
        assert phrase not in lowered, f"verify() reject reason leaked a hardness assertion: {phrase!r}"
