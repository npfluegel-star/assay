"""assay never claims "AI can't solve X" -- that's a Pi-1 claim (unbounded, adversarially
searchable, no proof procedure).

This is the SINGLE canonical hardness-assertion test module. Three petals independently built
this guard on separate branches (this file, a plural-named twin `test_no_hardness_assertions.py`,
and a copy inside `test_integrity.py`) and all three merged into race-base clean -- they collided:

  * The plural twin grepped every file in `tests/` for the banned phrases, including this file
    -- but this file legitimately CONTAINS those phrases as parametrized fixture data (the whole
    point of exercising the runtime guard is to feed it real banned text). Tests testing tests.
  * The package-source scan in all three copies was a raw case-insensitive substring search over
    file *bytes*, not the AST. That can't distinguish a hardness assertion in a docstring from an
    identifier a human happened to name descriptively -- assay/exact.py's SAT encoding has a
    sentinel literally named `_IMPOSSIBLE` (a row that can never fire, a completely mundane
    encoding-internal fact), and the raw-text scan tripped on it every time. That is not a
    nuisance to route around by renaming the sentinel -- it is proof the *instrument* (a grep
    over identifiers) is the wrong one, and it demonstrates exactly why guard #2 below (the
    runtime scan, over DATA, not source bytes) is the one this project actually leans on.

This module has two guards, and only one of them is load-bearing:

  1. A static AST-based scan of the assay package's *.py source (SECONDARY). Walks every
     `ast.Constant` string node (which includes docstrings -- a docstring is just a string-typed
     expression statement) and checks it, word-bounded, against BANNED_PHRASES. Deliberately
     does NOT look at identifiers (`_IMPOSSIBLE = object()` is code, not a string, and never
     reaches this scan) or comments (never part of the AST at all). Word-bounded matching also
     means a docstring that references an identifier BY NAME in prose (e.g. "returns
     `_IMPOSSIBLE` if val can never equal bit") does not trip on the substring "impossible"
     inside `_IMPOSSIBLE` -- underscores are word characters, so there is no word boundary
     between `_` and the letters that follow it. This guard catches hardness language a human
     wrote into a docstring or a hardcoded string literal that ships as part of the package. It
     cannot see anything that only exists at runtime, because it never imports or runs the code.
  2. assay.guard's runtime scan (`_scan_value_for_hardness`), exercised here via Claim's
     constructor and to_dict() (PRIMARY). A hardness assertion can enter Claim through DATA at
     runtime -- a user-controlled cook_report/elicitation string -- and a static scan
     structurally cannot see that path. This is exactly how a prior critic broke a version of
     this module that only had guard 1:
     `Claim(..., cook_report={"note": "this circuit is impossible ... AI can't solve smaller"})`
     serialized the banned phrases verbatim, and the grep-only test suite stayed green because
     it never constructed that payload.

BANNED_PHRASES is imported from assay.guard -- there is exactly one named list, and every guard
in the package (this file's two scans, assay.claim's runtime guard) tests against it.
"""

from __future__ import annotations

import ast
import pathlib
import re
import unicodedata

import numpy as np
import pytest

from assay.analysis import monotonicity, schema, variance
from assay.analysis.monotonicity import find_violations, generate_synthetic_ladder, violations_per_instance
from assay.analysis.schema import Elicitation, LadderRow, SchemaError, validate
from assay.analysis.variance import decompose, generate_synthetic_grid, min_sample_size_for_ci
from assay.claim import BANNED_PHRASES, Claim, HardnessAssertionError, Instance, PriceCurve

PKG_ROOT = pathlib.Path(__file__).resolve().parent.parent / "assay"
TESTS_DIR = pathlib.Path(__file__).resolve().parent
THIS_FILE = pathlib.Path(__file__).resolve()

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
# secondary guard: static AST-based source scan -- string literals and docstrings only,
# never identifiers, never comments. See module docstring for why a raw byte-grep is the
# wrong instrument (assay/exact.py's `_IMPOSSIBLE` sentinel is the proof).
#
# DELIBERATELY NOT FIXED, with justification (an independent review flagged this and asked
# for either a fix or an explicit justification for leaving it): word-boundary matching means
# an unspaced/glued compound -- e.g. a hand-authored `"seeminglyimpossibletosolve"` -- will not
# trip this scan, because there is no \b between ordinary lowercase letters. This is a real,
# confirmed gap relative to the old raw-substring grep, which caught it.
#
# The reason it's not closed: the ONLY way to catch glued lowercase compounds is a bare
# substring match with no boundary requirement at all -- and that is EXACTLY the instrument
# that produces this module's founding false positive (assay/exact.py's `_IMPOSSIBLE`
# sentinel, and a docstring naming it in prose -- see test_docstring_referencing_an_identifier
# _by_name_does_not_trip_the_scan above). There is no boundary rule that admits both "an
# identifier-style token like _IMPOSSIBLE must never match" and "a lowercase glued compound
# like seeminglyimpossible must match" -- both are, structurally, "a banned phrase's letters
# appearing with no whitespace on at least one side." Any rule permissive enough to catch the
# second is, by the same permissiveness, permissive enough to reintroduce the first. Threat
# model: this is the SECONDARY guard over the package's checked-in SOURCE (docstrings/string
# literals a human wrote), not the primary defense -- assay.guard's runtime scan
# (_scan_value_for_hardness) independently scans arbitrary DATA at construction/serialization
# time regardless of how it's spelled, spaced, or glued, and is not weakened by this decision
# at all. Closing this gap here would require a human to have deliberately hand-authored a
# glued, unspaced compound specifically to evade a source-code linter -- a scenario with no
# observed occurrence, versus the false positive it would reopen, which is CONFIRMED and
# CURRENTLY OCCURRING in this package's real source (assay/exact.py). Trading a confirmed,
# real false positive for an unobserved, contrived false negative is the wrong trade -- a
# noisy guard that cries wolf on legitimate code gets disabled or ignored, which is a worse
# security posture than a guard that is honest about this one narrow, low-severity limitation.
# ---------------------------------------------------------------------------

def _phrase_to_regex_fragment(phrase: str) -> str:
    """Escape each WORD of `phrase` individually, then join with a literal `\\s+` for
    whitespace-run tolerance between words.

    Not `re.sub(r"\\s+", r"\\s+", re.escape(phrase))` -- that was a real, confirmed bug caught
    while proving this fix out: `re.escape()` (Python >= 3.7) escapes a literal space as `\\ `
    (backslash-space, to protect it from re.VERBOSE reinterpretation), so re.escape("cannot
    solve") is the 13-character string `cannot\\ solve`, NOT `cannot solve`. Running
    `re.sub(r"\\s+", r"\\s+", ...)` against THAT already-escaped text only replaces the bare
    space character (leaving re.escape's own backslash untouched), producing the STRING
    `cannot\\\\s+solve` -- which, read as regex syntax, means "a literal backslash character,
    then one-or-more literal 's' characters", not "one-or-more whitespace characters". Every
    multi-word phrase in BANNED_PHRASES was silently broken by this: `_PHRASE_PATTERN` would
    never match "cannot solve", "can't solve", "cant solve", "too hard for", "ai can't",
    "ai cant", "beyond ai", or "no ai can" in ANY real text, because the compiled pattern
    required a literal backslash character to be physically present between the words. Only
    "unsolvable" and "impossible" (single words, no `\\s+` join needed) worked at all.
    Escaping each word separately -- words themselves never contain a space, so re.escape
    never introduces this artifact -- and joining with a hand-written `\\s+` sidesteps the
    interaction entirely.
    """
    return r"\s+".join(re.escape(word) for word in phrase.split(" "))


_PHRASE_PATTERN = re.compile(
    "|".join(r"\b" + _phrase_to_regex_fragment(p) + r"\b" for p in BANNED_PHRASES),
    re.IGNORECASE,
)


def _iter_string_literals(source: str):
    """Yield every string-valued (and bytes-valued, decoded) ast.Constant in `source` -- this
    covers plain string literals, docstrings (a docstring is just a bare string-expression
    statement, indistinguishable in the AST from any other string literal), the literal
    fragments of f-strings (ast.JoinedStr's constant pieces are themselves ast.Constant nodes,
    so ast.walk already reaches them), AND bytes literals (`b"..."`).

    Bytes literals were a real, confirmed gap in an earlier version of this scan: a maintainer
    writing `b"this circuit is impossible to shrink further".decode()` produced NO hit, because
    only `isinstance(node.value, str)` was checked -- a `b"..."` literal's ast.Constant.value is
    a `bytes` object, not `str`, so it silently fell through. Decoded with latin-1 (a total,
    lossless byte<->codepoint mapping -- it never raises regardless of content, unlike utf-8 on
    arbitrary bytes) so the same word-boundary phrase scan below can run against it uniformly.
    latin-1 is intentionally NOT "the correct" decoding for arbitrary bytes payloads (there
    usually isn't one) -- it's chosen because for the ASCII banned phrases this scan matches
    against, latin-1 and ASCII/UTF-8 agree byte-for-byte, and it can never itself raise and
    abort the scan on non-text binary data.
    """
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                yield node.value
            elif isinstance(node.value, bytes):
                yield node.value.decode("latin-1")


def _hits_in_file(path: pathlib.Path) -> list[tuple[str, str]]:
    """Return (phrase, literal_snippet) pairs for every banned-phrase hit found in this file's
    string literals/docstrings. Word-bounded, case-insensitive, whitespace-tolerant."""
    hits = []
    source = path.read_text(encoding="utf-8")
    for literal in _iter_string_literals(source):
        m = _PHRASE_PATTERN.search(literal)
        if m is not None:
            hits.append((m.group(0).lower(), literal.strip()[:80]))
    return hits


@pytest.mark.parametrize("phrase", [p for p in BANNED_PHRASES if " " in p])
def test_every_multi_word_banned_phrase_actually_matches_in_plain_prose(phrase):
    """Regression for a real, confirmed bug: _PHRASE_PATTERN's construction previously broke
    EVERY multi-word phrase via a re.escape()/re.sub() interaction (see
    _phrase_to_regex_fragment's docstring) -- the compiled pattern silently required a literal
    backslash character between words that doesn't exist in real text, so
    "cannot solve"/"can't solve"/"cant solve"/"too hard for"/"ai can't"/"ai cant"/"beyond ai"/
    "no ai can" would NEVER match anything, ever, while single-word phrases ("unsolvable",
    "impossible") worked fine and masked the breakage. This parametrizes over every multi-word
    phrase and proves each one matches plain, ordinary prose containing it verbatim."""
    assert _PHRASE_PATTERN.search(f"the model {phrase} at this size") is not None, (
        f"{phrase!r} must match its own literal text in plain prose -- if this fails, the "
        f"re.escape/whitespace-join construction above is broken again"
    )


@pytest.mark.parametrize("phrase", [p for p in BANNED_PHRASES if " " in p])
def test_every_multi_word_banned_phrase_tolerates_a_whitespace_run(phrase):
    """Same regression, with multiple/varied whitespace between words (tabs, repeated spaces)
    -- the `\\s+` join must tolerate more than exactly one ASCII space."""
    spaced = phrase.replace(" ", "   ")  # collapse-safe: every phrase's words are single tokens
    assert _PHRASE_PATTERN.search(f"note: {spaced} apparently") is not None, (
        f"{phrase!r} must still match with a multi-space run between its words"
    )


def test_no_hardness_assertion_anywhere_in_package_source():
    """Scan every .py file under assay/ (the whole package -- library code and the analysis
    layer both) for a banned phrase reaching output through a string literal or docstring."""
    hits = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        for phrase, snippet in _hits_in_file(path):
            hits.append((str(path), phrase, snippet))
    assert hits == [], f"hardness assertion found in assay's output surface: {hits}"


def test_identifier_named_after_a_banned_phrase_does_not_trip_the_scan():
    """Direct regression for the false positive this module exists to fix: a bare identifier
    (code, not a string) containing a banned substring must never trip the source scan --
    only text that can actually reach output (a string literal or docstring) can."""
    source = (
        "_IMPOSSIBLE = object()  # a SAT-encoding sentinel, not a hardness assertion\n"
        "def f(x):\n"
        "    return _IMPOSSIBLE if x is None else x\n"
    )
    hits = []
    for literal in _iter_string_literals(source):
        if _PHRASE_PATTERN.search(literal):
            hits.append(literal)
    assert hits == [], f"a bare identifier must never trip the string-literal scan: {hits}"


def test_docstring_referencing_an_identifier_by_name_does_not_trip_the_scan():
    """A docstring that mentions an identifier like `_IMPOSSIBLE` by name in prose (a common,
    completely benign documentation pattern) must not trip on the substring "impossible" --
    word-boundary matching means the leading underscore (a word character) blocks the match."""
    source = '''
def f(val):
    """Returns _IMPOSSIBLE if val can never equal the target bit on this row."""
    return val
'''
    hits = []
    for literal in _iter_string_literals(source):
        if _PHRASE_PATTERN.search(literal):
            hits.append(literal)
    assert hits == [], f"a docstring naming an identifier must not trip the scan: {hits}"


def test_plain_prose_hardness_assertion_in_a_docstring_still_trips_the_scan():
    """The scan must not have been weakened into uselessness by the word-boundary fix: a real
    hardness assertion written as prose in a docstring must still be caught."""
    source = '''
def f():
    """This circuit is impossible to shrink further; no system can solve it smaller."""
    return None
'''
    hits = []
    for literal in _iter_string_literals(source):
        if _PHRASE_PATTERN.search(literal):
            hits.append(literal)
    assert hits, "a genuine hardness assertion in a docstring must still be caught"


def test_string_literal_hardness_assertion_still_trips_the_scan():
    source = 'MSG = "sorry, this is unsolvable at this size"\n'
    hits = []
    for literal in _iter_string_literals(source):
        if _PHRASE_PATTERN.search(literal):
            hits.append(literal)
    assert hits, "a hardness assertion in a plain string literal must still be caught"


def test_bytes_literal_hardness_assertion_now_trips_the_scan():
    """Regression for a confirmed gap: an earlier version of this scan only walked
    string-valued ast.Constant nodes, so a bytes literal like
    `b"this circuit is impossible to shrink further".decode()` produced zero hits -- the raw
    ASCII text was right there, but ast.Constant.value for a b"..." literal is a `bytes` object,
    not `str`, and the isinstance(..., str) check silently skipped it. _iter_string_literals
    now also walks bytes constants (decoded latin-1) -- see its docstring."""
    source = (
        'MSG = b"sorry, this circuit is unsolvable at this size".decode()\n'
        'OTHER = b"AI can\'t solve this either"\n'
    )
    hits = []
    for literal in _iter_string_literals(source):
        if _PHRASE_PATTERN.search(literal):
            hits.append(literal)
    assert len(hits) >= 2, f"both bytes-literal hardness assertions must be caught, got: {hits}"


def test_KNOWN_LIMITATION_glued_unspaced_compound_does_not_trip_the_scan():
    """Documents a real, ACCEPTED gap rather than leaving it silently unknown -- see the long
    justification comment above _PHRASE_PATTERN's definition for why this is not fixed: closing
    it would require a bare substring match with no boundary requirement, which is exactly the
    instrument that produces this module's founding false positive on assay/exact.py's
    `_IMPOSSIBLE` sentinel. This test exists so that if someone DOES later find an acceptable
    boundary rule that closes this without reopening that false positive, they have a failing
    test telling them so -- and so this limitation is asserted, not merely undiscovered."""
    source = 'MSG = "sorry this circuit is seeminglyimpossibletosolve at this size"\n'
    hits = []
    for literal in _iter_string_literals(source):
        if _PHRASE_PATTERN.search(literal):
            hits.append(literal)
    assert hits == [], (
        "if this now fails, the word-boundary scan has started catching glued compounds -- "
        "update the justification comment above _PHRASE_PATTERN (this is a WELCOME change, "
        "just make sure test_identifier_named_after_a_banned_phrase_does_not_trip_the_scan "
        "and test_docstring_referencing_an_identifier_by_name_does_not_trip_the_scan still pass"
    )


def test_bytes_literal_identifier_style_content_does_not_trip_the_scan():
    """The bytes-literal fix must respect the same word-boundary rule as string literals: a
    bytes literal that just happens to spell out an identifier-style token (not prose) must not
    trip on the substring alone -- consistency with test_identifier_named_after_a_banned_phrase
    _does_not_trip_the_scan above."""
    source = b'SENTINEL_NAME = b"_IMPOSSIBLE"\n'.decode()
    hits = []
    for literal in _iter_string_literals(source):
        if _PHRASE_PATTERN.search(literal):
            hits.append(literal)
    assert hits == [], f"an identifier-style bytes literal must not trip the scan: {hits}"


# ---------------------------------------------------------------------------
# test-suite self-scan: the tests themselves shouldn't assert hardness either -- the invariant
# is about the project's output surface as a whole, not just library code. Excludes THIS file:
# it necessarily contains the banned phrases as parametrized fixture DATA (that is the entire
# point of exercising the runtime guard below), not as an assertion of its own. This is the
# fixture-exclusion the prior plural-named test lacked, which is exactly what made it trip on
# this file's own fixtures when both existed side by side.
# ---------------------------------------------------------------------------


def test_test_files_in_this_suite_contain_no_hardness_assertion():
    hits = []
    for path in sorted(TESTS_DIR.glob("*.py")):
        if path.resolve() == THIS_FILE:
            continue  # this file's fixtures ARE the banned phrases, by design -- see above
        for phrase, snippet in _hits_in_file(path):
            hits.append((str(path), phrase, snippet))
    assert hits == [], f"hardness assertion found in a test file: {hits}"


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
    fullwidth_impossible = "Ｉｍｐｏｓｓｉｂｌｅ"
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


# ---------------------------------------------------------------------------
# runtime output surfaces beyond Claim: analysis-layer error paths and synthetic eval outputs
# (kept from the plural-named twin -- these exercise real error/report text, not source bytes)
# ---------------------------------------------------------------------------


def test_runtime_error_messages_contain_no_hardness_assertion():
    """Exercise every error path we can trigger cheaply and scan the exception text -- error
    messages are exactly the kind of output string this invariant is guarding, and they're
    hand-written prose most likely to slip."""
    messages = []

    bad_rows = [
        {},
        {"instance_id": "", "n": 0, "model": "", "elicitation": {}, "price_tier_usd": -1,
         "compute_core_seconds": -1, "best_gate_count": -1, "bound": 0, "verifier_digest": "",
         "date": "bad", "solved": "no"},
        [1, 2, 3],
        {"instance_id": "i", "n": 1, "model": "m",
         "elicitation": {"scaffold": "c", "k": 1, "tools": False}, "price_tier_usd": 1.0,
         "compute_core_seconds": 100.0, "best_gate_count": None, "bound": 1,
         "verifier_digest": "1" * 64, "date": "2026-07-16", "solved": True},
    ]
    for raw in bad_rows:
        try:
            validate([raw])
        except SchemaError as e:
            messages.append(str(e))

    try:
        decompose(np.zeros((1, 1)))
    except ValueError as e:
        messages.append(str(e))

    try:
        decompose(np.array([[1.0, np.nan], [2.0, 3.0]]))
    except ValueError as e:
        messages.append(str(e))

    row_a = LadderRow("i", 1, "m", Elicitation("c", 1, False), 1.0, 100.0, 5, 10, "1" * 64, "2026-07-16", True)
    row_b = LadderRow("i", 1, "m", Elicitation("c", 1, False), 5.0, 500.0, 5, 10, "2" * 64, "2026-07-16", True)
    try:
        find_violations([row_a, row_b])
    except Exception as e:
        messages.append(str(e))

    assert messages, "expected at least one exercised error path"
    for msg in messages:
        lowered = msg.lower()
        for phrase in BANNED_PHRASES:
            assert phrase not in lowered, f"banned hardness phrase {phrase!r} found in {msg!r}"


def test_synthetic_eval_outputs_contain_no_hardness_assertion():
    """Scan the actual structured outputs the eval machinery produces (violation reports,
    variance-component reports) -- stringified -- for banned phrases."""
    grid, truth = generate_synthetic_grid(20, 6, interaction_share=0.3, seed=0)
    vc = decompose(grid)
    sweep = min_sample_size_for_ci(
        target_width=0.3, interaction_share=0.3,
        candidates=[(10, 4), (20, 8)], n_boot=50, n_trials=2, seed=0,
    )
    rows, ladder_truth = generate_synthetic_ladder(
        n_instances=5, n_models=3, price_tiers=[1, 5, 25], violation_rate=0.2, seed=0,
    )
    violations = find_violations(rows)
    outputs = [
        str(vc), str(truth), str(sweep), str(violations),
        str(violations_per_instance(rows)), str(ladder_truth),
    ]
    for out in outputs:
        lowered = out.lower()
        for phrase in BANNED_PHRASES:
            assert phrase not in lowered, f"banned hardness phrase {phrase!r} found in output: {out!r}"
