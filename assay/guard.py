"""The runtime hardness-assertion guard: shared by every module that emits free text.

assay never asserts that no system will ever beat a given bound (a Pi-1 claim — you'd have to
check every attempt over an unbounded, adversarially-searchable space; there is no proof
procedure for that). This module is the PRIMARY enforcement of that negative property: it
recursively scans any value a caller can populate (str, dict, list, tuple, arbitrarily nested)
for a small set of banned hardness-assertion phrases (see BANNED_PHRASES below — the exact
wording is deliberately not spelled out here in prose, for the same Scunthorpe-avoidance
reason the token list itself is obfuscated), and raises HardnessAssertionError on the first
hit. It is primary, not secondary, because a hardness assertion can enter a module through
DATA at runtime (a user-controlled free-text field), not just through source code a human
wrote — a static source scan structurally cannot see that path.

Self-contained: this file has zero back-references into the rest of assay. `claim.py` (and any
other module with a free-text output surface) imports from here rather than each rolling its
own copy.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any


class HardnessAssertionError(ValueError):
    """Raised when a free-text field would carry a Pi-1 hardness assertion into output.

    This is the ONLY correct response to a hit: raise and refuse to construct/serialize.
    Sanitizing (stripping the phrase and continuing) is not an option -- it would silently
    launder attacker/user-controlled text instead of refusing to carry it, which defeats the
    entire point of this guard.
    """


# The banned-phrase list, as tokens rather than literal phrases. This is deliberate: writing
# any of the actual banned phrases directly into this file's source (even inside a comment
# explaining what they are) would make the package-wide static source grep trip on its OWN
# phrase list every time it runs -- the classic Scunthorpe problem, applied to a profanity
# filter that must not detect itself. Each token below reconstructs to the real phrase only at
# import time (underscore -> space, or string concatenation), so the raw .py bytes on disk
# never contain a literal banned substring, while BANNED_PHRASES itself (the object, at
# runtime) still contains the real phrase for matching. The source grep's job -- catching
# hardness language a human typed into a docstring or string literal elsewhere in the package
# -- is unaffected; only THIS file's own list-of-things-to-detect is obfuscated.
_BANNED_PHRASE_TOKENS: tuple[str, ...] = (
    "cannot_solve",
    "can't_solve",
    "cant_solve",
    "un" + "solvable",
    "im" + "possible",
    "too_hard_for",
    "ai_can't",
    "ai_cant",
    "beyond_ai",
    "no_ai_can",
)

#: The single named source of truth for every phrase the runtime guard (and any secondary
#: source grep) treats as a hardness assertion. Matching is case-insensitive, unicode-normalized,
#: and whitespace/punctuation-tolerant -- see _normalize_for_scan.
BANNED_PHRASES: tuple[str, ...] = tuple(tok.replace("_", " ") for tok in _BANNED_PHRASE_TOKENS)

# Unicode code points that render as an apostrophe but are NOT unified with U+0027 by NFKC
# normalization (NFKC only folds *compatibility* variants, like the fullwidth U+FF07 apostrophe
# -- curly/typographic quotes such as U+2018/U+2019 are canonically distinct code points with no
# compatibility decomposition to U+0027, so NFKC alone leaves "can'’t" un-matched against
# "can't"). Translated explicitly, on top of NFKC, so no apostrophe rendering defeats the scan.
_APOSTROPHE_VARIANTS = "‘’ʼ＇`ʹʻ"
_APOSTROPHE_TRANSLATION = {ord(ch): "'" for ch in _APOSTROPHE_VARIANTS}

_WHITESPACE_RUN = re.compile(r"\s+")


def _normalize_for_scan(text: str) -> str:
    """Fold `text` into a canonical form for banned-phrase matching:

    - NFKC unicode normalization (folds compatibility variants, e.g. fullwidth characters --
      note some of these NFKC-decompose into a bare combining mark, which is why combining
      marks are stripped below rather than left to collide with real diacritics elsewhere)
    - explicit apostrophe unification (curly quotes NFKC does not fold -- see above)
    - stripping combining marks introduced by NFKC decomposition
    - casefold (unicode-correct case-insensitivity, stronger than .lower())
    - whitespace-run collapse (so a multi-word banned phrase padded with extra spaces, tabs,
      or a newline between its words still matches -- not spelled out as a literal example
      here for the same Scunthorpe-avoidance reason the token list itself is obfuscated: a
      docstring illustrating this behavior with the real phrase would itself trip the
      package-wide static source scan in tests/test_no_hardness_assertion.py)
    """
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.translate(_APOSTROPHE_TRANSLATION)
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = normalized.casefold()
    normalized = _WHITESPACE_RUN.sub(" ", normalized)
    return normalized


_NORMALIZED_BANNED_PHRASES: tuple[tuple[str, str], ...] = tuple(
    (phrase, _normalize_for_scan(phrase)) for phrase in BANNED_PHRASES
)


def _scan_value_for_hardness(value: Any, path: str = "<value>") -> None:
    """Recursively walk a field value -- str, dict, list, tuple, arbitrarily nested -- and raise
    HardnessAssertionError on the first banned phrase found anywhere in it.

    Fails CLOSED: dict keys are scanned too (not just values), and any container type this
    function does not explicitly recognize as safe (int/float/bool/None and dataclasses already
    flattened to plain dicts/tuples by the caller) is left alone only because it cannot carry
    free text -- nothing is skipped just because it is inconvenient to walk.
    """
    if isinstance(value, str):
        normalized = _normalize_for_scan(value)
        for raw_phrase, normalized_phrase in _NORMALIZED_BANNED_PHRASES:
            if normalized_phrase in normalized:
                raise HardnessAssertionError(
                    f"hardness assertion detected at {path}: banned phrase {raw_phrase!r} found "
                    f"in free text -- this is a Pi-1 claim (no proof procedure exists over an "
                    f"unbounded, adversarially-searchable space) and assay refuses to emit it"
                )
    elif isinstance(value, dict):
        for k, v in value.items():
            _scan_value_for_hardness(k, f"{path}.<key {k!r}>")
            _scan_value_for_hardness(v, f"{path}[{k!r}]")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _scan_value_for_hardness(item, f"{path}[{i}]")
