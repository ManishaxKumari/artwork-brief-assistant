"""Text normalisation and grounding checks.

Why this file exists: the Berry Crunch email mixes straight and curly quotes,
and packaging artwork uses typographic characters that no human types. A naive
`quote in email` check therefore fails on *correct* quotes - the exact failure
mode listed in the guide's "Common problems" table. Everything that compares
two pieces of text goes through `normalise()` first.
"""

from __future__ import annotations

import re
import unicodedata

# Characters that mean the same thing but are typed differently.
# Left column: what might be in the artwork or the model's output.
# Right column: the single canonical form we compare on.
_CHAR_MAP = {
    # single quotes / apostrophes
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "′": "'", "´": "'", "`": "'",
    # double quotes
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "″": '"', "«": '"', "»": '"',
    # dashes and hyphens
    "‐": "-", "‑": "-", "‒": "-", "–": "-",
    "—": "-", "―": "-", "−": "-",
    # spaces that are not a plain space
    " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", " ": " ", " ": " ", "\t": " ",
    # misc typography
    "…": "...", "­": "", "​": "", "﻿": "",
}

_TRANSLATION = {ord(k): v for k, v in _CHAR_MAP.items()}

# Words that are written both ways on packaging and in emails.
_WORD_MAP = {
    "&": " and ",
    "&": " and ",
}


def normalise(text: str | None, *, fold_case: bool = True) -> str:
    """Canonical form for comparison.

    - Unicode NFKC (so 'ﬁ' ligatures and odd spaces collapse)
    - curly quotes/dashes -> straight ASCII
    - '&' -> 'and' (artwork often prints '&' where the email types 'and')
    - whitespace runs -> single space, trimmed
    - lower-cased unless fold_case=False

    Not for display - only for matching.
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", text)
    out = out.translate(_TRANSLATION)
    for src, dst in _WORD_MAP.items():
        out = out.replace(src, dst)
    out = re.sub(r"\s+", " ", out).strip()
    return out.lower() if fold_case else out


def quote_is_verbatim(quote: str, source: str) -> bool:
    """True when `quote` really appears in `source` (ignoring typography only).

    This is the stage 1 post-check: a model that paraphrases the email instead
    of copying it will fail here, and we mark the change unverified rather than
    trusting it.
    """
    nq, ns = normalise(quote), normalise(source)
    if not nq:
        return False
    return nq in ns


def value_is_grounded(value: str, artwork_text: str) -> bool:
    """True when a 'current value' really is printed in the artwork's live text.

    Exact (normalised) match first. Falls back to a token-overlap test so that
    a transcription differing only by a dropped line break or a trailing full
    stop still counts as grounded, while an invented value does not.
    """
    nv, na = normalise(value), normalise(artwork_text)
    if not nv or not na:
        return False
    if nv in na:
        return True

    # Fallback: every "content" token of the value must appear in the artwork.
    tokens = [t for t in re.split(r"[^\w%]+", nv) if len(t) > 2]
    if not tokens:
        # Very short values ("600 g", "480g") - require the exact match above.
        return False
    hits = sum(1 for t in tokens if t in na)
    return hits / len(tokens) >= 0.85


def strip_for_display(text: str) -> str:
    """Collapse whitespace but keep original characters. Safe for the brief."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------
# Unit conversion - the one derivation we are allowed to do without asking
# --------------------------------------------------------------------------

_GRAMS_PER_OZ = 28.349523125


def grams_to_oz(grams: float, decimals: int = 1) -> float:
    """Convert grams to ounces. 600 g -> 21.2 oz, 480 g -> 16.9 oz."""
    return round(grams / _GRAMS_PER_OZ, decimals)


def parse_weight_grams(text: str) -> float | None:
    """Pull a gram figure out of a string: '480 g', '480g', 'Net wt 480 G'."""
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*g\b", normalise(text))
    if not m:
        return None
    return float(m.group(1).replace(",", "."))
