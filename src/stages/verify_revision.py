"""Stage 8 - check the agency's revised artwork against the finished brief.

The agency sends back a revised artwork file. This stage answers, for every
brief row and every "Do not change" item: was it done, missed, or changed when
it should not have been?

There is deliberately NO model call here. Every verdict comes from plain text
matching on the PDF's live text layer, so it is free, deterministic, runs with
no API key, and every verdict can be explained by pointing at the text.

Two matching rules, and why they differ:

* "Is the OLD value still printed?" uses a STRICT match (the whole value,
  ignoring only typography and line breaks). The lenient grounding match
  counts a value as present when 85% of its words are there, which would call
  a long ingredients list "still printed" after a one-word change.
* "Is the NEW value printed?" tries strict first, then - for long copy only
  (5+ words) - falls back to the lenient match, and says so
  (`approximate=True`) when it does. Short values must match word for word.

The original artwork is needed too: a row whose current value was never
printed as text on the original (a picture, or text the model read
differently) cannot be judged by text, so it gets "check_by_eye" instead of a
guess.
"""

from __future__ import annotations

import difflib

from src.models import (
    Artwork,
    Brief,
    BriefRow,
    Page,
    ProtectCheck,
    ProtectedElement,
    RevisionCheckReport,
    RoundComparison,
    RowCheck,
    TextHit,
    TextSpan,
    UnrequestedChange,
)
from src.normalise import normalise, value_is_grounded
from src.stages.pack_checks import run_pack_checks
from src.stages.picture_diff import compare_page

NO_TEXT_LAYER = (
    "The revised artwork has no live text layer (a flat image), so nothing can "
    "be matched as text. Check this by eye."
)
NOT_TEXT_ON_ORIGINAL = (
    "The current value is not printed as text on the original artwork (a "
    "picture, or text read differently), so text matching cannot tell whether "
    "it changed. Check this by eye."
)


# --------------------------------------------------------------------------
# Finding text, with its position
# --------------------------------------------------------------------------


def _page_index(page: Page) -> tuple[str, list[tuple[int, int, TextSpan]]]:
    """The page's text as one normalised string, plus where each span sits in it.

    Spans are normalised one by one and joined with a single space, so a value
    broken across two lines on the pack still matches as one string, and any
    match can be traced back to the spans (and so the bbox) it came from.
    """
    parts: list[str] = []
    placed: list[tuple[int, int, TextSpan]] = []
    pos = 0
    for span in page.spans:
        text = normalise(span.text)
        if not text:
            continue
        if parts:
            pos += 1  # the space that joins this span to the previous one
        placed.append((pos, pos + len(text), span))
        parts.append(text)
        pos += len(text)
    return " ".join(parts), placed


def _at_word_boundary(text: str, start: int, end: int) -> bool:
    """True unless the match is glued to a letter or digit on either side.

    Stops "480 g" from matching inside "1480 g".
    """
    before_ok = start == 0 or not text[start - 1].isalnum() or not text[start].isalnum()
    after_ok = end == len(text) or not text[end].isalnum() or not text[end - 1].isalnum()
    return before_ok and after_ok


def _union(boxes: list[list[float]]) -> list[float]:
    """The smallest box that covers all the given boxes."""
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def find_text(value: str, artwork: Artwork) -> list[TextHit]:
    """Every place `value` is printed, word for word, in the artwork's live text.

    "Word for word" ignores only typography: curly vs straight quotes, '&' vs
    'and', case, and line breaks. Returns an empty list for a flat image.
    """
    needle = normalise(value)
    if not needle:
        return []
    hits: list[TextHit] = []
    for page in artwork.pages:
        text, placed = _page_index(page)
        start = text.find(needle)
        while start != -1:
            end = start + len(needle)
            if _at_word_boundary(text, start, end):
                touched = [span.bbox for (a, b, span) in placed if a < end and b > start]
                hits.append(TextHit(page=page.number, bbox=_union(touched)))
            start = text.find(needle, end)  # non-overlapping: carry on after this match
    return hits


# --------------------------------------------------------------------------
# Small helpers for the verdict rules
# --------------------------------------------------------------------------


def _is_waiting(new_value: str) -> bool:
    """The brief has no value yet, so there is nothing for the agency to have done."""
    return new_value in ("", "none", "null", "n/a", "tbc", "tbd") or new_value.startswith(
        "to be supplied"
    )


def _is_removal(row: BriefRow, new_value: str) -> bool:
    """'Remove', and the barcode instruction 'Leave barcode area empty ...'."""
    if row.pending_item or new_value.startswith("remove"):
        return True
    return new_value.startswith("leave") and "empty" in new_value


LOOSE_MATCH_MIN_WORDS = 5


def _allows_loose_match(new_value: str) -> bool:
    """Only long copy may match loosely (words present, order or punctuation off).

    The loose match looks for each word anywhere on the page, so for a short
    value it proves nothing: "per pack (600 g)" would "match" an untouched
    "per pack (480 g)" header plus a "600 g" printed somewhere else. Short
    values - weights, headers, codes - must match word for word.
    """
    return len(new_value.split()) >= LOOSE_MATCH_MIN_WORDS


# How far (PDF points) new text may sit from where the old text was and still
# count as "in the same place". Small: a few points of re-set type, not a panel away.
NEAR_MARGIN = 6.0


def _near(a: TextHit, b: TextHit, margin: float = NEAR_MARGIN) -> bool:
    """True when two hits are on the same page and their boxes touch (within `margin`)."""
    if a.page != b.page:
        return False
    return (
        a.bbox[0] <= b.bbox[2] + margin
        and b.bbox[0] <= a.bbox[2] + margin
        and a.bbox[1] <= b.bbox[3] + margin
        and b.bbox[1] <= a.bbox[3] + margin
    )


def _text_in_place(artwork: Artwork, spots: list[TextHit]) -> list[tuple[str, TextHit]]:
    """Every span of `artwork` printed where one of `spots` was: (its text, where)."""
    found = []
    for page in artwork.pages:
        for span in page.spans:
            if not span.text.strip():
                continue  # an empty span prints nothing
            hit = TextHit(page=page.number, bbox=span.bbox)
            if any(_near(hit, spot) for spot in spots):
                found.append((span.text, hit))
    return found


def _short(text: str, limit: int = 60) -> str:
    """Quote a value in an evidence sentence without letting it run on."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _pages(hits: list[TextHit]) -> str:
    """'page 1' or 'pages 1, 2' - where the hits are."""
    numbers = sorted({h.page for h in hits})
    label = "page" if len(numbers) == 1 else "pages"
    return f"{label} {', '.join(str(n) for n in numbers)}"


# --------------------------------------------------------------------------
# The verdicts
# --------------------------------------------------------------------------


def check_row(row: BriefRow, original: Artwork, revised: Artwork) -> RowCheck:
    """Judge one brief row. See the verdict table in the module docstring."""
    new = normalise(row.new_value)
    base = {
        "row_id": row.id,
        "element": row.element,
        "current_value": row.current_value,
        "new_value": row.new_value,
    }

    # 1. Nothing to check yet, or nothing we can check by text.
    if _is_waiting(new):
        return RowCheck(
            **base,
            verdict="waiting",
            evidence="The brief has no new value yet, so there is nothing to check.",
        )
    if not revised.has_live_text:
        return RowCheck(**base, verdict="check_by_eye", evidence=NO_TEXT_LAYER)
    # Where the old value sat on the original: the new value belongs there.
    original_spots = find_text(row.current_value, original)
    if not original_spots:
        return RowCheck(**base, verdict="check_by_eye", evidence=NOT_TEXT_ON_ORIGINAL)

    old_hits = find_text(row.current_value, revised)
    old_quoted = f'"{_short(row.current_value)}"'

    # 2. Removals (including the empty barcode area): only the old value matters.
    if _is_removal(row, new):
        if old_hits:
            return RowCheck(
                **base,
                verdict="missed",
                evidence=f"Should be removed, but {old_quoted} is still printed ({_pages(old_hits)}).",
                old_value_hits=old_hits,
            )
        # "Leave the area empty" means empty: a DIFFERENT value printed in the
        # old spot (say, a barcode with the wrong digits) is not done either.
        if row.pending_item or (new.startswith("leave") and "empty" in new):
            squatters = _text_in_place(revised, original_spots)
            if squatters:
                text, hit = squatters[0]
                return RowCheck(
                    **base,
                    verdict="missed",
                    evidence=(
                        f"The area should be left empty, but \"{_short(text)}\" is printed "
                        f"where {old_quoted} was."
                    ),
                    old_value_hits=[hit],
                )
        return RowCheck(**base, verdict="done", evidence=f"Removed: {old_quoted} is no longer printed.")

    # 3. Replacements: is the new value printed, and is the old one gone?
    new_hits = find_text(row.new_value, revised)
    # Only text the revision ADDED counts: if "600 g" was already printed
    # somewhere on the original, finding it again proves nothing.
    new_present = len(new_hits) > len(find_text(row.new_value, original))
    # ...and it should be printed where the old value was. A "600 g" found
    # inside "per pack (600 g)" says nothing about the front net weight.
    in_place = [h for h in new_hits if any(_near(h, spot) for spot in original_spots)]
    approximate = False
    if not new_hits and _allows_loose_match(new) and value_is_grounded(
        row.new_value, revised.extracted_text()
    ):
        # Lenient fallback, but only if the original did not already match loosely.
        if not value_is_grounded(row.new_value, original.extracted_text()):
            new_present = approximate = True

    # If the new value contains the old one ("Oats" -> "Oats (60%)"), every
    # printed new value is also an old hit; only the extra ones are leftovers.
    if normalise(row.current_value) in new:
        old_present = len(old_hits) > len(new_hits)
    else:
        old_present = bool(old_hits)
    leftovers = old_hits if old_present else []

    new_quoted = f'"{_short(row.new_value)}"'
    loose = " (approximate match, not word for word)" if approximate else ""
    # Printed, but not where the old value was (an approximate match has no position).
    moved = new_present and not approximate and not in_place
    if moved and old_present:
        # The old value is still in its place; the new one only turns up
        # elsewhere - most likely as part of a different row's change.
        verdict, evidence = (
            "missed",
            f"{old_quoted} is still printed ({_pages(old_hits)}). {new_quoted} is printed "
            "elsewhere on the pack, but not where the old value was.",
        )
    elif moved:
        verdict, evidence = (
            "done",
            f"{new_quoted} is printed and {old_quoted} is gone - but the new value is in a "
            "different place from the old one. Check the position by eye.",
        )
    elif new_present and not old_present:
        verdict, evidence = "done", f"{new_quoted} is printed{loose} and {old_quoted} is gone."
    elif new_present and old_present:
        verdict, evidence = (
            "partly_done",
            f"{new_quoted} is printed{loose}, but {old_quoted} is still printed too "
            f"({_pages(old_hits)}).",
        )
    elif old_present:
        verdict, evidence = (
            "missed",
            f"{old_quoted} is still printed ({_pages(old_hits)}) and {new_quoted} is not.",
        )
    else:
        verdict, evidence = (
            "not_found",
            f"Neither {old_quoted} nor {new_quoted} is printed word for word. "
            "The text may have been reworded - check by eye.",
        )

    return RowCheck(
        **base,
        verdict=verdict,
        evidence=evidence,
        old_value_hits=leftovers,
        new_value_hits=new_hits,
        approximate=approximate,
        moved=moved,
    )


def check_protected(item: ProtectedElement, original: Artwork, revised: Artwork) -> ProtectCheck:
    """A 'Do not change' item must still be printed exactly as on the original."""
    base = {
        "element": item.element,
        "current_value": item.current_value,
        "element_id": item.element_id,
    }
    if not revised.has_live_text:
        return ProtectCheck(**base, verdict="check_by_eye", evidence=NO_TEXT_LAYER)

    before = find_text(item.current_value, original)
    if not before:
        return ProtectCheck(**base, verdict="check_by_eye", evidence=NOT_TEXT_ON_ORIGINAL)

    after = find_text(item.current_value, revised)
    quoted = f'"{_short(item.current_value)}"'
    if len(after) >= len(before):
        return ProtectCheck(**base, verdict="unchanged", evidence=f"{quoted} is still printed exactly as before.")
    if after:
        return ProtectCheck(
            **base,
            verdict="changed",
            evidence=f"{quoted} was printed {len(before)} times on the original but only "
            f"{len(after)} in the revision.",
        )
    return ProtectCheck(
        **base,
        verdict="changed",
        evidence=f"{quoted} is no longer printed exactly as before, but the brief says do not change it.",
    )


def check_revision(brief: Brief, original: Artwork, revised: Artwork) -> RevisionCheckReport:
    """Check every brief row and every 'Do not change' item against the revision.

    Pure function: no model call, no file I/O. The caller loads both artworks
    with `src.ingest.load_artwork`.
    """
    report = RevisionCheckReport(
        revised_path=revised.path,
        revised_has_live_text=revised.has_live_text,
        # The revision must add up on its own too: right barcode digit, one
        # net weight everywhere, a nutrition panel that follows from itself.
        pack_checks=run_pack_checks(revised),
    )
    for row in brief.rows:
        if row.status == "rejected":  # a rejected row is not part of the brief
            continue
        report.rows.append(check_row(row, original, revised))
    for item in brief.do_not_change:
        report.protected.append(check_protected(item, original, revised))
    if original.has_live_text and revised.has_live_text:
        report.unrequested = find_unrequested_changes(brief, original, revised)
    _compare_pictures(report, brief, original, revised)
    return report


# --------------------------------------------------------------------------
# Pictures: what text matching cannot see
# --------------------------------------------------------------------------


def _compare_pictures(report: RevisionCheckReport, brief: Brief, original: Artwork, revised: Artwork) -> None:
    """Compare the renders outside the text, and use that to settle picture items.

    The pixel comparison says WHERE pictures changed, never what changed. So
    it is only used to rule things out:
      * a picture row ("Remove the honey drop") on a page where NO picture
        changed cannot have been done -> missed
      * a protected picture on a pack where NO picture changed anywhere is
        untouched -> unchanged
    Otherwise the item stays "check by eye", now pointing at the changed areas.
    """
    if len(original.pages) != len(revised.pages):
        return
    changes = []
    for before, after in zip(original.pages, revised.pages):
        page_changes = compare_page(before, after)
        if page_changes is None:
            return  # cannot compare: leave every picture item to the eye
        changes += page_changes
    report.pictures_compared = True
    report.picture_changes = changes

    rows = {row.id: row for row in brief.rows}
    for check in report.rows:
        if check.evidence != NOT_TEXT_ON_ORIGINAL:
            continue
        page = rows[check.row_id].page if check.row_id in rows else None
        on_page = [c for c in changes if page is None or c.page == page]
        if not on_page:
            check.verdict = "missed"
            check.evidence = (
                "This is a picture, and no picture on the page changed between the original "
                "and the revision - so it has not been changed as the brief asks."
            )
        else:
            check.evidence = (
                f"This is a picture. {len(on_page)} picture area(s) changed on the page - "
                "check by eye that this is one of them."
            )
            check.old_value_hits = [TextHit(page=c.page, bbox=c.bbox) for c in on_page]

    for item in report.protected:
        if item.evidence != NOT_TEXT_ON_ORIGINAL:
            continue
        if not changes:
            item.verdict = "unchanged"
            item.evidence = "This is a picture, and no picture anywhere on the pack changed."
        else:
            item.evidence = (
                f"This is a picture. {len(changes)} picture area(s) changed on the pack - "
                "check by eye that this item is not one of them."
            )


# --------------------------------------------------------------------------
# Changes nobody asked for
# --------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    """Normalised words with surrounding punctuation stripped, for comparison."""
    return [w for w in (t.strip(",.;:()") for t in normalise(text).split()) if w]


def _contains_words(haystack: list[str], needle: list[str]) -> bool:
    """True when `needle` appears in `haystack` as consecutive words."""
    if not needle or len(needle) > len(haystack):
        return False
    return any(haystack[i : i + len(needle)] == needle for i in range(len(haystack) - len(needle) + 1))


def _explaining_values(brief: Brief) -> list[list[str]]:
    """Every value that may legitimately change: what the rows replace, add and protect."""
    values: list[str] = []
    for row in brief.rows:
        if row.status == "rejected":
            continue
        values.append(row.current_value)
        new = normalise(row.new_value)
        if not _is_waiting(new) and not _is_removal(row, new):
            values.append(row.new_value)
    # A protected item that changed is already reported by check_protected.
    values += [item.current_value for item in brief.do_not_change]
    return [w for w in (_words(v) for v in values) if w]


# A run of this many words shared with a brief value excuses those words even
# in the middle of a chunk. Shorter runs only count at the edges (see below),
# so a lone "kg" is never excused by "480 g".
MIN_SHARED_RUN = 3


def _explained(chunk: str, values: list[list[str]]) -> bool:
    """A changed chunk is explained when every word in it is accounted for by the brief.

    A word is accounted for when it is part of a run shared with some brief
    value, and that run is the whole chunk, the whole value, at least
    MIN_SHARED_RUN words long, or where the chunk's end meets the value's
    start (or the reverse). The last case matters when two requested changes
    sit side by side and the comparison fuses them into one chunk: "a splash
    of crunch (21.2" is the end of the new marketing line plus the start of
    the new ounce figure.
    """
    words = _words(chunk)
    if not words:
        return True  # punctuation only
    covered = [False] * len(words)
    for value in values:
        for i in range(len(words)):
            for j in range(len(value)):
                run = 0
                while i + run < len(words) and j + run < len(value) and words[i + run] == value[j + run]:
                    run += 1
                if not run:
                    continue
                # Chunk end meets value start, or the reverse (two changes fused).
                at_edges = (i == 0 and j + run == len(value)) or (i + run == len(words) and j == 0)
                # Both start together, or both end together: "NET WT" opening
                # both the chunk "NET WT 600 g" and the old value "NET WT 480 g".
                aligned = run >= 2 and (
                    (i == 0 and j == 0) or (i + run == len(words) and j + run == len(value))
                )
                if run >= MIN_SHARED_RUN or run in (len(words), len(value)) or at_edges or aligned:
                    covered[i : i + run] = [True] * run
    return all(covered)


CONTEXT_WORDS = 3


def _context(words: list[str], start: int, end: int) -> str:
    """The changed words in [brackets], with a few words either side."""
    before = words[max(0, start - CONTEXT_WORDS) : start]
    after = words[end : end + CONTEXT_WORDS]
    lead = "... " if start > CONTEXT_WORDS else ""
    tail = " ..." if end + CONTEXT_WORDS < len(words) else ""
    return lead + " ".join([*before, "[" + " ".join(words[start:end]) + "]", *after]) + tail


def find_unrequested_changes(
    brief: Brief, original: Artwork, revised: Artwork
) -> list[UnrequestedChange]:
    """Text added or removed in the revision that no brief row asked for.

    Compares the two artworks word by word (Python's difflib), page by page,
    so a paragraph that merely re-wraps onto different lines is not a change.
    Each run of added or removed words is reported unless a brief row's old or
    new value, or a protected item, explains it.
    """
    values = _explaining_values(brief)
    changes: list[UnrequestedChange] = []
    for before_page, after_page in zip(original.pages, revised.pages):
        before = " ".join(s.text for s in before_page.spans).split()
        after = " ".join(s.text for s in after_page.spans).split()
        matcher = difflib.SequenceMatcher(
            None, [normalise(w) for w in before], [normalise(w) for w in after], autojunk=False
        )
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("delete", "replace"):
                removed = " ".join(before[i1:i2])
                if not _explained(removed, values):
                    hits = find_text(removed, original)
                    changes.append(
                        UnrequestedChange(
                            kind="removed", text=removed, page=before_page.number,
                            context=_context(before, i1, i2), bbox=hits[0].bbox if hits else None,
                        )
                    )
            if tag in ("insert", "replace"):
                added = " ".join(after[j1:j2])
                if not _explained(added, values):
                    hits = find_text(added, revised)
                    changes.append(
                        UnrequestedChange(
                            kind="added", text=added, page=after_page.number,
                            context=_context(after, j1, j2), bbox=hits[0].bbox if hits else None,
                        )
                    )
    return changes


# --------------------------------------------------------------------------
# Revision rounds: what was fixed since the last round
# --------------------------------------------------------------------------


def attention_items(report: RevisionCheckReport) -> dict[str, str]:
    """Everything in a report that needs the user's attention, by a stable key.

    The key identifies the item across rounds (a row id, a protected element,
    the exact text of an unrequested change or a pack finding); the value is
    the plain label shown to the user.
    """
    items: dict[str, str] = {}
    for check in report.rows:
        if check.verdict in ("missed", "partly_done"):
            items[f"row:{check.row_id}"] = f"{check.row_id} {check.element}"
    for item in report.protected:
        if item.verdict == "changed":
            items[f"protected:{item.element}"] = f"Do not change: {item.element}"
    for change in report.unrequested:
        items[f"unrequested:{change.kind}:{change.text}"] = f"Nobody asked for this ({change.kind}): {change.text}"
    for finding in report.pack_checks.findings:
        items[f"pack:{finding.title}:{finding.detail}"] = f"Pack check: {finding.title}"
    return items


def compare_rounds(previous: RevisionCheckReport, current: RevisionCheckReport) -> RoundComparison:
    """Fixed, still open, and new problems between two rounds. Pure, no model call."""
    before, after = attention_items(previous), attention_items(current)
    return RoundComparison(
        fixed=[label for key, label in before.items() if key not in after],
        still_open=[label for key, label in after.items() if key in before],
        new_problems=[label for key, label in after.items() if key not in before],
    )
