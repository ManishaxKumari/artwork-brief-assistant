"""Phase 5 - conflict detection and follow-up questions.

Four kinds of trouble, from the guide's A4 table:

  (a) email vs artwork   - the email names text that is not on the pack, or
                           contradicts what is printed
  (b) artwork vs itself  - the same fact printed twice with different values
  (c) email vs task text - "three changes" versus what the email contains
  (d) missing value      - something a row needs that nobody has supplied

Deliberately NOT a question: the barcode. A value that is simply not available
yet is a pending row with a named owner, because nobody in this conversation
can answer it. Asking would be noise.
"""

from __future__ import annotations

import re

from src.llm import forced_tool_call
from src.models import (
    BriefRow,
    ChangeList,
    Inventory,
    Question,
    QuestionList,
)
from src.normalise import normalise, value_is_grounded

SYSTEM = """\
You review a draft packaging revision brief and raise ONLY the questions that
block a correct brief. You are talking to a busy brand manager, not an analyst.

Raise a question for:

(a) EMAIL vs ARTWORK - the email refers to text that is not printed on the
    pack, or differs from it word for word; or the email states something the
    artwork contradicts. Quote BOTH sides in `evidence`.
(b) ARTWORK vs ITSELF - the same fact printed in two places with different
    values. Ask which is authoritative.
(c) GROUPING - the task statement says the product team made "three changes"
    but the email contains more items. Ask the manager to confirm the grouping,
    once, stating how you grouped them.
(d) MISSING INFORMATION that a row needs: new nutrition values, servings per
    pack, the new declared ingredient order, whether a dietary logo still
    applies, how to handle the human-readable digits under a cleared barcode.

Rules:

* Ask ONLY what blocks a correct brief. A handful of high-value questions, not
  twenty nervous ones. If a row can be written correctly without the answer,
  do not ask.
* MERGE duplicates. One question about ingredient order, not one per
  ingredient.
* Each question must be answerable in ONE LINE by a non-technical person. No
  jargon, no compound questions.
* `evidence` must quote the exact text the question is about - the email line
  and/or the artwork value. A question with no evidence is not useful.
* Offer 2-3 `suggested_answers` where there is a sensible shortlist (for
  example for a vegan logo: "Yes, it now applies", "No, keep as is",
  "Checking with certification"). Leave it empty for open numeric answers.
* `blocks_rows` lists the row ids the answer unblocks.
* NEVER ask for the barcode digits or when the barcode will arrive. That is a
  pending item with a known owner, not a question.
* NEVER ask a question whose answer you could read off the artwork inventory.

Use ids Q1, Q2, Q3 ... in priority order, most blocking first.
"""


def _format_rows(rows: list[BriefRow]) -> str:
    lines = []
    for row in rows:
        flags = []
        if row.needs_confirmation:
            flags.append("needs_confirmation")
        if not row.verified_on_artwork:
            flags.append("not-grounded")
        if row.pending_item:
            flags.append("pending")
        lines.append(
            f"- {row.id} | origin={row.origin} | element={row.element} "
            f"({row.element_id}) | {' '.join(flags) or 'ok'}\n"
            f"    current : {row.current_value}\n"
            f"    new     : {row.new_value}\n"
            f"    source  : {row.source}"
        )
    return "\n".join(lines)


def _format_inventory(inventory: Inventory) -> str:
    return "\n".join(
        f"- {e.id} | {e.kind} | {e.panel}/{e.region} | {e.current_value}"
        for e in inventory.elements
    )


def _format_changes(changes: ChangeList) -> str:
    lines = [
        f"- {c.id} | {c.target} | action={c.action} | status={c.status} | "
        f"new={c.new_value!r} | quote=\"{c.source_quote}\""
        for c in changes.changes
    ]
    if changes.grouping_note:
        lines.append(f"\nGrouping note: {changes.grouping_note}")
    return "\n".join(lines)


def find_issues(
    changes: ChangeList,
    inventory: Inventory,
    rows: list[BriefRow],
    candidate_questions: list[str] | None = None,
    task_statement_change_count: int = 3,
) -> QuestionList:
    """Stage 4: produce the blocking questions, model-written then filtered."""
    deterministic = detect_mechanically(changes, inventory, rows, task_statement_change_count)

    content = (
        f"<requested_changes>\n{_format_changes(changes)}\n</requested_changes>\n\n"
        f"<artwork_inventory>\n{_format_inventory(inventory)}\n</artwork_inventory>\n\n"
        f"<draft_rows>\n{_format_rows(rows)}\n</draft_rows>\n\n"
        f"<candidate_questions_from_impact_stage>\n"
        f"{chr(10).join('- ' + q for q in (candidate_questions or [])) or '(none)'}\n"
        f"</candidate_questions_from_impact_stage>\n\n"
        f"<issues_detected_mechanically>\n"
        f"{chr(10).join('- ' + q.text + '  [' + q.evidence + ']' for q in deterministic) or '(none)'}\n"
        f"</issues_detected_mechanically>\n\n"
        f"The task statement says the product team made "
        f"{task_statement_change_count} changes."
    )

    result = forced_tool_call(
        system=SYSTEM,
        content=content,
        schema_model=QuestionList,
        tool_name="report_questions",
        tool_description="Report only the follow-up questions that block a correct brief",
        max_tokens=6000,
    )

    # The model's questions come first so that, where a mechanical question
    # covers the same rows, the model's better-worded one is the one kept.
    model_questions = validate_blocked_rows(list(result.questions), rows)
    deterministic = validate_blocked_rows(deterministic, rows)

    # The mechanical "what is the new value for X?" questions are a BACKSTOP:
    # they guarantee no unresolved row goes unasked. Where the model has
    # already written a question covering that row, its wording is better and
    # the backstop is pure noise - which is how you end up with twenty nervous
    # questions instead of a handful.
    conflicts = [q for q in deterministic if q.kind == "conflict"]
    backstop = [q for q in deterministic if q.kind != "conflict"]
    covered = {
        row_id
        for question in [*model_questions, *conflicts]
        for row_id in question.blocks_rows
    }
    backstop = [
        q for q in backstop
        if not q.blocks_rows or not set(q.blocks_rows).issubset(covered)
    ]

    merged = merge_questions([*model_questions, *conflicts, *backstop])
    return QuestionList(questions=drop_barcode_questions(merged))


# --------------------------------------------------------------------------
# Deterministic detection - things we can prove without asking the model
# --------------------------------------------------------------------------


def detect_mechanically(
    changes: ChangeList,
    inventory: Inventory,
    rows: list[BriefRow],
    task_statement_change_count: int = 3,
) -> list[Question]:
    """Issues found by string comparison, so they can never be missed."""
    found: list[Question] = []
    artwork_text = " ".join(e.current_value for e in inventory.elements)

    # (a) The email quotes a line that is not printed on the pack.
    for change in changes.changes:
        quoted = _quoted_strings(change.source_quote)
        for literal in quoted:
            if len(normalise(literal)) < 8:
                continue
            # A single email sentence often quotes BOTH the old line and the new
            # copy ("remove X ... replacing it with Y"). The new copy is not
            # supposed to be on the current artwork, so its absence is not a
            # conflict - only the old line's absence is.
            if _is_the_new_value(literal, change):
                continue
            if not value_is_grounded(literal, artwork_text):
                found.append(
                    Question(
                        id="",
                        text=(
                            f"The email asks us to change the line “{literal}”, "
                            f"but we cannot find that exact wording on the artwork. "
                            f"Is this the right line, or has it been reworded?"
                        ),
                        why_it_matters=(
                            "If the line is not on the pack as written, the designer "
                            "would be editing the wrong text or nothing at all."
                        ),
                        blocks_rows=[r.id for r in rows if r.change_id == change.id],
                        kind="conflict",
                        evidence=f'Email: "{literal}" | Artwork: no matching text found',
                        suggested_answers=[
                            "That is the right line, change it",
                            "The pack wording differs - I will send the exact text",
                        ],
                    )
                )

    # (b) The same fact printed twice with different values (weights).
    weights: dict[str, list[str]] = {}
    for element in inventory.elements:
        grams = parse_weight_grams_safe(element.current_value, kind=element.kind)
        if grams is not None:
            weights.setdefault(f"{grams:g}", []).append(
                f"{element.id} ({element.location}): {element.current_value}"
            )
    if len(weights) > 1:
        detail = " ; ".join(f"{g} g at {', '.join(v)}" for g, v in sorted(weights.items()))
        found.append(
            Question(
                id="",
                text=(
                    "The pack prints more than one net weight. Which one is the "
                    "authoritative current weight?"
                ),
                why_it_matters=(
                    "Every printed weight has to be updated, and we need to know "
                    "which value was correct before the change."
                ),
                blocks_rows=[r.id for r in rows if "weight" in normalise(r.element)],
                kind="conflict",
                evidence=f"Artwork: {detail}",
                suggested_answers=sorted(f"{g} g is correct" for g in weights),
            )
        )

    # (c) Grouping: the task statement's count vs the atomic changes.
    if changes.changes and len(changes.changes) != task_statement_change_count:
        found.append(
            Question(
                id="",
                text=(
                    f"The brief mentions {task_statement_change_count} "
                    f"{'change' if task_statement_change_count == 1 else 'changes'}, "
                    f"but the email contains {len(changes.changes)} separate "
                    f"{'item' if len(changes.changes) == 1 else 'items'} "
                    f"({', '.join(c.target for c in changes.changes)}). "
                    f"Is that grouping right?"
                ),
                why_it_matters=(
                    "We want to be sure nothing in the email was meant to be out of "
                    "scope, and nothing is missing."
                ),
                blocks_rows=[],
                kind="conflict",
                evidence=(
                    f"Task statement: {task_statement_change_count} changes | "
                    f"Email: {len(changes.changes)} atomic items. "
                    + (changes.grouping_note or "")
                ),
                suggested_answers=[
                    "Yes, that grouping is right",
                    "No - some of those are out of scope",
                ],
            )
        )

    # (d) Rows that still have no usable new value.
    unresolved = [
        r
        for r in rows
        if r.needs_confirmation
        and not r.pending_item
        and (not r.new_value or "supplied" in normalise(r.new_value))
    ]
    for row in unresolved:
        found.append(
            Question(
                id="",
                text=f"What is the new value for “{row.element}”?",
                why_it_matters=(
                    "This row cannot be written without it, and we will not guess a "
                    "number or a claim."
                ),
                blocks_rows=[row.id],
                kind="missing",
                evidence=f"Artwork currently: {row.current_value} | {row.location}",
            )
        )

    return found


def parse_weight_grams_safe(text: str, kind: str = "") -> float | None:
    """A gram weight, but only from text that is really a net-weight statement.

    A nutrition panel is full of gram figures ("Fat 16.2 g", "per 100 g") and
    none of them is the pack weight. Rather than blacklisting nutrient names,
    we only accept an element that the inventory classified as a weight, or
    whose text actually says "net weight" / "net wt" / "e-mark".
    """
    from src.normalise import parse_weight_grams

    n = normalise(text)
    looks_like_net_weight = (
        normalise(kind) == "weight"
        or "net wt" in n
        or "net weight" in n
        or "nett " in n
    )
    if not looks_like_net_weight:
        return None
    # Still reject a per-100 g or per-serving basis printed inside such an element.
    if any(word in n for word in ("per 100", "per serving", "per 50")):
        return None
    return parse_weight_grams(text)


def _is_the_new_value(literal: str, change) -> bool:
    """True when this quoted literal is the change's NEW value, not the old one."""
    if not change.new_value:
        return False
    nl, nv = normalise(literal), normalise(change.new_value)
    return bool(nl) and (nl in nv or nv in nl)


def _quoted_strings(text: str) -> list[str]:
    """Pull out the quoted literals from an email fragment (either quote style)."""
    pattern = r"[“\"]([^“”\"]{4,200})[”\"]"
    return [m.group(1).strip() for m in re.finditer(pattern, text)]


# --------------------------------------------------------------------------
# Cleanup
# --------------------------------------------------------------------------


def merge_questions(questions: list[Question]) -> list[Question]:
    """Drop near-duplicates and renumber Q1..Qn.

    Two questions count as the same when their normalised text shares most of
    its words - enough to catch the model restating a mechanical finding.
    """
    unique: list[Question] = []
    for question in questions:
        if not question.text.strip():
            continue
        tokens = set(normalise(question.text).split())
        duplicate = False
        for kept in unique:
            kept_tokens = set(normalise(kept.text).split())
            if not tokens or not kept_tokens:
                continue
            # Word-for-word the same question: merge it and union the rows, so
            # "what is the new declared ingredient order?" is asked once rather
            # than once per affected ingredient.
            identical = normalise(question.text) == normalise(kept.text)

            # Merely SIMILAR questions about different rows are different
            # questions, however alike they read. The backstop detector emits one
            # templated question per unresolved row ("What is the new value for
            # X?"); merging those on wording alone collapsed unrelated asks into
            # a single question with a misleading title that then claimed to
            # block rows it never mentioned.
            mine, theirs = set(question.blocks_rows), set(kept.blocks_rows)
            if not identical and mine and theirs and not (mine & theirs):
                continue

            overlap = len(tokens & kept_tokens) / max(len(tokens), len(kept_tokens))
            if identical or overlap > 0.6:
                # Keep the richer of the two.
                if len(question.evidence) > len(kept.evidence):
                    kept.evidence = question.evidence
                if question.suggested_answers and not kept.suggested_answers:
                    kept.suggested_answers = question.suggested_answers
                kept.blocks_rows = sorted(set(kept.blocks_rows) | set(question.blocks_rows))
                duplicate = True
                break
        if not duplicate:
            unique.append(question)

    # Conflicts first, then missing values - most blocking at the top.
    unique.sort(key=lambda q: (0 if q.kind == "conflict" else 1, -len(q.blocks_rows)))
    for index, question in enumerate(unique, start=1):
        question.id = f"Q{index}"
    return unique


def validate_blocked_rows(
    questions: list[Question], rows: list[BriefRow]
) -> list[Question]:
    """Drop `blocks_rows` entries that name a row which does not exist.

    A stale row id is worse than none: the UI would unblock the wrong row when
    the question is answered, and the brief would claim a question covers
    something it does not.
    """
    valid = {row.id for row in rows}
    for question in questions:
        question.blocks_rows = sorted(
            (r for r in question.blocks_rows if r in valid),
            key=lambda r: int(r[1:]) if r[1:].isdigit() else 0,
        )
    return questions


_BARCODE_WORDS = ("barcode", "bar code", "gtin", "gs1", "ean")


def drop_barcode_questions(questions: list[Question]) -> list[Question]:
    """Remove questions about the pending barcode value itself.

    A question about *how to handle* the cleared area (e.g. the human-readable
    digits) is legitimate and kept; a question asking for the digits or the
    date is not.
    """
    kept: list[Question] = []
    for question in questions:
        text = normalise(question.text)
        about_barcode = any(word in text for word in _BARCODE_WORDS)
        asks_for_value = any(
            phrase in text
            for phrase in ("what is the new", "what will the", "when will", "which digits",
                           "what are the digits", "what number", "do you have the")
        )
        if about_barcode and asks_for_value:
            continue
        kept.append(question)
    for index, question in enumerate(kept, start=1):
        question.id = f"Q{index}"
    return kept


def format_questions(questions: list[Question]) -> str:
    """Printed list for the P5.1 / P5.2 checks."""
    lines = [f"{len(questions)} blocking question(s)", ""]
    for question in questions:
        lines += [
            f"[{question.id}] ({question.kind}) {question.text}",
            f"      why     : {question.why_it_matters}",
            f"      evidence: {question.evidence or 'MISSING - question has no evidence'}",
            f"      blocks  : {', '.join(question.blocks_rows) or '-'}",
        ]
        if question.suggested_answers:
            lines.append(f"      options : {' | '.join(question.suggested_answers)}")
        lines.append("")
    return "\n".join(lines)
