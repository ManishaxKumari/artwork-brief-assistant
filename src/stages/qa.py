"""Phase 6 - the question and answer loop.

A user answer is not a free pass to overwrite the brief. `apply_answer`:

  * asks the model how the answer changes the affected rows
  * records the answer as the row's source, so the brief can always say where
    a value came from
  * flags an answer that CONTRADICTS the email instead of silently applying it
    (check P6.2 in the guide)

A question can be answered, skipped (the row stays "to be supplied") or
deferred. The loop ends when nothing blocking is left, or when the user chooses
to continue with open items - which are then listed in the brief.
"""

from __future__ import annotations

from src.llm import forced_tool_call
from src.models import AnswerResult, BriefRow, Question
from src.normalise import normalise
from src.state import SessionState

SYSTEM = """\
A brand manager has answered one follow-up question about a packaging revision
brief. Work out exactly how that answer changes the affected rows.

Return `row_updates` with one entry per row that actually changes:

* `new_value` - the exact final text for the designer. Only what the answer
  supports. If the answer gives a number, use that number; do not round it, do
  not convert it, do not add units the answer did not give.
* `reason` - updated one-sentence reason, if the answer changes it.
* `needs_confirmation` - set false once the answer resolves the row; leave true
  if the answer is still partial.
* `drop_row` - true only if the answer says this element should NOT change
  after all.

Set `contradicts_email` to TRUE and explain in `contradiction_note` when the
answer disagrees with an email quote you were shown - for example the email
says 600 g and the answer says 500 g, or the email says to remove a line and
the answer says to keep it. In that case still report the updates you would
make, but the contradiction flag is what matters: the user will be asked to
confirm rather than have the brief silently overwritten.

Add to `new_questions` only if the answer genuinely creates a NEW blocking gap
(for example "yes the vegan logo now applies" might need "has the certification
been issued?"). Do not re-ask what has just been answered. Most answers create
no new questions - returning an empty list is the normal case.

Never invent a value the answer did not give. If the answer is vague, keep
`needs_confirmation=true` and say so in the reason.
"""


def _format_affected(rows: list[BriefRow]) -> str:
    return "\n".join(
        f"- {r.id} | element={r.element} | origin={r.origin}\n"
        f"    current : {r.current_value}\n"
        f"    new     : {r.new_value}\n"
        f"    reason  : {r.reason}\n"
        f"    source  : {r.source}"
        for r in rows
    )


def apply_answer(
    state: SessionState,
    question_id: str,
    answer_text: str,
    *,
    actor: str = "user",
) -> AnswerResult:
    """Apply one answer to the state. Returns what the model decided."""
    question = state.question(question_id)
    if question is None:
        raise KeyError(f"No such question: {question_id}")

    affected = [r for r in state.rows if r.id in question.blocks_rows]

    content = (
        f"<question id=\"{question.id}\" kind=\"{question.kind}\">\n"
        f"{question.text}\n"
        f"why it matters: {question.why_it_matters}\n"
        f"evidence: {question.evidence}\n"
        f"</question>\n\n"
        f"<user_answer>\n{answer_text}\n</user_answer>\n\n"
        f"<affected_rows>\n{_format_affected(affected) or '(none)'}\n</affected_rows>\n\n"
        f"<email_quotes>\n"
        + "\n".join(f'- {c.id}: "{c.source_quote}"' for c in state.changes.changes)
        + "\n</email_quotes>"
    )

    result = forced_tool_call(
        system=SYSTEM,
        content=content,
        schema_model=AnswerResult,
        tool_name="report_answer_effect",
        tool_description="Report how the user's answer changes the brief rows",
        max_tokens=4000,
    )

    question.answer = answer_text
    question.state = "answered"
    state.log(actor, "answer", detail=f"{question.id}: {answer_text}")

    if result.contradicts_email:
        # Do NOT apply silently. Reopen the question as a conflict so the user
        # must confirm, and record why.
        question.state = "open"
        question.kind = "conflict"
        note = result.contradiction_note or "The answer disagrees with the email."
        question.text = (
            f"Your answer disagrees with the email. {note} "
            f"Which should the designer follow?"
        )
        question.suggested_answers = [
            "Follow the email",
            f"Follow my answer: {answer_text}",
        ]
        question.evidence = f"{question.evidence} | User answer: {answer_text}"
        state.log(actor, "contradiction", detail=note)
        return result

    _apply_updates(state, question, result, actor)
    _add_new_questions(state, result.new_questions)
    return result


def _apply_updates(
    state: SessionState, question: Question, result: AnswerResult, actor: str
) -> None:
    """Write the model's row updates into the state, with the answer as source."""
    for update in result.row_updates:
        row = state.row(update.row_id)
        if row is None:
            continue

        if update.drop_row:
            row.status = "rejected"
            row.reason = (update.reason or row.reason) + f" (removed after {question.id})"
            state.log(actor, "drop-row", row.id, f"answer to {question.id}")
            continue

        if update.new_value is not None and update.new_value.strip():
            row.new_value = update.new_value.strip()
        if update.reason:
            row.reason = update.reason
        row.needs_confirmation = (
            update.needs_confirmation
            if update.needs_confirmation is not None
            else False
        )
        # The answer becomes the row's provenance, as the guide requires.
        row.source = f"User answer: {question.id}"
        state.log(actor, "row-updated", row.id, f"from {question.id}")


def _add_new_questions(state: SessionState, new_questions: list[Question]) -> None:
    """Append genuinely new questions, renumbered so ids stay unique."""
    existing = {normalise(q.text) for q in state.questions}
    next_index = len(state.questions) + 1
    for question in new_questions:
        if normalise(question.text) in existing:
            continue
        question.id = f"Q{next_index}"
        question.state = "open"
        state.questions.append(question)
        existing.add(normalise(question.text))
        next_index += 1


# --------------------------------------------------------------------------
# Skip / defer
# --------------------------------------------------------------------------


def skip_question(state: SessionState, question_id: str, *, actor: str = "user") -> None:
    """The user cannot answer: affected rows become 'to be supplied'."""
    question = state.question(question_id)
    if question is None:
        return
    question.state = "skipped"
    for row_id in question.blocks_rows:
        row = state.row(row_id)
        if row is None:
            continue
        if not row.new_value or row.needs_confirmation:
            row.new_value = "to be supplied by product team"
            row.needs_confirmation = True
    state.log(actor, "skip-question", detail=question.id)


def defer_question(state: SessionState, question_id: str, *, actor: str = "user") -> None:
    """'Ask me later' - stays out of the way but is not resolved."""
    question = state.question(question_id)
    if question is None:
        return
    question.state = "later"
    state.log(actor, "defer-question", detail=question.id)


def loop_complete(state: SessionState) -> bool:
    """True when no blocking question remains open."""
    return not state.blocking_questions()
