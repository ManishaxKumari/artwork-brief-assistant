"""Phase 6 tests: answers update rows, and a contradicting answer is flagged."""

from __future__ import annotations

import pytest

from src.models import BriefRow, Change, ChangeList, Question
from src.normalise import normalise
from src.stages.qa import apply_answer, defer_question, loop_complete, skip_question
from src.state import SessionState


@pytest.fixture
def state() -> SessionState:
    state = SessionState(email_text="we're moving Berry Crunch from 480 g to 600 g")
    state.changes = ChangeList(
        changes=[
            Change(
                id="C1", summary="Net weight 480 g -> 600 g", target="net weight",
                action="replace", new_value="600 g",
                source_quote="moving Berry Crunch from 480 g to 600 g",
            )
        ]
    )
    state.rows = [
        BriefRow(
            id="R1", element="Servings per pack", element_id="E1", change_id="C1",
            current_value="About 10 servings per pack",
            new_value="to be supplied by product team",
            location="Back panel", reason="Derived from pack weight.",
            source="Implied by change C1", origin="implied", needs_confirmation=True,
        )
    ]
    state.questions = [
        Question(
            id="Q1", text="How many servings should the 600 g pack declare?",
            why_it_matters="Depends on serving size.", blocks_rows=["R1"],
            kind="missing", evidence="Artwork: About 10 servings per pack",
        )
    ]
    return state


class TestApplyAnswer:
    def test_answer_fills_the_row_and_changes_its_source(self, state, fake_llm):
        """Guide P6.1."""
        fake_llm.set(
            "report_answer_effect",
            {
                "row_updates": [
                    {
                        "row_id": "R1",
                        "new_value": "About 12 servings per pack",
                        "reason": "600 g at a 50 g serving gives 12 servings.",
                        "needs_confirmation": False,
                    }
                ],
                "new_questions": [],
                "contradicts_email": False,
            },
        )
        apply_answer(state, "Q1", "12 servings of 50 g")

        row = state.row("R1")
        assert row.new_value == "About 12 servings per pack"
        assert row.source == "User answer: Q1"
        assert not row.needs_confirmation
        assert state.question("Q1").state == "answered"
        assert state.question("Q1").answer == "12 servings of 50 g"

    def test_answer_is_recorded_in_the_audit_log(self, state, fake_llm):
        fake_llm.set(
            "report_answer_effect",
            {"row_updates": [], "new_questions": [], "contradicts_email": False},
        )
        apply_answer(state, "Q1", "12 servings")
        actions = [entry.action for entry in state.audit]
        assert "answer" in actions

    def test_an_answer_can_remove_a_row(self, state, fake_llm):
        fake_llm.set(
            "report_answer_effect",
            {
                "row_updates": [{"row_id": "R1", "drop_row": True, "reason": "Not printed."}],
                "new_questions": [],
                "contradicts_email": False,
            },
        )
        apply_answer(state, "Q1", "We don't declare servings any more")
        assert state.row("R1").status == "rejected"

    def test_a_new_question_created_by_an_answer_is_appended(self, state, fake_llm):
        fake_llm.set(
            "report_answer_effect",
            {
                "row_updates": [],
                "new_questions": [
                    {
                        "id": "X", "text": "Has the new certification been issued?",
                        "why_it_matters": "Needed before the logo changes.",
                        "blocks_rows": [], "kind": "missing",
                    }
                ],
                "contradicts_email": False,
            },
        )
        apply_answer(state, "Q1", "It is now vegan")
        assert len(state.questions) == 2
        assert state.questions[1].id == "Q2"

    def test_unknown_question_id_raises(self, state, fake_llm):
        fake_llm.set("report_answer_effect", {})
        with pytest.raises(KeyError):
            apply_answer(state, "Q99", "anything")


class TestContradiction:
    def test_an_answer_that_contradicts_the_email_is_not_applied(self, state, fake_llm):
        """Guide P6.2: flag it instead of silently overwriting."""
        fake_llm.set(
            "report_answer_effect",
            {
                "row_updates": [{"row_id": "R1", "new_value": "About 8 servings per pack"}],
                "new_questions": [],
                "contradicts_email": True,
                "contradiction_note": "The email says 600 g but this answer implies 400 g.",
            },
        )
        result = apply_answer(state, "Q1", "8 servings, the pack is 400 g")

        assert result.contradicts_email
        # The row is untouched.
        assert state.row("R1").new_value == "to be supplied by product team"
        assert state.row("R1").source == "Implied by change C1"

    def test_the_contradiction_reopens_the_question_as_a_conflict(self, state, fake_llm):
        fake_llm.set(
            "report_answer_effect",
            {
                "row_updates": [],
                "new_questions": [],
                "contradicts_email": True,
                "contradiction_note": "The email says 600 g.",
            },
        )
        apply_answer(state, "Q1", "the pack is 400 g")

        question = state.question("Q1")
        assert question.state == "open"
        assert question.kind == "conflict"
        assert "disagrees with the email" in normalise(question.text)
        assert any("Follow the email" in option for option in question.suggested_answers)

    def test_the_contradiction_is_logged(self, state, fake_llm):
        fake_llm.set(
            "report_answer_effect",
            {
                "row_updates": [], "new_questions": [], "contradicts_email": True,
                "contradiction_note": "mismatch",
            },
        )
        apply_answer(state, "Q1", "400 g")
        assert "contradiction" in [entry.action for entry in state.audit]


class TestSkipAndDefer:
    def test_skipping_leaves_the_row_to_be_supplied(self, state):
        skip_question(state, "Q1")
        assert state.question("Q1").state == "skipped"
        assert state.row("R1").new_value == "to be supplied by product team"
        assert state.row("R1").needs_confirmation

    def test_skipping_clears_the_blocking_state(self, state):
        assert not loop_complete(state)
        skip_question(state, "Q1")
        assert loop_complete(state)

    def test_deferring_keeps_the_question_unresolved(self, state):
        defer_question(state, "Q1")
        assert state.question("Q1").state == "later"
        assert loop_complete(state)  # no longer blocking the loop


class TestReviewActions:
    def test_accept_edit_reject_are_recorded(self, state):
        state.accept_row("R1")
        assert state.row("R1").status == "accepted"

        state.edit_row("R1", "new_value", "About 12 servings per pack")
        assert state.row("R1").status == "edited"
        assert state.row("R1").new_value == "About 12 servings per pack"

        state.reject_row("R1", reason="not needed")
        assert state.row("R1").status == "rejected"

        actions = [entry.action for entry in state.audit]
        assert actions == ["accept", "edit", "reject"]

    def test_an_edit_that_changes_nothing_is_not_logged(self, state):
        state.edit_row("R1", "new_value", state.row("R1").new_value)
        assert state.audit == []

    def test_finalise_is_blocked_until_every_row_is_reviewed(self, state):
        assert not state.ready_to_finalise()
        state.accept_row("R1")
        assert state.ready_to_finalise()

    def test_rejected_rows_are_excluded_but_kept_for_audit(self, state):
        state.reject_row("R1")
        assert state.accepted_rows() == []
        assert len(state.rejected_rows()) == 1
        assert state.ready_to_finalise()
