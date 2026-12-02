"""Guide E3 - the extra cases that show the assistant is not fitted to one email.

  * a different email (flavour + allergen) finds different dependencies
  * a conflicting email (a line that is not on the pack) asks instead of inventing
  * a vague email ("make the pack bigger") asks for the size
  * a flat JPG still works, but nothing is marked verified
  * a user answer that contradicts the email is flagged (see test_qa.py)
"""

from __future__ import annotations

import pytest

from src.models import ChangeList, ImpactResult, Inventory
from src.normalise import normalise
from src.pipeline import analyse
from src.stages.conflicts import detect_mechanically, find_issues
from src.stages.impact import coverage_report


# --------------------------------------------------------------------------
# A different email: nothing about weight, oil or honey
# --------------------------------------------------------------------------

DIFFERENT_EMAIL = (
    "Hi team, two things on Berry Crunch. We're renaming the flavour from "
    "Berry Crunch to Wild Berry Crunch, and the allergen line needs updating - "
    "we've moved to a facility that also handles sesame."
)


@pytest.fixture
def different_email_changes() -> dict:
    return {
        "grouping_note": "Two changes: flavour name and allergen statement.",
        "changes": [
            {
                "id": "C1", "summary": "Flavour name becomes Wild Berry Crunch",
                "target": "product/flavour name", "action": "replace",
                "new_value": "Wild Berry Crunch",
                "source_quote": "renaming the flavour from Berry Crunch to Wild Berry Crunch",
                "status": "ready",
            },
            {
                "id": "C2", "summary": "Allergen line must mention sesame",
                "target": "allergen statement", "action": "replace",
                "new_value": None,
                "source_quote": "we've moved to a facility that also handles sesame",
                "status": "ready",
            },
        ],
    }


_DIFFERENT_EMAIL_IMPACT = {
        "candidate_questions": ["What is the exact new allergen wording?"],
        "rows": [
            {
                "element": "Product name", "element_id": "E2", "change_id": "C1",
                "current_value": "BERRY CRUNCH", "new_value": "WILD BERRY CRUNCH",
                "location": "Front panel, upper third",
                "reason": "Flavour is being renamed.",
                "source": 'Email: "renaming the flavour from Berry Crunch to '
                          'Wild Berry Crunch"',
                "origin": "email", "needs_confirmation": False,
            },
            {
                "element": "Allergen statement", "element_id": "E14",
                "change_id": "C2",
                "current_value": "ALLERGENS: Contains ALMONDS. May contain "
                                 "traces of other NUTS.",
                "new_value": "to be supplied by product team",
                "location": "Back panel, under the ingredients",
                "reason": "The new facility also handles sesame.",
                "source": 'Email: "we\'ve moved to a facility that also handles '
                          'sesame"',
                "origin": "email", "needs_confirmation": True,
            },
        ],
        "unchanged": [],
    }


class TestDifferentEmail:
    @staticmethod
    def _wire(fake_llm, different_email_changes, pass1, pass2) -> None:
        """Register a response set for the flavour/allergen email."""
        fake_llm.set("report_changes", different_email_changes)
        fake_llm.set("report_inventory", [pass1])
        fake_llm.set("report_missed_elements", [pass2])
        fake_llm.set("report_questions", {"questions": []})
        fake_llm.set("report_impact", _DIFFERENT_EMAIL_IMPACT)

    def test_dependencies_are_not_reused_from_berry_crunch(
        self, fake_llm, artwork, different_email_changes, berry_inventory_pass1,
        berry_inventory_pass2,
    ):
        """A flavour rename must not drag in honey or weight rows."""
        fake_llm.set("report_changes", different_email_changes)
        fake_llm.set("report_inventory", [berry_inventory_pass1])
        fake_llm.set("report_missed_elements", [berry_inventory_pass2])
        fake_llm.set("report_impact", _DIFFERENT_EMAIL_IMPACT)
        fake_llm.set("report_questions", {"questions": []})

        state = analyse(artwork.path, DIFFERENT_EMAIL, artwork=artwork)

        elements = normalise(" ".join(r.element for r in state.rows))
        assert "honey" not in elements
        assert "weight" not in elements
        assert "allergen" in elements

    def test_the_allergen_value_is_not_invented(
        self, fake_llm, artwork, different_email_changes, berry_inventory_pass1,
        berry_inventory_pass2,
    ):
        """The email names sesame but gives no wording, so nothing is written."""
        self._wire(
            fake_llm, different_email_changes, berry_inventory_pass1, berry_inventory_pass2
        )
        state = analyse(artwork.path, DIFFERENT_EMAIL, artwork=artwork)
        allergen = next(r for r in state.rows if "allergen" in normalise(r.element))
        assert "supplied" in normalise(allergen.new_value)
        assert "sesame" not in normalise(allergen.new_value)
        assert allergen.needs_confirmation


# --------------------------------------------------------------------------
# A conflicting email: the quoted line is not on the pack
# --------------------------------------------------------------------------


class TestConflictingEmail:
    def test_a_quoted_line_that_is_not_printed_raises_a_conflict(self):
        changes = ChangeList.model_validate(
            {
                "changes": [
                    {
                        "id": "C1", "summary": "Replace the strapline",
                        "target": "front-of-pack marketing line", "action": "replace",
                        "new_value": "Something new entirely",
                        "source_quote": 'please remove the line "Taste the ocean every '
                                        'morning" from the front',
                        "status": "ready",
                    }
                ]
            }
        )
        inventory = Inventory.model_validate(
            {
                "elements": [
                    {
                        "id": "E1", "kind": "marketing",
                        "current_value": "Start tapping, swishing & shaking your tail fins!",
                        "panel": "front", "region": "centre",
                        "location": "Front panel", "page": 1,
                    }
                ]
            }
        )

        issues = detect_mechanically(changes, inventory, rows=[])
        conflicts = [q for q in issues if q.kind == "conflict"]
        assert conflicts, "a line that is not on the pack must be queried"
        assert any("taste the ocean" in normalise(q.evidence) for q in conflicts)

    def test_the_new_copy_is_never_expected_on_the_old_artwork(self):
        """One sentence quotes both the old line and the new copy.

        Only the old line's absence is a conflict - flagging the new copy would
        be a guaranteed false positive on every copy change.
        """
        changes = ChangeList.model_validate(
            {
                "changes": [
                    {
                        "id": "C1", "summary": "Replace the line",
                        "target": "marketing line", "action": "replace",
                        "new_value": "Berry good mornings start with a splash of crunch",
                        "source_quote": 'remove the line "Start tapping, swishing & '
                                        'shaking your tail fins!" and replace it with '
                                        '"Berry good mornings start with a splash of '
                                        'crunch"',
                        "status": "ready",
                    }
                ]
            }
        )
        inventory = Inventory.model_validate(
            {
                "elements": [
                    {
                        "id": "E1", "kind": "marketing",
                        "current_value": "Start tapping, swishing & shaking your tail fins!",
                        "panel": "front", "region": "centre",
                        "location": "Front panel", "page": 1,
                    }
                ]
            }
        )
        issues = detect_mechanically(changes, inventory, rows=[], task_statement_change_count=1)
        not_on_artwork = [
            q for q in issues if "no matching text found" in normalise(q.evidence)
        ]
        assert not not_on_artwork, (
            "the new copy is not supposed to be on the current artwork, so its "
            "absence must not be reported as a conflict"
        )


# --------------------------------------------------------------------------
# A vague email
# --------------------------------------------------------------------------


class TestVagueEmail:
    def test_no_new_value_means_a_question_not_a_guess(self, fake_llm):
        """'Make the pack bigger' must produce a question, never a size."""
        changes = ChangeList.model_validate(
            {
                "changes": [
                    {
                        "id": "C1", "summary": "Pack should be bigger",
                        "target": "net weight", "action": "replace", "new_value": None,
                        "source_quote": "can you make the pack bigger", "status": "ready",
                    }
                ]
            }
        )
        inventory = Inventory.model_validate(
            {
                "elements": [
                    {
                        "id": "E1", "kind": "weight", "current_value": "NET WT 480 g",
                        "panel": "front", "region": "bottom-left",
                        "location": "Front panel, bottom-left", "page": 1,
                    }
                ]
            }
        )
        rows = [
            {
                "id": "R1", "element": "Net weight", "element_id": "E1",
                "change_id": "C1", "current_value": "NET WT 480 g",
                "new_value": "to be supplied by product team",
                "location": "Front panel, bottom-left",
                "reason": "The email asks for a bigger pack but gives no size.",
                "source": 'Email: "can you make the pack bigger"', "origin": "email",
                "needs_confirmation": True,
            }
        ]
        from src.models import BriefRow

        brief_rows = [BriefRow.model_validate(r) for r in rows]

        fake_llm.set("report_questions", {"questions": []})
        issues = find_issues(changes, inventory, brief_rows)

        assert issues.questions, "a vague instruction must be queried"
        texts = normalise(" ".join(q.text for q in issues.questions))
        assert "new value" in texts or "net weight" in texts

    def test_no_weight_is_invented_anywhere(self, fake_llm):
        changes = ChangeList.model_validate(
            {
                "changes": [
                    {
                        "id": "C1", "summary": "bigger", "target": "net weight",
                        "action": "replace", "new_value": None,
                        "source_quote": "make the pack bigger", "status": "ready",
                    }
                ]
            }
        )
        from src.stages.impact import derive_unit_equivalents

        inventory = Inventory.model_validate(
            {
                "elements": [
                    {
                        "id": "E1", "kind": "weight", "current_value": "(16.9 oz)",
                        "panel": "front", "region": "bottom-left",
                        "location": "Front panel", "page": 1,
                    }
                ]
            }
        )
        result = ImpactResult.model_validate(
            {
                "rows": [
                    {
                        "element": "oz", "element_id": "E1", "current_value": "(16.9 oz)",
                        "new_value": "to be supplied by product team",
                        "location": "Front panel", "reason": "r",
                        "source": "Implied by change C1", "origin": "implied",
                        "needs_confirmation": True,
                    }
                ],
                "unchanged": [],
            }
        )
        # With no new gram weight in the email, the conversion must not fire.
        out = derive_unit_equivalents(result, changes, inventory)
        assert "supplied" in normalise(out.rows[0].new_value)


# --------------------------------------------------------------------------
# A flat JPG
# --------------------------------------------------------------------------


class TestFlatImage:
    def test_pipeline_runs_but_nothing_is_marked_verified(
        self, fake_llm, flat_jpg, email_text, wire_berry,
    ):
        """Guide E3: 'it still works, but rows are marked verified only by the
        model's reading'."""
        wire_berry()
        state = analyse(str(flat_jpg), email_text)

        assert state.artwork is not None
        assert not state.artwork.has_live_text
        assert state.rows, "the pipeline must still produce a brief"
        assert all(not e.grounded for e in state.inventory.elements)
        assert all(not r.verified_on_artwork for r in state.rows)

    def test_coverage_still_holds_on_a_flat_image(
        self, fake_llm, flat_jpg, email_text, wire_berry,
    ):
        wire_berry()
        state = analyse(str(flat_jpg), email_text)
        report = coverage_report(
            ImpactResult(rows=state.rows, unchanged=state.unchanged), state.inventory
        )
        assert report["uncovered"] == []


# --------------------------------------------------------------------------
# The quote check actually catches a paraphrasing model
# --------------------------------------------------------------------------


class TestQuoteCheck:
    def test_a_paraphrased_quote_is_flagged_not_trusted(
        self, fake_llm, artwork, email_text, berry_inventory_pass1,
        berry_inventory_pass2, berry_impact, berry_questions,
    ):
        fake_llm.set(
            "report_changes",
            {
                "grouping_note": "one change",
                "changes": [
                    {
                        "id": "C1", "summary": "Net weight 480 g -> 600 g",
                        "target": "net weight", "action": "replace", "new_value": "600 g",
                        # A paraphrase, not a quote from the email.
                        "source_quote": "the product team wants a bigger pack size",
                        "status": "ready",
                    }
                ],
            },
        )
        fake_llm.set("report_inventory", [berry_inventory_pass1])
        fake_llm.set("report_missed_elements", [berry_inventory_pass2])
        fake_llm.set("report_impact", berry_impact)
        fake_llm.set("report_questions", berry_questions)

        state = analyse(artwork.path, email_text, artwork=artwork)

        assert not state.changes.changes[0].quote_verified
        assert any(e.action == "quote-check-failed" for e in state.audit)
