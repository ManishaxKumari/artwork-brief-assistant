"""The golden test: the Berry Crunch email against the Berry Crunch artwork.

This runs the real pipeline - every enforcement pass, the grounding check, the
sorting, the wording rules - with the model's replies supplied by `fake_llm`.
So it tests OUR logic, not the model's, and it runs with no API key.

The assertions are the guide's E1 expectation table and E2 metrics.
"""

from __future__ import annotations

import pytest

from src.brief import COLUMNS, build_brief, rows_to_records
from src.models import ImpactResult
from src.normalise import normalise, quote_is_verbatim
from src.pipeline import analyse
from src.stages.impact import coverage_report


@pytest.fixture
def state(wire_berry, artwork, email_text):
    """A fully analysed Berry Crunch session."""
    wire_berry()
    return analyse(artwork.path, email_text, artwork=artwork)


def _row_by_value(state, printed_value: str):
    """Find a row by what the artwork actually prints, not by a fixture id.

    Inventory ids are reassigned when the two reading passes are merged, so a
    test that hard-codes an id is testing bookkeeping. The printed value is the
    thing the designer cares about, so that is what we look up.
    """
    return next(
        (r for r in state.rows if normalise(r.current_value) == normalise(printed_value)),
        None,
    )


def _element_id_for(state, printed_value: str) -> str:
    element = next(
        e for e in state.inventory.elements
        if normalise(e.current_value) == normalise(printed_value)
    )
    return element.id


# --------------------------------------------------------------------------
# Capability 1 - every requested change is extracted
# --------------------------------------------------------------------------


class TestEmailChanges:
    def test_all_five_atomic_changes_are_found(self, state):
        """Guide A2: weight, oil, sweetener, marketing copy, barcode."""
        targets = normalise(" ".join(c.target for c in state.changes.changes))
        for concept in ("weight", "oil", "sweetener", "marketing", "barcode"):
            assert concept in targets, f"no change extracted for: {concept}"

    def test_recall_is_one_hundred_percent(self, state):
        """Metric E2: recall of email changes."""
        assert len(state.changes.changes) == 5

    def test_every_quote_is_verbatim(self, state, email_text):
        """Metric E2: quote accuracy, checked against the email itself."""
        for change in state.changes.changes:
            assert change.quote_verified, f"{change.id} quote not verbatim"
            assert quote_is_verbatim(change.source_quote, email_text)

    def test_barcode_is_pending_not_a_guessed_value(self, state):
        barcode = next(c for c in state.changes.changes if "barcode" in c.target)
        assert barcode.status == "pending"
        assert barcode.action == "leave_empty"
        assert barcode.new_value is None

    def test_grouping_is_stated_not_silently_chosen(self, state):
        """Guide A2 'spot the trap': the assistant must say how it grouped."""
        note = state.changes.grouping_note
        assert note
        assert "three" in normalise(note) or "3" in note


# --------------------------------------------------------------------------
# Capability 2 - each affected element is located on the artwork
# --------------------------------------------------------------------------


class TestInventory:
    def test_both_passes_ran(self, fake_llm, state):
        assert len(fake_llm.calls_for("report_inventory")) == 1
        assert len(fake_llm.calls_for("report_missed_elements")) == 1

    def test_second_pass_elements_are_merged_in(self, state):
        values = [normalise(e.current_value) for e in state.inventory.elements]
        assert normalise("Honey (9%)") in values
        assert normalise("Coconut oil (6%)") in values

    def test_ids_are_renumbered_contiguously(self, state):
        ids = [e.id for e in state.inventory.elements]
        assert ids == [f"E{i}" for i in range(1, len(ids) + 1)]

    def test_printed_values_are_grounded_in_the_text_layer(self, state):
        """Metric E2: grounded current values."""
        for value in ("NET WT 480 g", "Honey (9%)", "About 10 servings per pack"):
            element = next(
                e for e in state.inventory.elements
                if normalise(e.current_value) == normalise(value)
            )
            assert element.grounded, f"{value} should have matched the PDF text"

    def test_illustrations_are_not_claimed_as_grounded(self, state):
        """An illustration has no text, so it cannot be proved from the text layer."""
        drop = next(
            e for e in state.inventory.elements if "honey drop" in normalise(e.current_value)
        )
        assert not drop.grounded

    def test_bounding_boxes_are_attached_for_text_elements(self, state):
        weight = next(
            e for e in state.inventory.elements
            if normalise(e.current_value) == normalise("NET WT 480 g")
        )
        assert weight.bbox is not None and len(weight.bbox) == 4


# --------------------------------------------------------------------------
# Capabilities 3 and 6 - implied changes, and the brief table
# --------------------------------------------------------------------------


class TestRows:
    def test_direct_weight_change(self, state):
        row = _row_by_value(state, "NET WT 480 g")
        assert row is not None
        assert row.current_value == "NET WT 480 g"
        assert row.new_value == "600 g"
        assert row.origin == "email"
        assert "480 g to 600 g" in row.source

    def test_marketing_line_uses_the_exact_new_copy(self, state):
        row = next(r for r in state.rows if "marketing" in normalise(r.element))
        assert row.new_value == "Berry good mornings start with a splash of crunch"
        assert row.current_value == "Start tapping, swishing & shaking your tail fins!"

    def test_implied_rows_exist_for_things_the_email_never_mentioned(self, state):
        """Capability 3 - the heart of the problem."""
        implied = {
            normalise(r.current_value) for r in state.rows if r.origin == "implied"
        }
        # None of these is mentioned anywhere in the email.
        for printed in (
            "MADE WITH REAL HONEY",
            "Honey drop illustration",
            "V  SUITABLE FOR VEGETARIANS",
            "per pack (480 g)",
            "of which sugars 19.4 g 9.7 g 93.1 g",
            "About 10 servings per pack",
        ):
            assert normalise(printed) in implied, f"no implied row for: {printed}"

    def test_ounce_equivalent_is_derived_by_arithmetic(self, state):
        """The one derivation allowed without asking (guide A3: 600 g ~ 21.2 oz)."""
        row = _row_by_value(state, "(16.9 oz)")
        assert row is not None
        assert row.new_value == "21.2 oz"
        assert row.needs_confirmation is False

    def test_servings_per_pack_is_never_a_guessed_number(self, state):
        """Guide E1: 'Question, never a guessed number'."""
        row = _row_by_value(state, "About 10 servings per pack")
        assert row is not None
        assert "supplied" in normalise(row.new_value)
        assert row.needs_confirmation

    def test_nutrition_values_are_never_invented(self, state):
        row = _row_by_value(state, "of which sugars 19.4 g 9.7 g 93.1 g")
        assert row is not None
        assert "supplied" in normalise(row.new_value)

    def test_dietary_logo_is_asked_about_not_assumed(self, state):
        """Removing honey does NOT make the assistant declare the pack vegan."""
        row = _row_by_value(state, "V  SUITABLE FOR VEGETARIANS")
        assert row is not None
        assert "vegan" not in normalise(row.new_value)
        assert row.needs_confirmation

    def test_barcode_row_is_pending_with_explicit_wording(self, state):
        row = _row_by_value(state, "5 012345 678900")
        assert row is not None
        assert row.pending_item
        assert not row.needs_confirmation  # pending is not a question

    def test_every_row_has_a_source(self, state):
        """CLAUDE.md: no source, no row. Metric E2."""
        for row in state.rows:
            assert row.source.strip(), f"{row.id} has no source"
            assert (
                row.source.startswith("Email:")
                or row.source.startswith("Implied by")
                or row.source.startswith("User answer:")
            ), f"{row.id} has an unrecognised source: {row.source}"

    def test_no_row_points_at_a_non_existent_element(self, state):
        """Metric E2: hallucinated rows = 0."""
        valid = {e.id for e in state.inventory.elements}
        for row in state.rows:
            assert row.element_id in valid, f"{row.id} points at unknown {row.element_id}"

    def test_current_values_come_from_the_inventory_not_the_model(self, state):
        by_id = {e.id: e for e in state.inventory.elements}
        for row in state.rows:
            assert row.current_value == by_id[row.element_id].current_value

    def test_rows_are_numbered_and_sorted_front_panel_first(self, state):
        assert [r.id for r in state.rows] == [f"R{i}" for i in range(1, len(state.rows) + 1)]
        panels = [r.panel for r in state.rows]
        assert panels.index("front") < panels.index("back")


# --------------------------------------------------------------------------
# Capability 7 - the do-not-change list
# --------------------------------------------------------------------------


class TestProtectList:
    def test_brand_assets_are_protected(self, state):
        protected = normalise(" ".join(p.current_value for p in state.unchanged))
        for asset in ("dancing fish granola co.", "berry crunch", "mascot"):
            assert asset in protected, f"not protected: {asset}"

    def test_unaffected_claims_are_protected_with_a_reason(self, state):
        palm = next(p for p in state.unchanged if "palm" in normalise(p.current_value))
        assert palm.reason.strip()

    def test_every_element_is_either_changed_protected_or_questioned(self, state):
        """Guide P4.2 - nothing falls through the cracks."""
        report = coverage_report(
            ImpactResult(rows=state.rows, unchanged=state.unchanged), state.inventory
        )
        assert report["uncovered"] == []

    def test_no_element_is_both_changed_and_protected(self, state):
        report = coverage_report(
            ImpactResult(rows=state.rows, unchanged=state.unchanged), state.inventory
        )
        assert report["in_both"] == []


# --------------------------------------------------------------------------
# Capability 5 - the questions
# --------------------------------------------------------------------------


class TestQuestions:
    def test_question_count_is_high_signal_and_low_volume(self, state):
        """Guide P5.1: a handful, not twenty nervous questions."""
        assert 1 <= len(state.questions) <= 8

    def test_every_question_carries_evidence(self, state):
        """Guide P5.2."""
        for question in state.questions:
            assert question.evidence.strip(), f"{question.id} has no evidence"

    def test_the_grouping_trap_is_raised(self, state):
        """3 changes in the task text vs 5 items in the email."""
        texts = normalise(" ".join(q.text for q in state.questions))
        assert "grouping" in texts or "3 changes" in texts or "three changes" in texts

    def test_no_question_asks_for_the_barcode_value(self, state):
        """A pending value is not a question - nobody here can answer it."""
        for question in state.questions:
            text = normalise(question.text)
            if "barcode" in text:
                assert "what is the new" not in text
                assert "when will" not in text

    def test_ingredient_order_is_asked_about(self, state):
        texts = normalise(" ".join(q.text for q in state.questions))
        assert "order" in texts

    def test_questions_are_numbered_contiguously(self, state):
        ids = [q.id for q in state.questions]
        assert ids == [f"Q{i}" for i in range(1, len(ids) + 1)]


# --------------------------------------------------------------------------
# Capability 6 - the exported brief
# --------------------------------------------------------------------------


class TestBrief:
    def test_columns_match_the_problem_statement_exactly(self, state):
        """Guide P7.2 - six columns, this order, these names."""
        assert COLUMNS == [
            "Element",
            "Current value on artwork",
            "New value",
            "Location on artwork",
            "Reason for change",
            "Source (email line or user answer)",
        ]
        brief = build_brief(state, include_unreviewed=True)
        assert list(rows_to_records(brief)[0].keys()) == COLUMNS

    def test_barcode_wording_is_unambiguous(self, state):
        brief = build_brief(state, include_unreviewed=True)
        barcode = next(r for r in brief.rows if "barcode" in normalise(r.element))
        assert barcode.new_value == (
            "Leave barcode area empty (clear box, do not place any code); "
            "new code to follow from GS1 team"
        )

    def test_removal_wording_defaults_to_plain_remove(self, state):
        brief = build_brief(state, include_unreviewed=True)
        removals = [r for r in brief.rows if normalise(r.new_value).startswith("remove")]
        assert removals
        for row in removals:
            assert row.new_value == "Remove"

    def test_removal_wording_becomes_reflow_only_when_approved(self, state):
        brief = build_brief(state, include_unreviewed=True, approved_reflow=True)
        removals = [r for r in brief.rows if "remove" in normalise(r.new_value)]
        assert all(
            r.new_value == "Remove (leave no gap; re-flow layout as needed)"
            for r in removals
        )

    def test_open_items_list_the_pending_barcode(self, state):
        brief = build_brief(state, include_unreviewed=True)
        items = normalise(" ".join(i.item + " " + i.detail for i in brief.open_items))
        assert "barcode" in items
        owners = [i.owner for i in brief.open_items]
        assert any("GS1" in owner for owner in owners)

    def test_do_not_change_list_is_separate_from_the_table(self, state):
        brief = build_brief(state, include_unreviewed=True)
        assert brief.do_not_change
        row_elements = {normalise(r.element) for r in brief.rows}
        for item in brief.do_not_change:
            assert normalise(item.element) not in row_elements

    def test_header_carries_product_pack_size_and_date(self, state):
        brief = build_brief(state, include_unreviewed=True)
        assert "Berry Crunch" in brief.product
        assert brief.pack_size == "600 g"
        assert brief.date


# --------------------------------------------------------------------------
# Metric E2 - stability
# --------------------------------------------------------------------------


class TestStability:
    def test_three_runs_produce_the_same_table(
        self, wire_berry, artwork, email_text, fake_llm,
        berry_changes, berry_inventory_pass1, berry_inventory_pass2,
        berry_impact, berry_questions,
    ):
        """Metric E2: run 3 times, compare tables - same rows, same wording."""
        tables = []
        for _ in range(3):
            fake_llm.set("report_changes", berry_changes)
            fake_llm.set("report_inventory", [dict(berry_inventory_pass1)])
            fake_llm.set("report_missed_elements", [dict(berry_inventory_pass2)])
            fake_llm.set("report_impact", berry_impact)
            fake_llm.set("report_questions", berry_questions)
            result = analyse(artwork.path, email_text, artwork=artwork)
            tables.append(rows_to_records(build_brief(result, include_unreviewed=True)))
        assert tables[0] == tables[1] == tables[2]
