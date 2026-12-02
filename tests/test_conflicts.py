"""Stage 4 behaviour: what gets asked, what gets merged, what gets dropped."""

from __future__ import annotations

import pytest

from src.models import BriefRow, Change, ChangeList, Inventory, Question
from src.normalise import normalise
from src.stages.conflicts import (
    detect_mechanically,
    drop_barcode_questions,
    find_issues,
    merge_questions,
    validate_blocked_rows,
)


def question(qid: str, text: str, blocks: list[str], kind: str = "missing", **kw) -> Question:
    return Question(
        id=qid, text=text, why_it_matters=kw.pop("why", "it matters"),
        blocks_rows=blocks, kind=kind, **kw
    )


def brief_row(row_id: str) -> BriefRow:
    return BriefRow(
        id=row_id, element="e", current_value="c", new_value="n", location="l",
        reason="r", source="Implied by change C1", origin="implied",
    )


class TestMergeQuestions:
    def test_identical_questions_about_the_same_row_are_merged(self):
        merged = merge_questions([
            question("A", "What are the new nutrition values?", ["R1"]),
            question("B", "What are the new nutrition values?", ["R1"]),
        ])
        assert len(merged) == 1

    def test_similar_questions_about_different_rows_are_kept_apart(self):
        """The bug this guards: templated backstop questions share most of their
        wording, so merging on text alone collapsed unrelated asks into one
        question that then claimed to block rows it never mentioned."""
        merged = merge_questions([
            question("A", 'What is the new value for "Product descriptor"?', ["R1"]),
            question("B", 'What is the new value for "Honey claim"?', ["R2"]),
            question("C", 'What is the new value for "Sugars row"?', ["R3"]),
        ])
        assert len(merged) == 3
        assert [q.blocks_rows for q in merged] == [["R1"], ["R2"], ["R3"]]

    def test_merging_unions_the_blocked_rows(self):
        merged = merge_questions([
            question("A", "What is the new declared ingredient order?", ["R1"]),
            question("B", "What is the new declared ingredient order?", ["R2"]),
        ])
        assert merged[0].blocks_rows == ["R1", "R2"]

    def test_conflicts_are_ordered_before_missing_values(self):
        merged = merge_questions([
            question("A", "What are the new nutrition values?", ["R1"]),
            question("B", "Which weight is authoritative?", ["R2"], kind="conflict"),
        ])
        assert merged[0].kind == "conflict"

    def test_questions_are_renumbered(self):
        merged = merge_questions([
            question("Z9", "First question about sugars?", ["R1"]),
            question("Z3", "Second question about servings?", ["R2"]),
        ])
        assert [q.id for q in merged] == ["Q1", "Q2"]

    def test_empty_questions_are_dropped(self):
        assert merge_questions([question("A", "   ", ["R1"])]) == []


class TestValidateBlockedRows:
    def test_unknown_row_ids_are_removed(self):
        """A stale id would unblock the wrong row when the question is answered."""
        questions = [question("Q1", "t", ["R1", "R99"])]
        out = validate_blocked_rows(questions, [brief_row("R1"), brief_row("R2")])
        assert out[0].blocks_rows == ["R1"]

    def test_blocked_rows_are_sorted_numerically(self):
        questions = [question("Q1", "t", ["R10", "R2"])]
        rows = [brief_row(f"R{i}") for i in range(1, 12)]
        assert validate_blocked_rows(questions, rows)[0].blocks_rows == ["R2", "R10"]


class TestBarcodeQuestions:
    def test_asking_for_the_barcode_value_is_dropped(self):
        """A pending value is not a question - nobody here can answer it."""
        kept = drop_barcode_questions([
            question("Q1", "What is the new barcode number?", []),
            question("Q2", "When will the barcode arrive from GS1?", []),
        ])
        assert kept == []

    def test_asking_how_to_handle_the_cleared_area_is_kept(self):
        kept = drop_barcode_questions([
            question(
                "Q1",
                "Should the human-readable digits under the barcode be removed "
                "entirely or left as a blank space?",
                ["R1"],
            )
        ])
        assert len(kept) == 1


class TestBackstopPruning:
    def _inputs(self):
        changes = ChangeList(
            changes=[
                Change(
                    id="C1", summary="s", target="net weight", action="replace",
                    new_value="600 g", source_quote="from 480 g to 600 g",
                )
            ]
        )
        inventory = Inventory.model_validate(
            {
                "elements": [
                    {
                        "id": "E1", "kind": "weight", "current_value": "NET WT 480 g",
                        "panel": "front", "region": "bottom-left",
                        "location": "Front panel", "page": 1,
                    }
                ]
            }
        )
        rows = [
            BriefRow(
                id="R1", element="Servings per pack", element_id="E1", change_id="C1",
                current_value="NET WT 480 g", new_value="to be supplied by product team",
                location="Front panel", reason="r", source="Implied by change C1",
                origin="implied", needs_confirmation=True,
            )
        ]
        return changes, inventory, rows

    def test_backstop_question_is_dropped_when_the_model_covers_the_row(self, fake_llm):
        changes, inventory, rows = self._inputs()
        fake_llm.set(
            "report_questions",
            {
                "questions": [
                    {
                        "id": "Q1",
                        "text": "How many servings should the 600 g pack declare?",
                        "why_it_matters": "Depends on serving size.",
                        "blocks_rows": ["R1"], "kind": "missing",
                        "evidence": "Artwork: NET WT 480 g",
                        "suggested_answers": ["12 servings"],
                    }
                ]
            },
        )
        issues = find_issues(changes, inventory, rows, task_statement_change_count=1)
        texts = [q.text for q in issues.questions]
        assert len(issues.questions) == 1
        assert "How many servings" in texts[0]

    def test_backstop_question_survives_when_nothing_else_covers_the_row(self, fake_llm):
        """The backstop is what guarantees no unresolved row goes unasked."""
        changes, inventory, rows = self._inputs()
        fake_llm.set("report_questions", {"questions": []})
        issues = find_issues(changes, inventory, rows, task_statement_change_count=1)
        assert issues.questions
        assert any("R1" in q.blocks_rows for q in issues.questions)


class TestGroupingQuestion:
    @pytest.mark.parametrize(
        ("stated", "actual", "expect_question"),
        [(3, 5, True), (5, 5, False), (1, 1, False)],
    )
    def test_grouping_is_queried_only_on_a_mismatch(self, stated, actual, expect_question):
        changes = ChangeList(
            changes=[
                Change(
                    id=f"C{i}", summary="s", target=f"thing {i}", action="replace",
                    new_value="v", source_quote="q",
                )
                for i in range(1, actual + 1)
            ]
        )
        issues = detect_mechanically(
            changes, Inventory(elements=[]), rows=[], task_statement_change_count=stated
        )
        grouping = [q for q in issues if "grouping" in normalise(q.text)]
        assert bool(grouping) is expect_question

    def test_grouping_question_is_grammatical_in_the_singular(self):
        changes = ChangeList(
            changes=[
                Change(
                    id="C1", summary="s", target="net weight", action="replace",
                    new_value="v", source_quote="q",
                )
            ]
        )
        issues = detect_mechanically(
            changes, Inventory(elements=[]), rows=[], task_statement_change_count=3
        )
        text = next(q.text for q in issues if "grouping" in normalise(q.text))
        assert "1 separate item (" in text
        assert "1 separate items" not in text


class TestWeightConflict:
    def test_two_different_printed_weights_are_queried(self):
        inventory = Inventory.model_validate(
            {
                "elements": [
                    {"id": "E1", "kind": "weight", "current_value": "NET WT 480 g",
                     "panel": "front", "region": "bottom-left", "location": "Front", "page": 1},
                    {"id": "E2", "kind": "weight", "current_value": "Net weight 500 g",
                     "panel": "back", "region": "bottom-left", "location": "Back", "page": 1},
                ]
            }
        )
        issues = detect_mechanically(
            ChangeList(changes=[]), inventory, rows=[], task_statement_change_count=0
        )
        assert any("authoritative" in normalise(q.text) for q in issues)

    def test_nutrition_gram_figures_never_trigger_a_weight_conflict(self):
        """A nutrition panel is full of gram values and none is the pack weight."""
        inventory = Inventory.model_validate(
            {
                "elements": [
                    {"id": "E1", "kind": "weight", "current_value": "NET WT 480 g",
                     "panel": "front", "region": "bottom-left", "location": "Front", "page": 1},
                    {"id": "E2", "kind": "nutrition", "current_value": "Fat 16.2 g",
                     "panel": "back", "region": "centre", "location": "Back", "page": 1},
                    {"id": "E3", "kind": "nutrition", "current_value": "per 100 g",
                     "panel": "back", "region": "centre", "location": "Back", "page": 1},
                    {"id": "E4", "kind": "nutrition", "current_value": "of which sugars 19.4 g",
                     "panel": "back", "region": "centre", "location": "Back", "page": 1},
                ]
            }
        )
        issues = detect_mechanically(
            ChangeList(changes=[]), inventory, rows=[], task_statement_change_count=0
        )
        assert not [q for q in issues if "authoritative" in normalise(q.text)]
