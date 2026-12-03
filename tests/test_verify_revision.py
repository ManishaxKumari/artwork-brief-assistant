"""Stage 8 - checking the agency's revised artwork against the brief.

No model call anywhere in this stage, so these tests need no fake_llm: they
build small artworks by hand (one TextSpan per printed line) and check each
rule of the verdict table, then run the whole check on the Berry Crunch sample.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.brief import load_json
from src.models import Artwork, Brief, BriefRow, Page, ProtectedElement, TextSpan
from src.stages.verify_revision import (
    check_protected,
    check_revision,
    check_row,
    find_text,
)
from tools.make_example_artwork import GOOD_REVISION

SAMPLE_BRIEF = Path(__file__).resolve().parent.parent / "samples" / "sample_output" / "revision_brief.json"


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------


def make_artwork(*lines: str, path: str = "test.pdf") -> Artwork:
    """One page, one span per line, stacked 20 pt apart so every bbox differs."""
    spans = [
        TextSpan(text=line, bbox=[10.0, 20.0 * i, 200.0, 20.0 * i + 12], page=1)
        for i, line in enumerate(lines)
    ]
    page = Page(number=1, png_base64="", width_px=0, height_px=0, spans=spans)
    return Artwork(path=path, file_kind="pdf", pages=[page])


def flat_image() -> Artwork:
    """A JPG-like artwork: a page with no live text at all."""
    page = Page(number=1, png_base64="", width_px=0, height_px=0, spans=[])
    return Artwork(path="flat.jpg", file_kind="image", pages=[page])


def make_row(current: str, new: str, **extra) -> BriefRow:
    return BriefRow(
        id=extra.pop("id", "R1"),
        element=extra.pop("element", "Test element"),
        current_value=current,
        new_value=new,
        location="Front panel",
        reason="Test",
        source='Email: "test"',
        origin="email",
        **extra,
    )


def protect(value: str) -> ProtectedElement:
    return ProtectedElement(element="Brand", current_value=value, location="Front", reason="Brand asset")


# --------------------------------------------------------------------------
# find_text
# --------------------------------------------------------------------------


class TestFindText:
    def test_finds_a_value_inside_a_line(self):
        hits = find_text("480 g", make_artwork("NET WT 480 g"))
        assert len(hits) == 1
        assert hits[0].page == 1

    def test_a_value_broken_across_two_lines_still_matches_with_one_box(self):
        art = make_artwork("Start tapping, swishing &", "shaking your tail fins!")
        hits = find_text("Start tapping, swishing & shaking your tail fins!", art)
        assert len(hits) == 1
        # The box covers both lines: top of line 1 to bottom of line 2.
        assert hits[0].bbox == [10.0, 0.0, 200.0, 32.0]

    def test_typography_is_ignored(self):
        art = make_artwork("Berries ‘n’ honey")
        assert find_text("berries 'n' honey", art)
        assert find_text("Berries & oats", make_artwork("BERRIES AND OATS"))

    def test_does_not_match_inside_a_longer_number(self):
        assert find_text("480 g", make_artwork("NET WT 1480 g")) == []

    def test_counts_every_occurrence(self):
        art = make_artwork("NET WT 480 g", "per pack (480 g)")
        assert len(find_text("480 g", art)) == 2

    def test_a_flat_image_has_no_hits(self):
        assert find_text("480 g", flat_image()) == []


# --------------------------------------------------------------------------
# check_row - replacements
# --------------------------------------------------------------------------


class TestReplacement:
    original = make_artwork("NET WT 480 g", "HIGH IN FIBRE")

    def test_new_printed_and_old_gone_is_done(self):
        revised = make_artwork("NET WT 600 g", "HIGH IN FIBRE")
        check = check_row(make_row("NET WT 480 g", "NET WT 600 g"), self.original, revised)
        assert check.verdict == "done"
        assert check.new_value_hits and not check.old_value_hits

    def test_nothing_changed_is_missed(self):
        check = check_row(make_row("NET WT 480 g", "NET WT 600 g"), self.original, self.original)
        assert check.verdict == "missed"
        assert check.old_value_hits, "a miss must say where the old value still is"

    def test_new_added_but_old_left_elsewhere_is_partly_done(self):
        revised = make_artwork("NET WT 600 g", "NET WT 480 g")
        check = check_row(make_row("NET WT 480 g", "NET WT 600 g"), self.original, revised)
        assert check.verdict == "partly_done"

    def test_neither_value_printed_is_not_found(self):
        revised = make_artwork("NET WEIGHT SIX HUNDRED GRAMS", "HIGH IN FIBRE")
        check = check_row(make_row("NET WT 480 g", "NET WT 600 g"), self.original, revised)
        assert check.verdict == "not_found"

    def test_a_new_value_already_on_the_original_proves_nothing(self):
        # "600 g" was printed on the original already; the old value is untouched.
        original = make_artwork("NET WT 480 g", "Family size 600 g")
        check = check_row(make_row("NET WT 480 g", "600 g"), original, original)
        assert check.verdict == "missed"

    def test_a_loose_match_is_flagged_as_approximate(self):
        original = make_artwork("Start tapping your tail fins!")
        revised = make_artwork("Berry good mornings start with a splash of crunch.!")
        row = make_row("Start tapping your tail fins!", "Berry good mornings start - with a splash of crunch")
        check = check_row(row, original, revised)
        assert check.verdict == "done"
        assert check.approximate is True
        assert "approximate" in check.evidence

    def test_a_short_value_never_matches_loosely(self):
        # Every word of "per pack (600 g)" is on the page, but scattered: the
        # header was not changed. This must be "missed", not "approximate".
        original = make_artwork("NET WT 480 g", "per pack (480 g)")
        revised = make_artwork("NET WT 600 g", "per pack (480 g)")
        check = check_row(make_row("per pack (480 g)", "per pack (600 g)"), original, revised)
        assert check.verdict == "missed"
        assert check.approximate is False

    def test_a_one_word_change_in_a_long_list_is_not_called_missed(self):
        # The lenient grounding match would call the old list "still printed"
        # (most of its words survive). The strict rule must not.
        old = "Oat flakes (58%), Honey (9%), Almonds (5%), Sea salt"
        new = "Oat flakes (58%), Date syrup (9%), Almonds (5%), Sea salt"
        check = check_row(make_row(old, new), make_artwork(old), make_artwork(new))
        assert check.verdict == "done"

    def test_a_new_value_that_contains_the_old_one(self):
        original = make_artwork("Oats")
        done = check_row(make_row("Oats", "Oats (60%)"), original, make_artwork("Oats (60%)"))
        assert done.verdict == "done"
        partly = check_row(make_row("Oats", "Oats (60%)"), original, make_artwork("Oats (60%)", "Oats"))
        assert partly.verdict == "partly_done"


# --------------------------------------------------------------------------
# check_row - removals, waiting, and what text cannot judge
# --------------------------------------------------------------------------


class TestRemovalAndOtherRows:
    original = make_artwork("MADE WITH REAL HONEY", "5 012345 678900")

    def test_removed_text_is_done(self):
        revised = make_artwork("5 012345 678900")
        assert check_row(make_row("MADE WITH REAL HONEY", "Remove"), self.original, revised).verdict == "done"

    def test_text_that_should_be_removed_but_is_still_there_is_missed(self):
        check = check_row(make_row("MADE WITH REAL HONEY", "Remove"), self.original, self.original)
        assert check.verdict == "missed"

    def test_the_empty_barcode_instruction_is_a_removal(self):
        row = make_row(
            "5 012345 678900",
            "Leave barcode area empty (clear box, do not place any code); new code to follow from GS1 team",
            pending_item=True,
        )
        assert check_row(row, self.original, make_artwork("MADE WITH REAL HONEY")).verdict == "done"
        assert check_row(row, self.original, self.original).verdict == "missed"

    @pytest.mark.parametrize("new", ["to be supplied by product team", "", "TBC"])
    def test_a_row_with_no_value_yet_is_waiting(self, new):
        check = check_row(make_row("MADE WITH REAL HONEY", new), self.original, self.original)
        assert check.verdict == "waiting"

    def test_a_picture_is_checked_by_eye(self):
        # "Honey drop illustration" is a description, not text on the pack.
        check = check_row(make_row("Honey drop illustration", "Remove"), self.original, self.original)
        assert check.verdict == "check_by_eye"

    def test_a_flat_revision_is_checked_by_eye_never_done(self):
        check = check_row(make_row("MADE WITH REAL HONEY", "Remove"), self.original, flat_image())
        assert check.verdict == "check_by_eye"
        assert "no live text" in check.evidence


# --------------------------------------------------------------------------
# check_protected
# --------------------------------------------------------------------------


class TestProtected:
    original = make_artwork("Dancing Fish Granola Co.", "BERRY CRUNCH", "Dancing Fish Granola Co., Bristol")

    def test_still_printed_is_unchanged(self):
        assert check_protected(protect("BERRY CRUNCH"), self.original, self.original).verdict == "unchanged"

    def test_reworded_is_changed(self):
        revised = make_artwork("Dancing Fish Granola Co.", "BERRY CRISP", "Dancing Fish Granola Co., Bristol")
        assert check_protected(protect("BERRY CRUNCH"), self.original, revised).verdict == "changed"

    def test_added_punctuation_alone_is_not_reported(self):
        # Known limit, stated here on purpose: "BERRY CRUNCH!" still contains
        # the whole phrase "BERRY CRUNCH", so text matching sees no change.
        revised = make_artwork("Dancing Fish Granola Co.", "BERRY CRUNCH!", "Dancing Fish Granola Co., Bristol")
        assert check_protected(protect("BERRY CRUNCH"), self.original, revised).verdict == "unchanged"

    def test_printed_fewer_times_than_before_is_changed(self):
        # The brand name was printed twice; the agency dropped one of them.
        revised = make_artwork("Dancing Fish Granola Co.", "BERRY CRUNCH", "Bristol")
        check = check_protected(protect("Dancing Fish Granola Co."), self.original, revised)
        assert check.verdict == "changed"
        assert "2 times" in check.evidence

    def test_a_picture_is_checked_by_eye(self):
        assert check_protected(protect("Fish mascot"), self.original, self.original).verdict == "check_by_eye"

    def test_a_flat_revision_is_checked_by_eye(self):
        assert check_protected(protect("BERRY CRUNCH"), self.original, flat_image()).verdict == "check_by_eye"


# --------------------------------------------------------------------------
# check_revision - the whole report
# --------------------------------------------------------------------------


class TestReport:
    def test_rejected_rows_are_not_checked(self):
        brief = Brief(rows=[make_row("A", "B", id="R1"), make_row("C", "D", id="R2", status="rejected")])
        art = make_artwork("A", "C")
        assert [c.row_id for c in check_revision(brief, art, art).rows] == ["R1"]

    def test_counts_and_problems(self):
        brief = Brief(
            rows=[make_row("NET WT 480 g", "NET WT 600 g")],
            do_not_change=[protect("BERRY CRUNCH")],
        )
        original = make_artwork("NET WT 480 g", "BERRY CRUNCH")
        report = check_revision(brief, original, make_artwork("NET WT 480 g", "BERRY CRISP"))
        assert report.counts() == {"missed": 1, "changed": 1}
        assert len(report.problems()) == 2


# --------------------------------------------------------------------------
# The Berry Crunch sample, end to end
# --------------------------------------------------------------------------


def sample_brief() -> Brief:
    """The committed sample brief, read back from its JSON export."""
    return load_json(SAMPLE_BRIEF)


class TestBerryCrunchSample:
    """The committed sample brief against the generated revisions.

    The revisions come from tools/make_example_artwork.py (GOOD_REVISION and
    MISTAKES_REVISION), drawn as real PDFs and read back through ingest.
    """

    def test_an_untouched_revision_has_nothing_done(self, artwork):
        report = check_revision(sample_brief(), artwork, artwork)
        verdicts = {c.verdict for c in report.rows}
        assert "done" not in verdicts
        assert {c.verdict for c in report.protected} <= {"unchanged", "check_by_eye"}

    def test_a_careful_revision_has_every_checkable_row_done(self, artwork, revised_good):
        report = check_revision(sample_brief(), artwork, revised_good)
        for check in report.rows:
            assert check.verdict in {"done", "waiting", "check_by_eye"}, (check.row_id, check.evidence)
        assert sum(c.verdict == "done" for c in report.rows) == len(GOOD_REVISION)
        assert report.problems() == []

    def test_a_careless_revision_is_caught(self, artwork, revised_mistakes):
        report = check_revision(sample_brief(), artwork, revised_mistakes)
        problems = {(c.element, c.verdict) for c in report.problems()}
        assert problems == {
            ("Honey claim (front)", "missed"),                  # left the honey claim in
            ("Nutrition - per pack column header", "missed"),   # forgot the nutrition header
            ("High in fibre claim", "changed"),                 # touched a protected claim
        }

    def test_a_missed_row_points_at_the_leftover_text(self, artwork, revised_mistakes):
        report = check_revision(sample_brief(), artwork, revised_mistakes)
        honey = next(c for c in report.rows if c.element == "Honey claim (front)")
        assert len(honey.old_value_hits) == 1
        hit = honey.old_value_hits[0]
        assert hit.page == 1
        assert hit.bbox[2] > hit.bbox[0] and hit.bbox[3] > hit.bbox[1]

    def test_the_report_is_the_same_every_run(self, artwork, revised_good):
        runs = [check_revision(sample_brief(), artwork, revised_good).model_dump_json() for _ in range(3)]
        assert len(set(runs)) == 1


class TestRevisionGenerator:
    def test_the_original_pack_is_unchanged_by_the_edit_support(self, artwork, tmp_path):
        # build() with no edits must draw exactly the committed artwork's text.
        # (Bytes differ - reportlab stamps a creation date - so compare text.)
        from src.ingest import load_artwork
        from tools.make_example_artwork import build

        fresh = load_artwork(build(tmp_path / "fresh.pdf"))

        def layer(a):
            return [(s.text, [round(v, 2) for v in s.bbox]) for p in a.pages for s in p.spans]

        assert layer(fresh) == layer(artwork)

    def test_the_good_revision_left_the_barcode_area_empty(self, revised_good):
        assert find_text("5 012345 678900", revised_good) == []


# --------------------------------------------------------------------------
# #2 Changes nobody asked for
# --------------------------------------------------------------------------


from src.stages.verify_revision import find_unrequested_changes  # noqa: E402


class TestUnrequestedChanges:
    original = make_artwork("NET WT 480 g", "Store in a cool, dry place.", "Best before: see top of pack.")
    brief = Brief(rows=[make_row("NET WT 480 g", "NET WT 600 g")])

    def test_a_requested_change_is_not_reported(self):
        revised = make_artwork("NET WT 600 g", "Store in a cool, dry place.", "Best before: see top of pack.")
        assert find_unrequested_changes(self.brief, self.original, revised) == []

    def test_an_edit_nobody_asked_for_is_reported_with_context(self):
        revised = make_artwork("NET WT 600 g", "Store in a cool, damp place.", "Best before: see top of pack.")
        changes = find_unrequested_changes(self.brief, self.original, revised)
        assert [(c.kind, c.text) for c in changes] == [("removed", "dry"), ("added", "damp")]
        assert changes[1].context == "... in a cool, [damp] place. Best before: ..."
        assert changes[1].bbox is not None   # can be boxed on the revision

    def test_removed_text_nobody_asked_about_is_reported(self):
        revised = make_artwork("NET WT 600 g", "Store in a cool, dry place.")
        changes = find_unrequested_changes(self.brief, self.original, revised)
        assert [(c.kind, c.text) for c in changes] == [("removed", "Best before: see top of pack.")]

    def test_rewrapped_lines_are_not_a_change(self):
        original = make_artwork("Oats (58%), Honey", "(9%), Almonds (4%), Salt.")
        revised = make_artwork("Oats (58%),", "Honey (9%), Almonds", "(4%), Salt.")
        assert find_unrequested_changes(Brief(), original, revised) == []

    def test_a_single_letter_is_not_explained_by_a_longer_value_by_accident(self):
        # "kg" is not inside "NET WT 480 g" as a word, so swapping g for kg elsewhere is reported.
        original = make_artwork("NET WT 480 g", "Fill to 1 g")
        revised = make_artwork("NET WT 600 g", "Fill to 1 kg")
        assert ("added", "kg") in [(c.kind, c.text) for c in find_unrequested_changes(self.brief, original, revised)]

    def test_the_report_carries_them_and_the_sample_revisions_have_none(self, artwork, revised_good, revised_mistakes):
        assert check_revision(sample_brief(), artwork, revised_good).unrequested == []
        assert check_revision(sample_brief(), artwork, revised_mistakes).unrequested == []

    def test_a_flat_revision_is_not_compared(self):
        assert check_revision(self.brief, self.original, flat_image()).unrequested == []


# --------------------------------------------------------------------------
# #3 Where the text is, not just what it says
# --------------------------------------------------------------------------


class TestPosition:
    # Line 0 is the front net weight, line 3 the nutrition header, far below.
    original = make_artwork("NET WT 480 g", "HIGH IN FIBRE", "NUTRITION", "per pack (480 g)")

    def test_a_new_value_found_only_inside_another_rows_change_is_missed(self):
        # The agency fixed the header but not the front: "600 g" now appears,
        # but only inside "per pack (600 g)". The front row is missed.
        revised = make_artwork("NET WT 480 g", "HIGH IN FIBRE", "NUTRITION", "per pack (600 g)")
        check = check_row(make_row("NET WT 480 g", "600 g"), self.original, revised)
        assert check.verdict == "missed"
        assert "printed elsewhere on the pack, but not where the old value was" in check.evidence

    def test_the_same_change_made_in_place_is_done(self):
        revised = make_artwork("NET WT 600 g", "HIGH IN FIBRE", "NUTRITION", "per pack (600 g)")
        check = check_row(make_row("NET WT 480 g", "600 g"), self.original, revised)
        assert check.verdict == "done" and not check.moved

    def test_a_value_moved_to_another_place_is_done_but_flagged(self):
        # Old net weight gone from the top; the new one printed at the bottom.
        revised = make_artwork("", "HIGH IN FIBRE", "NUTRITION", "per pack (480 g)", "NET WT 600 g")
        check = check_row(make_row("NET WT 480 g", "NET WT 600 g"), self.original, revised)
        assert check.verdict == "done"
        assert check.moved is True
        assert "different place" in check.evidence

    def test_longer_new_text_in_the_same_place_counts_as_in_place(self):
        original = make_artwork("Start tapping!")
        revised = make_artwork("Berry good mornings start with a splash of crunch")
        check = check_row(make_row("Start tapping!", "Berry good mornings start with a splash of crunch"), original, revised)
        assert check.verdict == "done" and not check.moved

    def test_the_sample_revisions_are_unchanged_by_the_position_rule(self, artwork, revised_good):
        report = check_revision(sample_brief(), artwork, revised_good)
        assert not any(c.moved for c in report.rows)
        assert report.problems() == []


# --------------------------------------------------------------------------
# #4 Revision rounds
# --------------------------------------------------------------------------


from src.stages.verify_revision import attention_items, compare_rounds  # noqa: E402


class TestRounds:
    def test_mistakes_then_good_is_mostly_fixed(self, artwork, revised_mistakes, revised_good):
        round_1 = check_revision(sample_brief(), artwork, revised_mistakes)
        round_2 = check_revision(sample_brief(), artwork, revised_good)
        comparison = compare_rounds(round_1, round_2)
        assert "R4 Honey claim (front)" in comparison.fixed
        assert "Do not change: High in fibre claim" in comparison.fixed
        assert comparison.still_open == ["Pack check: The number of servings does not fit the pack weight"]
        # Fixing the header to 600 g exposed per-pack figures never recalculated.
        assert len(comparison.new_problems) == 1 and "per pack (600 g)" in comparison.new_problems[0]

    def test_the_same_revision_twice_fixes_nothing_and_breaks_nothing(self, artwork, revised_mistakes):
        report = check_revision(sample_brief(), artwork, revised_mistakes)
        comparison = compare_rounds(report, report)
        assert comparison.fixed == [] and comparison.new_problems == []
        assert len(comparison.still_open) == len(attention_items(report))

    def test_attention_items_cover_every_kind_of_problem(self, artwork, revised_mistakes):
        keys = attention_items(check_revision(sample_brief(), artwork, revised_mistakes)).keys()
        assert {k.split(":")[0] for k in keys} == {"row", "protected", "pack"}


# --------------------------------------------------------------------------
# Two rule refinements found while building the edge-case samples
# --------------------------------------------------------------------------


class TestLeaveEmpty:
    original = make_artwork("NET WT 480 g", "5 012345 678900")
    row = make_row(
        "5 012345 678900",
        "Leave barcode area empty (clear box, do not place any code); new code to follow from GS1 team",
        pending_item=True,
    )

    def test_a_different_code_in_the_empty_area_is_missed(self):
        check = check_row(self.row, self.original, make_artwork("NET WT 480 g", "5 012345 678909"))
        assert check.verdict == "missed"
        assert "should be left empty" in check.evidence and "678909" in check.evidence

    def test_an_empty_area_is_done(self):
        check = check_row(self.row, self.original, make_artwork("NET WT 480 g", ""))
        assert check.verdict == "done"


class TestFusedChanges:
    def test_two_requested_changes_side_by_side_are_not_unrequested(self):
        brief = Brief(rows=[
            make_row("Start tapping!", "Berry good mornings start with a splash of crunch", id="R1"),
            make_row("(16.9 oz)", "21.2 oz", id="R2"),
        ])
        original = make_artwork("Start tapping!", "(16.9 oz)", "HIGH IN FIBRE")
        # Reading order changes, so the diff sees one fused chunk.
        revised = make_artwork("HIGH IN FIBRE", "Berry good mornings start with a splash of crunch", "(21.2 oz)")
        assert find_unrequested_changes(brief, original, revised) == []

    def test_a_sneaky_word_inside_a_fused_chunk_is_still_reported(self):
        brief = Brief(rows=[make_row("(16.9 oz)", "21.2 oz", id="R2")])
        original = make_artwork("(16.9 oz)", "HIGH IN FIBRE")
        revised = make_artwork("HIGH IN FIBRE", "(21.2 oz) PREMIUM")
        changes = find_unrequested_changes(brief, original, revised)
        # Reported with the chunk it arrived in, so it reads in context.
        assert len(changes) == 1 and changes[0].kind == "added"
        assert "PREMIUM" in changes[0].text
