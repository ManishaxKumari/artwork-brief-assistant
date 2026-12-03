"""Picture comparison - areas outside the text whose pixels changed.

Uses small PDFs drawn with reportlab and read back through ingest, so the
renders are real, plus the Berry Crunch sample and its two revisions.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A6
from reportlab.pdfgen import canvas

from src.brief import load_json
from src.ingest import load_artwork
from src.stages.picture_diff import compare_page
from src.stages.verify_revision import check_revision

SAMPLE_BRIEF = Path(__file__).resolve().parent.parent / "samples" / "sample_output" / "revision_brief.json"


def draw(path: Path, *, text: str = "BERRY CRUNCH", square: bool = True, circle: bool = False) -> Path:
    """A tiny pack: one line of text, and optionally a square and a circle."""
    c = canvas.Canvas(str(path), pagesize=A6)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(20, 380, text)
    if square:
        c.rect(40, 200, 60, 60, fill=1)
    if circle:
        c.circle(200, 100, 25, fill=1)
    c.save()
    return path


class TestComparePage:
    def test_identical_pages_have_no_changes(self, tmp_path):
        a = load_artwork(draw(tmp_path / "a.pdf"))
        b = load_artwork(draw(tmp_path / "b.pdf"))
        assert compare_page(a.pages[0], b.pages[0]) == []

    def test_a_removed_picture_is_found_where_it_was(self, tmp_path):
        a = load_artwork(draw(tmp_path / "a.pdf"))
        b = load_artwork(draw(tmp_path / "b.pdf", square=False))
        changes = compare_page(a.pages[0], b.pages[0])
        assert len(changes) == 1
        x0, y0, x1, y1 = changes[0].bbox
        # The square was drawn at x 40-100; PDF y 200-260 from the bottom of a
        # 419.5 pt page is y 159.5-219.5 from the top.
        assert x0 <= 40 <= x1 and x0 <= 100 <= x1
        assert y0 <= 160 and y1 >= 219

    def test_two_separate_pictures_are_two_areas(self, tmp_path):
        a = load_artwork(draw(tmp_path / "a.pdf"))
        b = load_artwork(draw(tmp_path / "b.pdf", square=False, circle=True))
        assert len(compare_page(a.pages[0], b.pages[0])) == 2

    def test_changed_text_is_not_a_picture_change(self, tmp_path):
        a = load_artwork(draw(tmp_path / "a.pdf", text="BERRY CRUNCH"))
        b = load_artwork(draw(tmp_path / "b.pdf", text="BERRY CRISP!!"))
        assert compare_page(a.pages[0], b.pages[0]) == []

    def test_pages_without_a_render_cannot_be_compared(self, tmp_path):
        a = load_artwork(draw(tmp_path / "a.pdf"))
        blank = a.pages[0].model_copy(update={"png_base64": ""})
        assert compare_page(a.pages[0], blank) is None


class TestPictureVerdicts:
    def test_an_untouched_revision_settles_both_pictures(self, artwork):
        report = check_revision(load_json(SAMPLE_BRIEF), artwork, artwork)
        assert report.pictures_compared and report.picture_changes == []
        honey = next(c for c in report.rows if c.element == "Honey drop illustration")
        mascot = next(p for p in report.protected if p.element == "Fish mascot")
        assert honey.verdict == "missed"
        assert mascot.verdict == "unchanged"

    def test_the_good_revision_points_at_the_changed_areas(self, artwork, revised_good):
        report = check_revision(load_json(SAMPLE_BRIEF), artwork, revised_good)
        # The honey drop and the barcode bars.
        assert len(report.picture_changes) == 2
        honey = next(c for c in report.rows if c.element == "Honey drop illustration")
        assert honey.verdict == "check_by_eye"
        assert "2 picture area(s) changed" in honey.evidence
        assert len(honey.old_value_hits) == 2

    def test_hand_built_artworks_without_renders_are_not_compared(self):
        from src.models import Brief
        from tests.test_verify_revision import make_artwork, make_row

        art = make_artwork("Honey drop")
        report = check_revision(Brief(rows=[make_row("Honey drop illustration", "Remove")]), art, art)
        assert report.pictures_compared is False
        assert report.rows[0].verdict == "check_by_eye"
