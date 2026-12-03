"""Pack checks - arithmetic and consistency checks on the printed text.

No model call in this stage, so no fake_llm: small artworks are built by hand
(one TextSpan per printed line), plus the generated Berry Crunch packs.
"""

from __future__ import annotations

import pytest

from src.brief import collect_open_items
from src.checks import _main, format_pack_checks
from src.models import Artwork, Page, PackFinding, TextSpan
from src.stages.pack_checks import (
    check_barcodes,
    gtin_check_digit,
    is_valid_gtin,
    run_pack_checks,
)
from src.state import SessionState


def make_artwork(*lines: str) -> Artwork:
    """One page, one span per line, stacked 20 pt apart."""
    spans = [
        TextSpan(text=line, bbox=[10.0, 20.0 * i, 200.0, 20.0 * i + 12], page=1)
        for i, line in enumerate(lines)
    ]
    page = Page(number=1, png_base64="", width_px=0, height_px=0, spans=spans)
    return Artwork(path="test.pdf", file_kind="pdf", pages=[page])


def flat_image() -> Artwork:
    page = Page(number=1, png_base64="", width_px=0, height_px=0, spans=[])
    return Artwork(path="flat.jpg", file_kind="image", pages=[page])


# --------------------------------------------------------------------------
# #9 Barcode check digit
# --------------------------------------------------------------------------


class TestGtinArithmetic:
    @pytest.mark.parametrize(
        "code",
        [
            "4006381333931",   # EAN-13, the textbook example
            "5 012345 678900",  # the Berry Crunch stand-in, as printed
            "036000291452",    # UPC-A
            "96385074",        # EAN-8
            "00012345600012",  # GTIN-14
        ],
    )
    def test_valid_codes_pass(self, code):
        assert is_valid_gtin(code)

    def test_the_check_digit_is_computed_from_the_right(self):
        assert gtin_check_digit("400638133393") == 1
        assert gtin_check_digit("501234567890") == 0

    @pytest.mark.parametrize("code", ["4006381333932", "5 012345 678901", "96385075"])
    def test_a_wrong_last_digit_fails(self, code):
        assert not is_valid_gtin(code)

    @pytest.mark.parametrize("code", ["1234567", "12345678901", "abcdefghijklm"])
    def test_not_a_gs1_length_or_not_digits_is_not_a_gtin(self, code):
        assert not is_valid_gtin(code)


class TestBarcodeCheck:
    def test_a_correct_barcode_gives_no_finding(self):
        assert check_barcodes(make_artwork("5 012345 678900")) == []

    def test_a_wrong_check_digit_is_reported_with_the_right_one(self):
        findings = check_barcodes(make_artwork("NET WT 600 g", "5 012345 678901"))
        assert len(findings) == 1
        finding = findings[0]
        assert finding.check == "barcode"
        assert "ends in 1" in finding.detail and "is 0" in finding.detail
        assert finding.bbox == [10.0, 20.0, 200.0, 32.0]

    def test_ordinary_numbers_are_not_mistaken_for_barcodes(self):
        art = make_artwork("1823 kJ / 436 kcal", "Unit 7 Harbour Works, Bristol BS1 4TR", "per pack (480 g)")
        assert check_barcodes(art) == []


# --------------------------------------------------------------------------
# The stage as a whole
# --------------------------------------------------------------------------


class TestRunPackChecks:
    def test_a_flat_image_is_noted_not_guessed(self):
        report = run_pack_checks(flat_image())
        assert report.findings == [] and report.checks_run == []
        assert "no live text layer" in report.notes[0]

    def test_the_sample_pack_adds_up(self, artwork):
        report = run_pack_checks(artwork)
        assert "barcode" in report.checks_run
        assert report.findings == []

    def test_findings_become_numbered_open_items(self):
        state = SessionState()
        state.pack_checks.findings = [
            PackFinding(check="barcode", title="Barcode check digit is wrong", detail="a"),
            PackFinding(check="barcode", title="Barcode check digit is wrong", detail="b"),
        ]
        items = [i for i in collect_open_items(state) if i.item.startswith("Pack check")]
        # Two findings with the same title are two problems, not one.
        assert [i.detail for i in items] == ["a", "b"]
        assert all(i.owner == "GS1 team" for i in items)

    def test_the_revision_report_runs_them_on_the_revision(self, artwork):
        from src.brief import load_json
        from src.stages.verify_revision import check_revision

        from tests.test_verify_revision import SAMPLE_BRIEF

        broken = artwork.model_copy(deep=True)
        for span in broken.pages[0].spans:
            span.text = span.text.replace("5 012345 678900", "5 012345 678909")
        report = check_revision(load_json(SAMPLE_BRIEF), artwork, broken)
        assert [f.check for f in report.pack_checks.findings] == ["barcode"]


class TestFormattingAndCommandLine:
    def test_a_clean_report_says_so(self):
        report = run_pack_checks(make_artwork("5 012345 678900"))
        assert "Everything checked adds up." in format_pack_checks(report)

    def test_the_command_line_exit_codes(self, tmp_path, capsys):
        from pathlib import Path

        sample = Path(__file__).resolve().parent.parent / "samples" / "example_artwork.pdf"
        assert _main(["x", str(sample)]) == 0
        assert "Barcode check digit" in capsys.readouterr().out
        assert _main(["x"]) == 2
