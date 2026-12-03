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
    check_allergen_emphasis,
    check_barcodes,
    check_ingredient_percentages,
    check_net_weight,
    check_nutrition,
    declared_percentage,
    split_top_level,
    gtin_check_digit,
    is_valid_gtin,
    load_allergen_words,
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
# #11 Ingredient percentages
# --------------------------------------------------------------------------


class TestIngredientParsing:
    def test_commas_inside_brackets_do_not_split(self):
        items = split_top_level("Oats (58%), Berries (12%) (cranberries, blueberries), Salt")
        assert items == ["Oats (58%)", "Berries (12%) (cranberries, blueberries)", "Salt"]

    @pytest.mark.parametrize(
        "item, expected",
        [
            ("Oats (58%)", 58.0),
            ("Dried berries (12%) (cranberries (5%), blueberries)", 12.0),
            ("Chocolate (cocoa (30%), sugar)", None),   # 30% is the cocoa's, not the chocolate's
            ("Sea salt", None),
            ("Honey (0,5%)", 0.5),
        ],
    )
    def test_only_the_items_own_percentage_counts(self, item, expected):
        assert declared_percentage(item) == expected


class TestIngredientPercentages:
    def test_a_sensible_list_gives_no_finding(self):
        art = make_artwork("INGREDIENTS", "Oats (58%), Berries (12%), Honey (9%), Salt.")
        assert check_ingredient_percentages(art) == []

    def test_more_than_100_percent_is_reported_with_the_sum(self):
        art = make_artwork("INGREDIENTS: Oats (70%), Berries (25%), Honey (9%).")
        findings = check_ingredient_percentages(art)
        assert [f.title for f in findings] == ["Ingredient percentages add up to more than 100%"]
        assert "104%" in findings[0].detail and "70% + 25% + 9%" in findings[0].detail

    def test_a_rising_percentage_is_out_of_order(self):
        art = make_artwork("INGREDIENTS: Oats (40%), Honey (9%), Berries (12%), Salt.")
        findings = check_ingredient_percentages(art)
        assert [f.title for f in findings] == ["Ingredient percentages are out of order"]
        assert '"Berries" (12%) comes after "Honey" (9%)' in findings[0].detail

    def test_small_ingredients_may_be_in_any_order(self):
        art = make_artwork("INGREDIENTS: Oats (90%), Salt (1%), Yeast (1.5%).")
        assert check_ingredient_percentages(art) == []

    def test_the_list_ends_at_the_allergen_statement(self):
        art = make_artwork("INGREDIENTS: Oats (60%), Honey (30%)", "ALLERGENS: Contains OATS (100%)")
        assert check_ingredient_percentages(art) == []

    def test_a_decimal_point_does_not_end_the_list(self):
        art = make_artwork("INGREDIENTS: Oats (60%), Honey (39.5%), Salt (0.5%).")
        assert check_ingredient_percentages(art) == []
        art = make_artwork("INGREDIENTS: Oats (60%), Honey (39.5%), Salt (0.5%), Nuts (2.5%).")
        assert [f.title for f in check_ingredient_percentages(art)] == [
            "Ingredient percentages add up to more than 100%",
            "Ingredient percentages are out of order",
        ]

    def test_no_ingredients_list_no_finding(self):
        assert check_ingredient_percentages(make_artwork("NET WT 480 g")) == []


# --------------------------------------------------------------------------
# #13 Net weight, ounces and servings
# --------------------------------------------------------------------------


def titles(findings):
    return [f.title for f in findings]


class TestNetWeight:
    def test_a_consistent_pack_gives_no_finding(self):
        art = make_artwork(
            "NET WT 480 g", "(16.9 oz)", "per 50 g serving", "per pack (480 g)", "About 10 servings per pack"
        )
        assert check_net_weight(art) == []

    def test_two_different_weights_are_reported(self):
        art = make_artwork("NET WT 600 g", "per pack (480 g)")
        findings = check_net_weight(art)
        assert titles(findings) == ["Two different pack weights are printed"]
        assert '"NET WT 600 g" says 600 g, but "per pack (480 g)" says 480 g.' == findings[0].detail
        assert findings[0].bbox == [10.0, 20.0, 200.0, 32.0]   # points at the odd one out

    def test_kilograms_and_grams_are_compared_as_weights(self):
        assert check_net_weight(make_artwork("Net weight: 0.6 kg", "per pack (600 g)")) == []

    def test_an_ounce_figure_left_from_the_old_weight_is_reported(self):
        findings = check_net_weight(make_artwork("NET WT 600 g", "(16.9 oz)"))
        assert titles(findings) == ["The ounce figure does not match the net weight"]
        assert "600 g is 21.2 oz" in findings[0].detail

    def test_rounding_in_the_ounce_figure_is_allowed(self):
        assert check_net_weight(make_artwork("NET WT 600 g", "(21.1 oz)")) == []

    def test_about_n_servings_must_round_to_the_real_number(self):
        art = make_artwork("NET WT 600 g", "per 50 g serving", "About 10 servings per pack")
        findings = check_net_weight(art)
        assert titles(findings) == ["The number of servings does not fit the pack weight"]
        assert "600 g in 50 g servings is 12 servings" in findings[0].detail

    def test_about_allows_rounding_but_an_exact_count_does_not(self):
        about = make_artwork("NET WT 480 g", "per 50 g serving", "About 10 servings per pack")
        exact = make_artwork("NET WT 480 g", "per 50 g serving", "10 servings per pack")
        assert check_net_weight(about) == []
        assert titles(check_net_weight(exact)) == ["The number of servings does not fit the pack weight"]

    def test_no_weight_printed_no_finding(self):
        assert check_net_weight(make_artwork("BERRY CRUNCH", "(16.9 oz)")) == []


class TestNetWeightOnTheSamples:
    def test_the_good_revision_still_has_the_old_servings_line(self, revised_good):
        # The servings row is "to be supplied" in the brief, so the agency left
        # it - and the pack check shows the pack does not add up until it arrives.
        assert titles(check_net_weight(revised_good)) == [
            "The number of servings does not fit the pack weight"
        ]

    def test_the_careless_revision_contradicts_itself(self, revised_mistakes):
        assert titles(check_net_weight(revised_mistakes)) == [
            "Two different pack weights are printed",
            "The number of servings does not fit the pack weight",
        ]


# --------------------------------------------------------------------------
# #10 Nutrition panel arithmetic
# --------------------------------------------------------------------------

# Column x positions for a hand-built nutrition table (PDF points).
COLUMN_X = [10.0, 160.0, 240.0, 320.0]


def nutrition_table(*rows: tuple[str, ...]) -> Artwork:
    """One page with a table: each tuple is a row, each cell a span at its column."""
    spans = [
        TextSpan(text=cell, bbox=[COLUMN_X[c], 20.0 * r, COLUMN_X[c] + 60, 20.0 * r + 9], page=1)
        for r, row in enumerate(rows)
        for c, cell in enumerate(row)
        if cell
    ]
    return Artwork(
        path="t.pdf", file_kind="pdf",
        pages=[Page(number=1, png_base64="", width_px=0, height_px=0, spans=spans)],
    )


HEADER = ("Typical values", "per 100 g", "per 50 g serving", "per pack (480 g)")


class TestNutrition:
    def test_the_sample_figures_follow(self):
        art = nutrition_table(
            HEADER,
            ("Energy", "1823 kJ / 436 kcal", "912 kJ / 218 kcal", "8750 kJ / 2093 kcal"),
            ("Fat", "16.2 g", "8.1 g", "77.8 g"),
            ("Salt", "0.31 g", "0.16 g", "1.49 g"),
        )
        assert check_nutrition(art) == []

    def test_a_relabelled_column_with_old_figures_is_reported(self):
        art = nutrition_table(
            ("Typical values", "per 100 g", "per 50 g serving", "per pack (600 g)"),
            ("Energy", "1823 kJ / 436 kcal", "912 kJ / 218 kcal", "8750 kJ / 2093 kcal"),
            ("Fat", "16.2 g", "8.1 g", "77.8 g"),
        )
        findings = check_nutrition(art)
        assert [f.title for f in findings] == ['The "per pack (600 g)" column does not follow from per 100 g']
        assert "2 of 2 rows differ (Energy, Fat)" in findings[0].detail
        assert "1823 per 100 g x 6 = 10938, but 8750 is printed" in findings[0].detail
        assert "The product team must confirm the figures." in findings[0].detail

    def test_each_column_is_checked_on_its_own(self):
        art = nutrition_table(HEADER, ("Fat", "16.2 g", "9.9 g", "77.8 g"))
        findings = check_nutrition(art)
        assert [f.title for f in findings] == ['The "per 50 g serving" column does not follow from per 100 g']

    def test_rounding_on_the_pack_is_allowed(self):
        # 1823 x 0.5 = 911.5, printed as 912; 0.31 x 4.8 = 1.488, printed 1.49.
        art = nutrition_table(HEADER, ("Energy", "1823 kJ", "912 kJ", "8750 kJ"), ("Salt", "0.31 g", "0.16 g", "1.49 g"))
        assert check_nutrition(art) == []

    def test_the_second_number_in_a_cell_is_checked_too(self):
        # kJ follows, kcal does not.
        art = nutrition_table(HEADER, ("Energy", "1823 kJ / 436 kcal", "912 kJ / 218 kcal", "8750 kJ / 2500 kcal"))
        findings = check_nutrition(art)
        assert len(findings) == 1 and "436 per 100 g x 4.8" in findings[0].detail

    def test_no_per_100_column_no_finding(self):
        art = nutrition_table(("Typical values", "per serving", "", "per pack (480 g)"), ("Fat", "8.1 g", "", "77.8 g"))
        assert check_nutrition(art) == []

    def test_the_good_sample_revision_still_has_480_g_figures(self, revised_good):
        findings = check_nutrition(revised_good)
        assert len(findings) == 1
        assert "8 of 8 rows differ" in findings[0].detail


# --------------------------------------------------------------------------
# #12 Allergen emphasis
# --------------------------------------------------------------------------


def spans_artwork(*spans: tuple[str, bool]) -> Artwork:
    """One page from (text, bold) pairs, laid out left to right on one line."""
    built = [
        TextSpan(text=text, bbox=[10.0 + 80 * i, 0.0, 80.0 + 80 * i, 10.0], page=1, bold=bold)
        for i, (text, bold) in enumerate(spans)
    ]
    return Artwork(
        path="t.pdf", file_kind="pdf",
        pages=[Page(number=1, png_base64="", width_px=0, height_px=0, spans=built)],
    )


class TestAllergenWords:
    def test_the_knowledge_file_is_parsed(self):
        words = load_allergen_words()
        assert words["almonds"] == "Nuts"
        assert words["milk"] == "Milk"
        assert words["brazil nuts"] == "Nuts"

    def test_the_format_is_data(self):
        assert load_allergen_words("# heading\n- Seeds: poppy, chia\nnot a line") == {
            "poppy": "Seeds",
            "chia": "Seeds",
        }


class TestAllergenEmphasis:
    def test_allergens_in_capitals_pass(self):
        art = make_artwork("INGREDIENTS: Wholegrain OAT flakes (58%), ALMONDS (4%), Rice flour.")
        assert check_allergen_emphasis(art) == []

    def test_an_allergen_in_a_bold_span_passes(self):
        art = spans_artwork(("INGREDIENTS: Oat flakes, skimmed", False), ("milk", True), ("powder, salt.", False))
        # "Oat" is neither bold nor capitals - only that one is reported.
        findings = check_allergen_emphasis(art)
        assert len(findings) == 1
        assert findings[0].detail.startswith('"Oat" (Cereals containing gluten) is printed like the rest')

    def test_plain_allergens_are_listed_once_each(self):
        art = make_artwork("INGREDIENTS: Sugar, milk powder, hazelnuts, cocoa, milk fat.")
        findings = check_allergen_emphasis(art)
        assert [f.title for f in findings] == ["Allergens in the ingredients list are not emphasised"]
        assert '"milk", "hazelnuts" (Milk, Nuts) are printed like the rest' in findings[0].detail

    def test_only_whole_words_count(self):
        # "goats" is not "oats"; "Eggplant" is not "egg".
        assert check_allergen_emphasis(make_artwork("INGREDIENTS: goats cheese flavour, Eggplant.")) != []
        assert "oats" not in check_allergen_emphasis(make_artwork("INGREDIENTS: goats cheese flavour."))[0].detail
        assert check_allergen_emphasis(make_artwork("INGREDIENTS: Eggplant, rice.")) == []

    def test_text_outside_the_ingredients_list_is_ignored(self):
        # The brand name says "Fish"; the allergen statement says "nuts".
        art = make_artwork("Dancing Fish Granola Co.", "INGREDIENTS: OATS, rice.", "May contain other nuts.")
        assert check_allergen_emphasis(art) == []

    def test_the_sample_pack_emphasises_its_allergens(self, artwork):
        assert check_allergen_emphasis(artwork) == []


class TestBoldFromIngest:
    def test_bold_spans_are_marked_on_the_sample(self, artwork):
        bold = {s.text for s in artwork.pages[0].spans if s.bold}
        assert "INGREDIENTS" in bold and "BERRY CRUNCH" in bold
        assert "(16.9 oz)" not in bold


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
        assert report.checks_run == [
            "barcode", "ingredient_percentages", "net_weight", "nutrition", "allergen_emphasis"
        ]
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
