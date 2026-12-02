"""Unit tests for the quote normaliser (guide E4: straight vs curly, '&', spaces)."""

from __future__ import annotations

import pytest

from src.normalise import (
    grams_to_oz,
    normalise,
    parse_weight_grams,
    quote_is_verbatim,
    value_is_grounded,
)


class TestNormalise:
    def test_curly_and_straight_quotes_are_equal(self):
        assert normalise("“Berry good mornings”") == normalise('"Berry good mornings"')

    def test_apostrophes_are_equal(self):
        assert normalise("It’s been there") == normalise("It's been there")

    def test_ampersand_matches_the_word_and(self):
        assert normalise("swishing & shaking") == normalise("swishing and shaking")

    def test_dashes_collapse(self):
        assert normalise("480 – 600 g") == normalise("480 - 600 g")

    def test_whitespace_runs_collapse(self):
        assert normalise("Net   wt\n\n480  g") == "net wt 480 g"

    def test_non_breaking_space(self):
        assert normalise("480 g") == "480 g"

    def test_case_folding_can_be_turned_off(self):
        assert normalise("BERRY", fold_case=False) == "BERRY"


class TestQuoteIsVerbatim:
    EMAIL = (
        "we're moving Berry Crunch from 480 g to 600 g. Marketing have been\n"
        "pushing for this. Can you remove the line “Start tapping, swishing &\n"
        "shaking your tail fins!”? We're replacing it with new copy "
        '"Berry good mornings start with a splash of crunch".'
    )

    def test_plain_fragment_is_found(self):
        assert quote_is_verbatim("moving Berry Crunch from 480 g to 600 g", self.EMAIL)

    def test_fragment_spanning_a_line_break_is_found(self):
        # The email wraps mid-sentence; the quote must still verify.
        assert quote_is_verbatim(
            "Start tapping, swishing & shaking your tail fins!", self.EMAIL
        )

    def test_curly_quote_in_email_matches_straight_quote_in_extraction(self):
        assert quote_is_verbatim(
            '"Start tapping, swishing & shaking your tail fins!"', self.EMAIL
        )

    def test_ampersand_written_as_and_still_matches(self):
        assert quote_is_verbatim(
            "Start tapping, swishing and shaking your tail fins!", self.EMAIL
        )

    def test_paraphrase_is_rejected(self):
        # This is the whole point: a model that summarises instead of copying fails.
        assert not quote_is_verbatim(
            "the team wants the pack to be bigger", self.EMAIL
        )

    def test_empty_quote_is_rejected(self):
        assert not quote_is_verbatim("", self.EMAIL)


class TestValueIsGrounded:
    ARTWORK = (
        "Dancing Fish Granola Co. BERRY CRUNCH NET WT 480 g (16.9 oz) "
        "Wholegrain OAT flakes (58%), Honey (9%), Coconut oil (6%)"
    )

    def test_exact_value_is_grounded(self):
        assert value_is_grounded("NET WT 480 g", self.ARTWORK)

    def test_case_and_spacing_differences_are_grounded(self):
        assert value_is_grounded("net wt  480 g", self.ARTWORK)

    def test_longer_value_with_a_dropped_line_break_is_grounded(self):
        assert value_is_grounded(
            "Wholegrain OAT flakes (58%), Honey (9%), Coconut oil (6%).", self.ARTWORK
        )

    def test_invented_value_is_not_grounded(self):
        assert not value_is_grounded("ORGANIC CERTIFIED BY SOIL ASSOCIATION", self.ARTWORK)

    def test_short_invented_value_is_not_grounded(self):
        assert not value_is_grounded("600 g", self.ARTWORK)

    def test_empty_inputs_are_not_grounded(self):
        assert not value_is_grounded("", self.ARTWORK)
        assert not value_is_grounded("480 g", "")


class TestWeights:
    @pytest.mark.parametrize(
        ("grams", "expected"),
        [(600, 21.2), (480, 16.9), (1000, 35.3)],
    )
    def test_grams_to_oz_matches_the_guide(self, grams, expected):
        assert grams_to_oz(grams) == expected

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("NET WT 480 g", 480.0),
            ("480g", 480.0),
            ("Net weight 600 G", 600.0),
            ("per pack (480 g)", 480.0),
            ("no weight here", None),
        ],
    )
    def test_parse_weight_grams(self, text, expected):
        assert parse_weight_grams(text) == expected
