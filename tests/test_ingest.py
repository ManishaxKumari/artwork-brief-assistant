"""Phase 1 tests: a PDF with live text, and a flat JPG with none."""

from __future__ import annotations

import base64

import pytest
from PIL import Image

from src.ingest import UnsupportedArtwork, downscale, load_artwork, load_email
from src.models import Artwork
from src.normalise import quote_is_verbatim


class TestLoadPdf:
    def test_loads_pages(self, artwork: Artwork):
        assert artwork.file_kind == "pdf"
        assert len(artwork.pages) == 1

    def test_has_a_live_text_layer(self, artwork: Artwork):
        assert artwork.has_live_text
        assert len(artwork.pages[0].spans) > 20

    def test_spans_carry_bounding_boxes(self, artwork: Artwork):
        span = artwork.pages[0].spans[0]
        assert len(span.bbox) == 4
        assert span.bbox[2] > span.bbox[0]
        assert span.page == 1

    def test_extracted_text_contains_what_is_printed(self, artwork: Artwork):
        text = artwork.extracted_text()
        for printed in (
            "BERRY CRUNCH",
            "NET WT 480 g",
            "Start tapping",
            "Honey (9%)",
            "About 10 servings per pack",
        ):
            assert printed in text, f"missing from the text layer: {printed}"

    def test_render_is_a_valid_png_within_the_size_cap(self, artwork: Artwork):
        page = artwork.pages[0]
        data = base64.b64decode(page.png_base64)
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert max(page.width_px, page.height_px) <= 2000

    def test_page_dimensions_in_points_are_recorded(self, artwork: Artwork):
        # Needed to map a bbox onto the rendered image for the UI highlight.
        assert artwork.pages[0].width_pt > 0
        assert artwork.pages[0].height_pt > 0


class TestLoadFlatImage:
    def test_loads_a_jpg_with_no_text_spans(self, flat_jpg):
        loaded = load_artwork(flat_jpg)
        assert loaded.file_kind == "image"
        assert len(loaded.pages) == 1
        assert loaded.pages[0].spans == []
        assert not loaded.has_live_text

    def test_flat_image_still_renders(self, flat_jpg):
        loaded = load_artwork(flat_jpg)
        data = base64.b64decode(loaded.pages[0].png_base64)
        assert data[:8] == b"\x89PNG\r\n\x1a\n"


class TestErrors:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_artwork(tmp_path / "nope.pdf")

    def test_unsupported_suffix(self, tmp_path):
        path = tmp_path / "brief.docx"
        path.write_bytes(b"not artwork")
        with pytest.raises(UnsupportedArtwork):
            load_artwork(path)

    def test_missing_email(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_email(tmp_path / "nope.txt")


class TestDownscale:
    def test_large_image_is_shrunk(self):
        shrunk = downscale(Image.new("RGB", (4000, 1000)), 2000)
        assert max(shrunk.size) == 2000
        assert shrunk.size == (2000, 500)  # aspect ratio preserved

    def test_small_image_is_untouched(self):
        original = Image.new("RGB", (800, 600))
        assert downscale(original, 2000) is original


class TestEmail:
    def test_sample_email_contains_every_requested_change(self, email_text: str):
        """Each atomic change from guide section A2 is really in the email.

        Checked through the normaliser, because the email wraps mid-sentence -
        a raw substring test would fail on correct text.
        """
        for fragment in (
            "moving Berry Crunch from 480 g to 600 g",
            "the oil is now sunflower oil only",
            "replacing the honey with date syrup",
            "Start tapping, swishing & shaking your tail fins!",
            "Berry good mornings start with a splash of crunch",
            "The new barcode is coming from the GS1 team next week",
        ):
            assert quote_is_verbatim(fragment, email_text), f"not in the email: {fragment}"

    def test_email_mixes_straight_and_curly_quotes(self, email_text: str):
        """The guide warns the quote styles differ; our fixture reproduces that."""
        assert "\u201c" in email_text
        assert '"' in email_text
