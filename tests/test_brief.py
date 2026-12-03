"""Phase 7 tests: the six columns, the wording rules, and every export format."""

from __future__ import annotations

import json
import zipfile

import pytest

from src.brief import (
    COLUMNS,
    build_brief,
    export_csv,
    export_docx,
    export_json,
    export_pdf,
    format_brief,
    open_items_to_dataframe,
    protect_to_dataframe,
    rows_to_records,
    to_dataframe,
    wording_for_new_value,
)
from src.models import BriefRow, Change, ChangeList, OpenItem, ProtectedElement, Question
from src.normalise import normalise
from src.state import SessionState


@pytest.fixture
def state() -> SessionState:
    state = SessionState()
    state.product = "Dancing Fish Granola Co. - Berry Crunch"
    state.changes = ChangeList(
        changes=[
            Change(
                id="C1", summary="weight", target="net weight", action="replace",
                new_value="600 g", source_quote="from 480 g to 600 g",
            )
        ]
    )
    state.rows = [
        BriefRow(
            id="R1", element="Net weight (front)", element_id="E1", change_id="C1",
            current_value="NET WT 480 g", new_value="600 g",
            location="Front panel, bottom-left", reason="Pack size is changing.",
            source='Email: "from 480 g to 600 g"', origin="email",
            status="accepted", verified_on_artwork=True, panel="front",
        ),
        BriefRow(
            id="R2", element="Honey claim", element_id="E2", change_id="C3",
            current_value="MADE WITH REAL HONEY", new_value="Remove",
            location="Front panel, centre", reason="Honey is no longer used.",
            source="Implied by change C3", origin="implied", status="accepted",
            panel="front",
        ),
        BriefRow(
            id="R3", element="Barcode", element_id="E3", change_id="C5",
            current_value="5 012345 678900", new_value="Leave empty",
            location="Back panel, bottom-left", reason="New GTIN required.",
            source='Email: "leave that empty for now"', origin="email",
            status="accepted", pending_item=True, panel="back",
        ),
        BriefRow(
            id="R4", element="Rejected thing", element_id="E4",
            current_value="SOMETHING", new_value="Changed",
            location="Back panel", reason="r", source="Implied by change C1",
            origin="implied", status="rejected",
        ),
    ]
    state.unchanged = [
        ProtectedElement(
            element="Brand name", current_value="Dancing Fish Granola Co.",
            location="Front panel, top-left", reason="Brand asset.", element_id="E9",
        )
    ]
    state.questions = [
        Question(
            id="Q1", text="What are the new nutrition values?", why_it_matters="w",
            blocks_rows=[], kind="missing", state="skipped",
        )
    ]
    return state


@pytest.fixture
def brief(state):
    return build_brief(state)


class TestColumns:
    def test_the_six_columns_are_exact(self):
        """Guide P7.2 - checked against the problem statement wording."""
        assert COLUMNS == [
            "Element",
            "Current value on artwork",
            "New value",
            "Location on artwork",
            "Reason for change",
            "Source (email line or user answer)",
        ]

    def test_records_use_only_those_columns_in_that_order(self, brief):
        for record in rows_to_records(brief):
            assert list(record.keys()) == COLUMNS

    def test_dataframe_columns_match(self, brief):
        assert list(to_dataframe(brief).columns) == COLUMNS

    def test_bookkeeping_fields_do_not_leak_into_the_table(self, brief):
        for record in rows_to_records(brief):
            assert "status" not in record
            assert "element_id" not in record
            assert "verified_on_artwork" not in record


class TestRowSelection:
    def test_rejected_rows_are_excluded(self, brief):
        assert "Rejected thing" not in [r.element for r in brief.rows]
        assert len(brief.rows) == 3

    def test_unreviewed_rows_can_be_included_for_a_draft(self, state):
        state.rows[0].status = "pending"
        assert len(build_brief(state).rows) == 2
        assert len(build_brief(state, include_unreviewed=True).rows) == 3


class TestWording:
    def test_removal_defaults_to_plain_remove(self):
        row = BriefRow(
            element="x", current_value="y", new_value="remove", location="l",
            reason="r", source="s", origin="implied",
        )
        assert wording_for_new_value(row) == "Remove"

    def test_removal_reflow_wording_requires_approval(self):
        row = BriefRow(
            element="x", current_value="y", new_value="Remove", location="l",
            reason="r", source="s", origin="implied",
        )
        assert wording_for_new_value(row, approved_reflow=True) == (
            "Remove (leave no gap; re-flow layout as needed)"
        )

    def test_pending_barcode_gets_the_fixed_instruction(self, brief):
        barcode = next(r for r in brief.rows if r.element == "Barcode")
        assert barcode.new_value == (
            "Leave barcode area empty (clear box, do not place any code); "
            "new code to follow from GS1 team"
        )

    @pytest.mark.parametrize("vague", ["", "TBC", "n/a", "none"])
    def test_vague_values_become_an_explicit_to_be_supplied(self, vague):
        row = BriefRow(
            element="x", current_value="y", new_value=vague, location="l",
            reason="r", source="s", origin="implied",
        )
        assert wording_for_new_value(row) == "to be supplied by product team"

    def test_a_real_value_is_left_alone(self, brief):
        weight = next(r for r in brief.rows if "Net weight" in r.element)
        assert weight.new_value == "600 g"


class TestOpenItems:
    def test_pending_row_appears_with_its_owner(self, brief):
        barcode = next(i for i in brief.open_items if "Barcode" in i.item)
        assert barcode.owner == "GS1 team"

    def test_skipped_question_appears(self, brief):
        assert any("Q1" in item.item for item in brief.open_items)

    def test_open_items_are_deduplicated(self, brief):
        labels = [item.item for item in brief.open_items]
        assert len(labels) == len(set(labels))


class TestHeader:
    def test_header_fields_are_filled(self, brief):
        assert brief.product
        assert brief.pack_size == "600 g"
        assert brief.date
        assert brief.version == "v1"


class TestExports:
    def test_csv_writes_three_files(self, brief, tmp_path):
        path = export_csv(brief, tmp_path / "brief.csv")
        assert path.exists()
        assert (tmp_path / "brief_do_not_change.csv").exists()
        assert (tmp_path / "brief_open_items.csv").exists()

        header = path.read_text(encoding="utf-8").splitlines()[0]
        for column in COLUMNS:
            assert column in header

    def test_json_round_trips(self, brief, tmp_path):
        path = export_json(brief, tmp_path / "brief.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["columns"] == COLUMNS
        assert len(payload["rows"]) == 3
        assert payload["pack_size"] == "600 g"
        assert payload["rows_detail"][0]["element_id"] == "E1"

    def test_docx_is_a_valid_openxml_package(self, brief, tmp_path):
        path = export_docx(brief, tmp_path / "brief.docx")
        assert path.exists() and path.stat().st_size > 0
        with zipfile.ZipFile(path) as archive:
            assert "word/document.xml" in archive.namelist()

    def test_docx_contains_the_brief_content(self, brief, tmp_path):
        from docx import Document

        path = export_docx(brief, tmp_path / "brief.docx")
        document = Document(path)
        text = "\n".join(p.text for p in document.paragraphs)
        tables = " ".join(
            cell.text for table in document.tables for row in table.rows for cell in row.cells
        )
        assert "Artwork Revision Brief" in text
        assert "Do NOT change" in text
        assert "NET WT 480 g" in tables
        assert "Dancing Fish Granola Co." in tables

    def test_pdf_is_a_valid_pdf(self, brief, tmp_path):
        path = export_pdf(brief, tmp_path / "brief.pdf")
        assert path.read_bytes()[:5] == b"%PDF-"

    def test_pdf_is_readable_and_carries_the_header(self, brief, tmp_path):
        import pymupdf

        path = export_pdf(brief, tmp_path / "brief.pdf")
        with pymupdf.open(path) as document:
            text = "".join(page.get_text() for page in document)
        assert "Artwork Revision Brief" in text
        assert "600 g" in text
        assert "Do NOT change" in text

    def test_empty_brief_still_exports(self, tmp_path):
        from src.models import Brief

        empty = Brief(product="x", date="2026-01-01")
        assert export_pdf(empty, tmp_path / "e.pdf").exists()
        assert export_docx(empty, tmp_path / "e.docx").exists()
        assert export_csv(empty, tmp_path / "e.csv").exists()


class TestDataFrames:
    def test_protect_dataframe_shape(self, brief):
        frame = protect_to_dataframe(brief)
        assert list(frame.columns) == ["Element", "Current value", "Location", "Reason to keep"]
        assert len(frame) == 1

    def test_open_items_dataframe_shape(self, brief):
        frame = open_items_to_dataframe(brief)
        assert list(frame.columns) == ["Item", "Detail", "Owner"]


class TestTextRendering:
    def test_format_brief_shows_all_three_sections(self, brief):
        text = normalise(format_brief(brief))
        assert "changes required" in text
        assert "do not change" in text
        assert "open items" in text


class TestReproducibleDate:
    """A committed sample must not embed a value that changes overnight.

    The CI drift check regenerates samples/sample_output/ and fails on any
    difference. With today's date baked into the header, that check failed
    every midnight for no reason at all.
    """

    def test_the_date_defaults_to_today(self, state):
        from datetime import date

        assert build_brief(state).date == date.today().isoformat()

    def test_the_date_can_be_pinned(self, state):
        assert build_brief(state, brief_date="2026-12-02").date == "2026-12-02"

    def test_a_pinned_date_reaches_every_export(self, state, tmp_path):
        import json

        brief = build_brief(state, brief_date="2026-12-02")
        payload = json.loads(
            export_json(brief, tmp_path / "b.json").read_text(encoding="utf-8")
        )
        assert payload["date"] == "2026-12-02"
        assert "2026-12-02" in format_brief(brief)

    def test_the_sample_generator_pins_a_date(self):
        """Guards the fix itself: if the pin is removed, CI breaks nightly."""
        from tools.make_sample_output import SAMPLE_DATE

        assert SAMPLE_DATE
        assert SAMPLE_DATE[:2] == "20"


class TestReproducibleExports:
    """Regenerating an unchanged brief must produce identical bytes.

    reportlab stamps a creation date and a random document id by default, so
    the committed sample PDF changed on every run - showing up as a modified
    file in git and colliding on every pull. The exports run in invariant
    mode instead.

    Only checked within one environment: a different reportlab version may
    lay bytes out differently, which is why CI compares the text formats
    rather than these.
    """

    def test_the_pdf_is_byte_identical_across_runs(self, brief, tmp_path):
        import hashlib

        first = export_pdf(brief, tmp_path / "a.pdf").read_bytes()
        second = export_pdf(brief, tmp_path / "b.pdf").read_bytes()
        assert hashlib.sha256(first).digest() == hashlib.sha256(second).digest()

    def test_the_docx_is_byte_identical_across_runs(self, brief, tmp_path):
        import hashlib

        first = export_docx(brief, tmp_path / "a.docx").read_bytes()
        second = export_docx(brief, tmp_path / "b.docx").read_bytes()
        assert hashlib.sha256(first).digest() == hashlib.sha256(second).digest()

    def test_the_generated_artwork_is_byte_identical_across_runs(self, tmp_path):
        import hashlib

        from tools.make_example_artwork import build

        first = build(tmp_path / "a.pdf").read_bytes()
        second = build(tmp_path / "b.pdf").read_bytes()
        assert hashlib.sha256(first).digest() == hashlib.sha256(second).digest()
