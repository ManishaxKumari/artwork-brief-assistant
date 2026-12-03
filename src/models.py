"""Pydantic schemas shared by every pipeline stage.

These are the contract between stages (see CLAUDE.md: no untyped dicts between
stages). The four core models - Change, Element, BriefRow, Question - come
straight from the build guide section B3; the rest are the containers the
forced tool calls and the UI need.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Stage 0 - ingest
# --------------------------------------------------------------------------


class TextSpan(BaseModel):
    """One run of real (selectable) text extracted from a PDF page.

    Only PDFs with a live text layer give us these. A flat JPG gives none, and
    then our grounding check can only be "the model read it", never "the file
    literally contains it".
    """

    text: str
    bbox: list[float] = Field(
        ..., description="[x0, y0, x1, y1] in PDF points, origin top-left"
    )
    page: int
    bold: bool = Field(False, description="Set in a bold font (used to check allergen emphasis)")


class Page(BaseModel):
    """One rendered artwork page: a PNG plus whatever real text it carried."""

    number: int = Field(..., description="1-based page number")
    png_base64: str = Field(..., description="PNG bytes, base64 encoded, ready for the API")
    width_px: int
    height_px: int
    width_pt: float = Field(0.0, description="Page width in PDF points (0 for raster input)")
    height_pt: float = Field(0.0, description="Page height in PDF points (0 for raster input)")
    spans: list[TextSpan] = Field(
        default_factory=list, description="Empty for flat images (no live text layer)"
    )

    @property
    def has_live_text(self) -> bool:
        return len(self.spans) > 0

    def extracted_text(self) -> str:
        """All live text on the page joined with spaces, for substring checks."""
        return " ".join(s.text for s in self.spans)


class Artwork(BaseModel):
    """The whole uploaded artwork file after ingest."""

    path: str
    file_kind: Literal["pdf", "image"]
    pages: list[Page]

    @property
    def has_live_text(self) -> bool:
        return any(p.has_live_text for p in self.pages)

    def extracted_text(self) -> str:
        return " ".join(p.extracted_text() for p in self.pages)


# --------------------------------------------------------------------------
# Stage 1 - email -> change list
# --------------------------------------------------------------------------


class Change(BaseModel):
    """One atomic change requested by the email."""

    id: str = Field(..., description='Stable id, e.g. "C1"')
    summary: str = Field(..., description='e.g. "Net weight 480 g -> 600 g"')
    target: str = Field(..., description='What is being changed, e.g. "net weight"')
    action: Literal["replace", "remove", "add", "leave_empty"]
    new_value: str | None = Field(
        None, description="Exactly as written in the email, or null if the email gives no value"
    )
    source_quote: str = Field(..., description="Verbatim fragment copied from the email")
    status: Literal["ready", "pending"] = Field(
        "ready", description='"pending" when the email says the value arrives later (barcode)'
    )
    quote_verified: bool = Field(
        False, description="Set by our own post-check, not by the model"
    )


class ChangeList(BaseModel):
    """Tool-call wrapper for stage 1."""

    changes: list[Change]
    grouping_note: str = Field(
        "",
        description=(
            "How the model grouped the atomic changes against the task statement's "
            "'three changes', plus any ambiguity it noticed."
        ),
    )


# --------------------------------------------------------------------------
# Stage 2 - artwork inventory
# --------------------------------------------------------------------------

ElementKind = Literal[
    "text",
    "ingredient",
    "nutrition",
    "claim",
    "logo",
    "barcode",
    "image",
    "weight",
    "marketing",
    "legal",
    "other",
]


class Element(BaseModel):
    """One thing printed on the pack."""

    id: str = Field(..., description='Stable id, e.g. "E7"')
    kind: ElementKind
    current_value: str = Field(..., description="Exactly what is printed; 'unreadable' if illegible")
    location: str = Field(..., description='e.g. "Front panel, top-right"')
    panel: str = Field(
        "unknown", description="front | back | left side | right side | top | bottom | unknown"
    )
    region: str = Field("unknown", description="top-left | centre | bottom-right | ...")
    page: int = Field(1, description="Artwork page this element was found on")
    bbox: list[float] | None = Field(
        None, description="[x0, y0, x1, y1] from PDF text extraction when available"
    )
    grounded: bool = Field(
        False, description="True when current_value was matched in the PDF's live text"
    )
    note: str = Field("", description="Why it matters, or what is uncertain about it")


class Inventory(BaseModel):
    """Tool-call wrapper for stage 2."""

    elements: list[Element]
    unreadable_count: int = 0

    def by_id(self, element_id: str) -> Element | None:
        return next((e for e in self.elements if e.id == element_id), None)


# --------------------------------------------------------------------------
# Stage 3 / 6 - brief rows
# --------------------------------------------------------------------------


class BriefRow(BaseModel):
    """One line of the revision brief handed to the design agency."""

    element: str
    current_value: str
    new_value: str
    location: str
    reason: str
    source: str = Field(
        ...,
        description="'Email: \"<quote>\"' or 'User answer: Q2' or 'Implied by row R1'",
    )
    origin: Literal["email", "implied"]
    needs_confirmation: bool = False

    # Bookkeeping that never appears in the six exported columns.
    id: str = Field("", description='Stable row id, e.g. "R1"')
    element_id: str = Field("", description="Inventory element this row points at")
    change_id: str = Field("", description="Change that caused this row")
    page: int = 1
    panel: str = "unknown"
    region: str = "unknown"
    verified_on_artwork: bool = Field(
        False, description="current_value was found in the artwork's live text"
    )
    status: Literal["pending", "accepted", "edited", "rejected"] = "pending"
    pending_item: bool = Field(
        False, description="True for rows waiting on an external party (barcode from GS1)"
    )


class ProtectedElement(BaseModel):
    """An element the designer must NOT touch."""

    element: str
    current_value: str
    location: str
    reason: str
    element_id: str = ""


class ImpactResult(BaseModel):
    """Tool-call wrapper for stage 3."""

    rows: list[BriefRow]
    unchanged: list[ProtectedElement]
    candidate_questions: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Stage 4 - conflicts and gaps
# --------------------------------------------------------------------------


class Question(BaseModel):
    """A follow-up question for the brand manager."""

    id: str = Field(..., description='e.g. "Q1"')
    text: str = Field(..., description="Answerable in one line by a non-technical person")
    why_it_matters: str
    blocks_rows: list[str] = Field(default_factory=list, description="Row ids this question blocks")
    kind: Literal["conflict", "missing"]
    suggested_answers: list[str] = Field(
        default_factory=list, description="2-3 options where sensible"
    )
    evidence: str = Field(
        "", description="The exact email line and/or artwork value the question is about"
    )

    # Filled in during the Q&A loop.
    answer: str | None = None
    state: Literal["open", "answered", "skipped", "later"] = "open"


class QuestionList(BaseModel):
    """Tool-call wrapper for stage 4."""

    questions: list[Question]


# --------------------------------------------------------------------------
# Stage 5 - applying an answer
# --------------------------------------------------------------------------


class RowUpdate(BaseModel):
    """How one row changes because of a user answer."""

    row_id: str
    new_value: str | None = None
    reason: str | None = None
    needs_confirmation: bool | None = None
    drop_row: bool = Field(False, description="The answer says this row should not exist")


class AnswerResult(BaseModel):
    """Tool-call wrapper for stage 5."""

    row_updates: list[RowUpdate] = Field(default_factory=list)
    new_questions: list[Question] = Field(default_factory=list)
    contradicts_email: bool = Field(
        False, description="True when the answer disagrees with an email quote"
    )
    contradiction_note: str = ""


# --------------------------------------------------------------------------
# Stage 6 - the finished brief
# --------------------------------------------------------------------------


class OpenItem(BaseModel):
    """Something still unresolved when the brief is finalised."""

    item: str
    detail: str
    owner: str = "Product team"


class Brief(BaseModel):
    """The deliverable."""

    product: str = ""
    pack_size: str = ""
    date: str = ""
    version: str = "v1"
    rows: list[BriefRow] = Field(default_factory=list)
    do_not_change: list[ProtectedElement] = Field(default_factory=list)
    open_items: list[OpenItem] = Field(default_factory=list)
    grouping_note: str = ""

    # The six required columns, in the required order. Never rename or reorder.
    COLUMNS: list[str] = Field(
        default_factory=lambda: [
            "Element",
            "Current value on artwork",
            "New value",
            "Location on artwork",
            "Reason for change",
            "Source (email line or user answer)",
        ]
    )


# --------------------------------------------------------------------------
# Pack checks - arithmetic and consistency checks on the printed text
# --------------------------------------------------------------------------


class PackFinding(BaseModel):
    """One thing on the pack that does not add up. Never a suggested new value."""

    check: str = Field(..., description='Which check found it, e.g. "barcode"')
    title: str = Field(..., description='Short headline, e.g. "Barcode check digit is wrong"')
    detail: str = Field(..., description="One or two plain sentences, with the numbers that prove it")
    page: int = 1
    bbox: list[float] | None = Field(None, description="Where on the page, when known")


class PackCheckReport(BaseModel):
    """What the pack checks looked at and what they found. Built without any model call."""

    checks_run: list[str] = Field(default_factory=list, description="Names of the checks that ran")
    findings: list[PackFinding] = Field(default_factory=list)
    notes: list[str] = Field(
        default_factory=list, description="Why a check could not run, e.g. no text layer"
    )


# --------------------------------------------------------------------------
# Stage 8 - checking the agency's revised artwork against the brief
# --------------------------------------------------------------------------


class TextHit(BaseModel):
    """One place a piece of text was found in an artwork's live text layer."""

    page: int
    bbox: list[float] = Field(..., description="[x0, y0, x1, y1] in PDF points, origin top-left")


RowVerdict = Literal[
    "done",          # new value printed, old value gone
    "missed",        # old value still printed, change not made
    "partly_done",   # new value printed, but the old value is still printed too
    "not_found",     # neither old nor new value printed - check by eye
    "waiting",       # the brief has no value yet ('to be supplied'), nothing to check
    "check_by_eye",  # text matching cannot judge this row (picture, or no text layer)
]

ProtectVerdict = Literal["unchanged", "changed", "check_by_eye"]


class RowCheck(BaseModel):
    """The verdict for one brief row against the revised artwork."""

    row_id: str
    element: str
    current_value: str = Field(..., description="The value on the original artwork")
    new_value: str = Field(..., description="What the brief asked for")
    verdict: RowVerdict
    evidence: str = Field(..., description="One plain sentence saying why")
    old_value_hits: list[TextHit] = Field(
        default_factory=list, description="Where the old value is still printed in the revision"
    )
    new_value_hits: list[TextHit] = Field(
        default_factory=list, description="Where the new value is printed in the revision"
    )
    approximate: bool = Field(
        False, description="True when the new value only matched loosely, not word for word"
    )
    moved: bool = Field(
        False, description="True when the new value is printed, but not where the old value was"
    )


class ProtectCheck(BaseModel):
    """The verdict for one 'Do not change' item against the revised artwork."""

    element: str
    current_value: str
    verdict: ProtectVerdict
    evidence: str
    element_id: str = ""


class UnrequestedChange(BaseModel):
    """Text that was added or removed in the revision although no brief row asked for it."""

    kind: Literal["added", "removed"]
    text: str = Field(..., description="The words added or removed, as printed")
    context: str = Field("", description="The change with a few words either side, for reading")
    page: int = 1
    bbox: list[float] | None = Field(
        None, description="Where: on the revision for added text, on the original for removed text"
    )


class PictureChange(BaseModel):
    """An area outside all text where the revised page's pixels differ from the original's."""

    page: int
    bbox: list[float] = Field(..., description="[x0, y0, x1, y1] in PDF points, origin top-left")


class RevisionCheckReport(BaseModel):
    """Everything the revision check found. Built without any model call."""

    revised_path: str = ""
    revised_has_live_text: bool = True
    rows: list[RowCheck] = Field(default_factory=list)
    protected: list[ProtectCheck] = Field(default_factory=list)
    pack_checks: PackCheckReport = Field(
        default_factory=PackCheckReport, description="The pack checks, run on the revision"
    )
    unrequested: list[UnrequestedChange] = Field(
        default_factory=list, description="Text changes that no brief row explains"
    )
    pictures_compared: bool = Field(
        False, description="False when the two artworks could not be compared pixel by pixel"
    )
    picture_changes: list[PictureChange] = Field(
        default_factory=list, description="Areas outside the text whose pixels changed"
    )

    def counts(self) -> dict[str, int]:
        """How many rows and protected items got each verdict, for the summary line."""
        out: dict[str, int] = {}
        for check in [*self.rows, *self.protected]:
            out[check.verdict] = out.get(check.verdict, 0) + 1
        return out

    def problems(self) -> list[RowCheck | ProtectCheck]:
        """Everything the user must look at: misses, partial changes, unwanted changes."""
        bad = {"missed", "partly_done", "changed"}
        return [c for c in [*self.rows, *self.protected] if c.verdict in bad]


class RoundComparison(BaseModel):
    """What changed between two rounds of the agency's revisions."""

    fixed: list[str] = Field(default_factory=list, description="Needed attention last round, fine now")
    still_open: list[str] = Field(default_factory=list, description="Needed attention in both rounds")
    new_problems: list[str] = Field(default_factory=list, description="Fine last round, wrong now")


# --------------------------------------------------------------------------
# Audit trail
# --------------------------------------------------------------------------


class AuditEntry(BaseModel):
    """Who did what to which row, and when (rejected rows are kept here)."""

    timestamp: str
    actor: str
    action: str
    row_id: str
    detail: str = ""
