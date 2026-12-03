"""Phase 7 - build the brief and export it for the design agency.

Three parts, as the problem statement requires:

  1. the main table, with EXACTLY six columns in a fixed order
  2. a SEPARATE "Do not change" list
  3. an "Open items" list for anything pending or unanswered

Exports: CSV, JSON, DOCX and PDF. The PDF/DOCX carry a header with product,
pack size, date and version, because that is what a designer files against a
job number.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import SETTINGS
from src.models import Brief, BriefRow, OpenItem, ProtectedElement
from src.normalise import normalise, strip_for_display
from src.state import SessionState

# The six required columns. Never rename, never reorder.
COLUMNS = [
    "Element",
    "Current value on artwork",
    "New value",
    "Location on artwork",
    "Reason for change",
    "Source (email line or user answer)",
]

BARCODE_NEW_VALUE = (
    "Leave barcode area empty (clear box, do not place any code); "
    "new code to follow from GS1 team"
)


# --------------------------------------------------------------------------
# Wording rules
# --------------------------------------------------------------------------


def wording_for_new_value(row: BriefRow, *, approved_reflow: bool = False) -> str:
    """Apply the guide's wording rules to one row's New value.

    * a removal is "Remove", and only becomes the longer re-flow wording if the
      user explicitly approved that phrasing
    * the pending barcode gets its fixed, unambiguous instruction
    * nothing vague: an empty new value becomes an explicit 'to be supplied'
    """
    value = strip_for_display(row.new_value)
    normalised = normalise(value)

    if row.pending_item or "barcode" in normalise(row.element):
        if row.pending_item:
            return BARCODE_NEW_VALUE

    if normalised in ("", "none", "null", "n/a", "tbc", "tbd"):
        return "to be supplied by product team"

    if normalised in ("remove", "removed", "delete", "deleted", "remove it"):
        return (
            "Remove (leave no gap; re-flow layout as needed)"
            if approved_reflow
            else "Remove"
        )

    return value


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------


def build_brief(
    state: SessionState,
    *,
    version: str = "v1",
    approved_reflow: bool = False,
    include_unreviewed: bool = False,
    brief_date: str | None = None,
) -> Brief:
    """Turn the reviewed state into the deliverable.

    Rejected rows are excluded (they survive in `state.audit`). By default
    unreviewed rows are excluded too - the UI will not let you finalise with
    any left, but a CLI run can pass `include_unreviewed=True` to see a draft.

    `brief_date` pins the date in the header. A real brief wants today's, but
    anything that has to be byte-reproducible - the committed sample output,
    and the CI check that it has not drifted - must not embed a value that
    changes overnight.
    """
    if include_unreviewed:
        rows = [r for r in state.rows if r.status != "rejected"]
    else:
        rows = state.accepted_rows()

    final_rows: list[BriefRow] = []
    for row in rows:
        copy = row.model_copy(deep=True)
        copy.new_value = wording_for_new_value(copy, approved_reflow=approved_reflow)
        final_rows.append(copy)

    return Brief(
        product=state.product or "Dancing Fish Granola Co. - Berry Crunch",
        pack_size=state.pack_size or _infer_pack_size(state),
        date=brief_date or date.today().isoformat(),
        version=version,
        rows=final_rows,
        do_not_change=list(state.unchanged),
        open_items=collect_open_items(state),
        grouping_note=state.changes.grouping_note,
    )


def _infer_pack_size(state: SessionState) -> str:
    """Report the new pack size from the weight change, if there is one."""
    for change in state.changes.changes:
        if "weight" in normalise(change.target) and change.new_value:
            return change.new_value
    return ""


def collect_open_items(state: SessionState) -> list[OpenItem]:
    """Everything still unresolved: pending rows, skipped and deferred questions.

    A row waiting on an answer and the question asking for it are the SAME open
    item. Listing both doubles the length of the list and makes it look as if
    there is twice as much outstanding, so a row covered by an unresolved
    question is reported once, through the question.
    """
    items: list[OpenItem] = []

    unresolved_questions = [
        q for q in state.questions if q.state in ("skipped", "later", "open")
    ]
    rows_covered_by_a_question = {
        row_id for question in unresolved_questions for row_id in question.blocks_rows
    }

    for row in state.rows:
        if row.status == "rejected":
            continue
        if row.pending_item:
            # A pending row is always listed: it is waiting on an outside party,
            # not on an answer anyone here could give.
            items.append(
                OpenItem(
                    item=f"{row.element} ({row.id})",
                    detail=(
                        "Area to be left empty on this revision; new value awaited "
                        "from an external party before the next artwork round."
                    ),
                    owner="GS1 team" if "barcode" in normalise(row.element) else "Product team",
                )
            )
        elif row.needs_confirmation or "supplied" in normalise(row.new_value):
            if row.id in rows_covered_by_a_question:
                continue  # Reported through the question that blocks it.
            items.append(
                OpenItem(
                    item=f"{row.element} ({row.id})",
                    detail=f"New value not yet supplied. Current pack reads: {row.current_value}",
                    owner="Product team",
                )
            )

    for question in unresolved_questions:
        blocked = ", ".join(question.blocks_rows)
        items.append(
            OpenItem(
                item=f"Unanswered question {question.id}",
                detail=(
                    f"{question.text}"
                    + (f" (blocks rows: {blocked})" if blocked else "")
                ),
                owner="Product team",
            )
        )

    # Pack checks: something printed on the pack does not add up. Reported,
    # never fixed - the assistant does not invent the corrected value.
    # Numbered, because the de-duplication below keys on the label and two
    # findings can share a title (two wrong barcodes are two problems).
    for number, finding in enumerate(state.pack_checks.findings, start=1):
        items.append(
            OpenItem(
                item=f"Pack check {number}: {finding.title}",
                detail=finding.detail,
                owner="GS1 team" if finding.check == "barcode" else "Product team",
            )
        )

    # De-duplicate on the item label, keeping the first (richer) detail.
    seen: set[str] = set()
    unique: list[OpenItem] = []
    for item in items:
        if item.item in seen:
            continue
        seen.add(item.item)
        unique.append(item)
    return unique


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def rows_to_records(brief: Brief) -> list[dict[str, str]]:
    """The six columns, in order, as plain dicts."""
    return [
        {
            COLUMNS[0]: strip_for_display(row.element),
            COLUMNS[1]: strip_for_display(row.current_value),
            COLUMNS[2]: strip_for_display(row.new_value),
            COLUMNS[3]: strip_for_display(row.location),
            COLUMNS[4]: strip_for_display(row.reason),
            COLUMNS[5]: strip_for_display(row.source),
        }
        for row in brief.rows
    ]


def to_dataframe(brief: Brief) -> pd.DataFrame:
    return pd.DataFrame(rows_to_records(brief), columns=COLUMNS)


def protect_to_dataframe(brief: Brief) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Element": strip_for_display(p.element),
                "Current value": strip_for_display(p.current_value),
                "Location": strip_for_display(p.location),
                "Reason to keep": strip_for_display(p.reason),
            }
            for p in brief.do_not_change
        ],
        columns=["Element", "Current value", "Location", "Reason to keep"],
    )


def open_items_to_dataframe(brief: Brief) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Item": o.item, "Detail": o.detail, "Owner": o.owner} for o in brief.open_items],
        columns=["Item", "Detail", "Owner"],
    )


# --------------------------------------------------------------------------
# Exports
# --------------------------------------------------------------------------


def _out_dir() -> Path:
    path = SETTINGS.repo_root / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def export_csv(brief: Brief, path: str | Path | None = None) -> Path:
    """Main table as CSV. The two lists get their own files beside it."""
    path = Path(path) if path else _out_dir() / "revision_brief.csv"
    to_dataframe(brief).to_csv(path, index=False)
    protect_to_dataframe(brief).to_csv(
        path.with_name(path.stem + "_do_not_change.csv"), index=False
    )
    open_items_to_dataframe(brief).to_csv(
        path.with_name(path.stem + "_open_items.csv"), index=False
    )
    return path


def export_json(brief: Brief, path: str | Path | None = None) -> Path:
    """Everything, including the bookkeeping fields, for machine use."""
    path = Path(path) if path else _out_dir() / "revision_brief.json"
    payload: dict[str, Any] = {
        "product": brief.product,
        "pack_size": brief.pack_size,
        "date": brief.date,
        "version": brief.version,
        "columns": COLUMNS,
        "grouping_note": brief.grouping_note,
        "rows": rows_to_records(brief),
        "rows_detail": [row.model_dump() for row in brief.rows],
        "do_not_change": [p.model_dump() for p in brief.do_not_change],
        "open_items": [o.model_dump() for o in brief.open_items],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_json(path: str | Path) -> Brief:
    """Read a brief back from the JSON that `export_json` wrote.

    Uses `rows_detail` (the full rows, with ids and statuses), not `rows`
    (the six display columns only). Used by the revision check, which runs
    later and often on another day than the brief was made.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Brief(
        product=data.get("product", ""),
        pack_size=data.get("pack_size", ""),
        date=data.get("date", ""),
        version=data.get("version", "v1"),
        rows=[BriefRow.model_validate(r) for r in data.get("rows_detail", [])],
        do_not_change=[ProtectedElement.model_validate(p) for p in data.get("do_not_change", [])],
        open_items=[OpenItem.model_validate(o) for o in data.get("open_items", [])],
        grouping_note=data.get("grouping_note", ""),
    )


def export_docx(brief: Brief, path: str | Path | None = None) -> Path:
    """A Word brief the agency can mark up."""
    from docx import Document
    from docx.shared import Pt

    path = Path(path) if path else _out_dir() / "revision_brief.docx"
    document = Document()

    document.add_heading("Artwork Revision Brief", level=0)
    meta = document.add_paragraph()
    meta.add_run("Product: ").bold = True
    meta.add_run(f"{brief.product}\n")
    meta.add_run("Pack size: ").bold = True
    meta.add_run(f"{brief.pack_size or 'see rows'}\n")
    meta.add_run("Date: ").bold = True
    meta.add_run(f"{brief.date}\n")
    meta.add_run("Version: ").bold = True
    meta.add_run(brief.version)

    document.add_heading("1. Changes required", level=1)
    if brief.rows:
        table = document.add_table(rows=1, cols=len(COLUMNS))
        table.style = "Table Grid"
        for index, name in enumerate(COLUMNS):
            cell = table.rows[0].cells[index]
            cell.text = name
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.bold = True
                    run.font.size = Pt(9)
        for record in rows_to_records(brief):
            cells = table.add_row().cells
            for index, name in enumerate(COLUMNS):
                cells[index].text = record[name]
                for paragraph in cells[index].paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(9)
    else:
        document.add_paragraph("No changes approved.")

    document.add_heading("2. Do NOT change", level=1)
    document.add_paragraph(
        "Leave the following exactly as they are on the current artwork."
    )
    if brief.do_not_change:
        table = document.add_table(rows=1, cols=4)
        table.style = "Table Grid"
        for index, name in enumerate(["Element", "Current value", "Location", "Reason to keep"]):
            table.rows[0].cells[index].text = name
            for paragraph in table.rows[0].cells[index].paragraphs:
                for run in paragraph.runs:
                    run.bold = True
                    run.font.size = Pt(9)
        for item in brief.do_not_change:
            cells = table.add_row().cells
            cells[0].text = strip_for_display(item.element)
            cells[1].text = strip_for_display(item.current_value)
            cells[2].text = strip_for_display(item.location)
            cells[3].text = strip_for_display(item.reason)
            for cell in cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(9)
    else:
        document.add_paragraph("(none recorded)")

    document.add_heading("3. Open items", level=1)
    if brief.open_items:
        for item in brief.open_items:
            document.add_paragraph(
                f"{item.item} - {item.detail} (owner: {item.owner})", style="List Bullet"
            )
    else:
        document.add_paragraph("None - every row is resolved.")

    if brief.grouping_note:
        document.add_heading("4. How the changes were grouped", level=1)
        document.add_paragraph(brief.grouping_note)

    document.save(path)
    return path


def export_pdf(brief: Brief, path: str | Path | None = None) -> Path:
    """A clean PDF brief, landscape so the six columns fit."""
    from reportlab import rl_config
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    path = Path(path) if path else _out_dir() / "revision_brief.pdf"

    # Byte-for-byte reproducible output. By default reportlab stamps a creation
    # date and a random document id, so regenerating an unchanged brief
    # produces a different file every time - which makes the committed sample
    # churn in git and collide on every pull.
    rl_config.invariant = 1

    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle(
        "cell", parent=styles["BodyText"], fontSize=7.5, leading=9.5, spaceAfter=0
    )
    head_style = ParagraphStyle(
        "head", parent=cell_style, fontName="Helvetica-Bold", textColor=colors.white
    )

    document = SimpleDocTemplate(
        str(path),
        pagesize=landscape(A4),
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="Artwork Revision Brief",
        invariant=1,
    )

    story: list[Any] = [
        Paragraph("Artwork Revision Brief", styles["Title"]),
        Paragraph(
            f"<b>Product:</b> {brief.product} &nbsp;&nbsp; "
            f"<b>Pack size:</b> {brief.pack_size or 'see rows'} &nbsp;&nbsp; "
            f"<b>Date:</b> {brief.date} &nbsp;&nbsp; "
            f"<b>Version:</b> {brief.version}",
            styles["BodyText"],
        ),
        Spacer(1, 6 * mm),
        Paragraph("1. Changes required", styles["Heading2"]),
    ]

    def table(data: list[list[Any]], widths: list[float]) -> Table:
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        return t

    usable = landscape(A4)[0] - 24 * mm
    if brief.rows:
        data = [[Paragraph(name, head_style) for name in COLUMNS]]
        for record in rows_to_records(brief):
            data.append([Paragraph(record[name], cell_style) for name in COLUMNS])
        weights = [0.15, 0.19, 0.19, 0.15, 0.16, 0.16]
        story.append(table(data, [usable * w for w in weights]))
    else:
        story.append(Paragraph("No changes approved.", styles["BodyText"]))

    story += [PageBreak(), Paragraph("2. Do NOT change", styles["Heading2"])]
    story.append(
        Paragraph(
            "Leave the following exactly as they are on the current artwork.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 3 * mm))
    if brief.do_not_change:
        headers = ["Element", "Current value", "Location", "Reason to keep"]
        data = [[Paragraph(h, head_style) for h in headers]]
        for item in brief.do_not_change:
            data.append(
                [
                    Paragraph(strip_for_display(item.element), cell_style),
                    Paragraph(strip_for_display(item.current_value), cell_style),
                    Paragraph(strip_for_display(item.location), cell_style),
                    Paragraph(strip_for_display(item.reason), cell_style),
                ]
            )
        story.append(table(data, [usable * w for w in (0.22, 0.3, 0.2, 0.28)]))
    else:
        story.append(Paragraph("(none recorded)", styles["BodyText"]))

    story += [Spacer(1, 8 * mm), Paragraph("3. Open items", styles["Heading2"])]
    if brief.open_items:
        for item in brief.open_items:
            story.append(
                Paragraph(
                    f"&bull; <b>{item.item}</b> - {item.detail} "
                    f"<i>(owner: {item.owner})</i>",
                    cell_style,
                )
            )
            story.append(Spacer(1, 1.5 * mm))
    else:
        story.append(Paragraph("None - every row is resolved.", styles["BodyText"]))

    if brief.grouping_note:
        story += [
            Spacer(1, 8 * mm),
            Paragraph("4. How the changes were grouped", styles["Heading2"]),
            Paragraph(brief.grouping_note, cell_style),
        ]

    document.build(story)
    return path


def export_all(brief: Brief, stem: str = "revision_brief") -> dict[str, Path]:
    """Write every format and return the paths."""
    out = _out_dir()
    return {
        "csv": export_csv(brief, out / f"{stem}.csv"),
        "json": export_json(brief, out / f"{stem}.json"),
        "docx": export_docx(brief, out / f"{stem}.docx"),
        "pdf": export_pdf(brief, out / f"{stem}.pdf"),
    }


def format_brief(brief: Brief) -> str:
    """Plain-text rendering for the CLI and the P7.1 check."""
    lines = [
        "ARTWORK REVISION BRIEF",
        f"Product: {brief.product}   Pack size: {brief.pack_size or '-'}   "
        f"Date: {brief.date}   Version: {brief.version}",
        "",
        f"1. CHANGES REQUIRED ({len(brief.rows)} rows)",
        "",
    ]
    for index, record in enumerate(rows_to_records(brief), start=1):
        lines.append(f"  Row {index}")
        for name in COLUMNS:
            lines.append(f"    {name:<36}: {record[name]}")
        lines.append("")
    lines += [f"2. DO NOT CHANGE ({len(brief.do_not_change)} items)", ""]
    for item in brief.do_not_change:
        lines.append(f"  - {item.element} | {item.location} | {item.reason}")
    lines += ["", f"3. OPEN ITEMS ({len(brief.open_items)})", ""]
    for item in brief.open_items:
        lines.append(f"  - {item.item}: {item.detail} (owner: {item.owner})")
    if brief.grouping_note:
        lines += ["", "4. GROUPING NOTE", f"  {brief.grouping_note}"]
    return "\n".join(lines)
