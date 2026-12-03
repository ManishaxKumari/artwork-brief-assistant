"""The session state object that the Q&A loop and the UI both work on.

One mutable object holding everything the run has produced so far: the email,
the artwork, the changes, the inventory, the rows, the questions, the answers
and the audit log. Stage functions stay pure; this is the only thing that
accumulates.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from src.models import (
    Artwork,
    AuditEntry,
    BriefRow,
    ChangeList,
    Inventory,
    PackCheckReport,
    ProtectedElement,
    Question,
)


class SessionState(BaseModel):
    """Everything known about one artwork revision, at one moment in time."""

    email_text: str = ""
    artwork_path: str = ""
    artwork: Artwork | None = None

    changes: ChangeList = Field(default_factory=lambda: ChangeList(changes=[]))
    inventory: Inventory = Field(default_factory=lambda: Inventory(elements=[]))
    rows: list[BriefRow] = Field(default_factory=list)
    unchanged: list[ProtectedElement] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)
    pack_checks: PackCheckReport = Field(default_factory=PackCheckReport)

    product: str = ""
    pack_size: str = ""
    audit: list[AuditEntry] = Field(default_factory=list)

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def row(self, row_id: str) -> BriefRow | None:
        return next((r for r in self.rows if r.id == row_id), None)

    def question(self, question_id: str) -> Question | None:
        return next((q for q in self.questions if q.id == question_id), None)

    def open_questions(self) -> list[Question]:
        return [q for q in self.questions if q.state == "open"]

    def blocking_questions(self) -> list[Question]:
        """Open questions that actually block at least one row."""
        return [q for q in self.open_questions() if q.blocks_rows]

    def pending_rows(self) -> list[BriefRow]:
        return [r for r in self.rows if r.pending_item]

    def unreviewed_rows(self) -> list[BriefRow]:
        return [r for r in self.rows if r.status == "pending"]

    def accepted_rows(self) -> list[BriefRow]:
        """Rows that go into the final brief - rejected ones are excluded."""
        return [r for r in self.rows if r.status in ("accepted", "edited")]

    def rejected_rows(self) -> list[BriefRow]:
        return [r for r in self.rows if r.status == "rejected"]

    def ready_to_finalise(self) -> bool:
        """The Finalise button stays disabled until this is True."""
        return bool(self.rows) and not self.unreviewed_rows()

    # ------------------------------------------------------------------
    # Audit trail
    # ------------------------------------------------------------------

    def log(self, actor: str, action: str, row_id: str = "", detail: str = "") -> None:
        self.audit.append(
            AuditEntry(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                actor=actor,
                action=action,
                row_id=row_id,
                detail=detail,
            )
        )

    # ------------------------------------------------------------------
    # Review actions (used by the Streamlit table)
    # ------------------------------------------------------------------

    def accept_row(self, row_id: str, actor: str = "user") -> None:
        row = self.row(row_id)
        if row is None:
            return
        row.status = "accepted"
        self.log(actor, "accept", row_id)

    def reject_row(self, row_id: str, actor: str = "user", reason: str = "") -> None:
        row = self.row(row_id)
        if row is None:
            return
        row.status = "rejected"
        self.log(actor, "reject", row_id, reason)

    def edit_row(self, row_id: str, field: str, value: str, actor: str = "user") -> None:
        row = self.row(row_id)
        if row is None or not hasattr(row, field):
            return
        before = getattr(row, field)
        if str(before) == str(value):
            return
        setattr(row, field, value)
        row.status = "edited"
        self.log(actor, "edit", row_id, f"{field}: {before!r} -> {value!r}")
