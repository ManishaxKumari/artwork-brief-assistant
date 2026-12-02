"""Phase 4 - impact analysis: direct rows, implied rows, and the protect list.

This is where the assistant earns its keep. It maps each requested change onto
real elements of the artwork, then applies the packaging dependency checklist
in `src/knowledge/dependencies.md` to find the changes the email never
mentioned - but only for elements that are genuinely on the pack.

Two enforcement passes run in Python after the model answers, because these
rules are too important to leave to a prompt:

  * `enforce_existence` drops any implied row pointing at an element that is
    not in the inventory (guide: "Invented implied rows - require the element
    in the inventory; drop rows without it")
  * `enforce_sources` drops any row with no source at all (CLAUDE.md: "No
    source, no row")
"""

from __future__ import annotations

from pathlib import Path

from src.llm import forced_tool_call
from src.models import (
    BriefRow,
    ChangeList,
    Element,
    ImpactResult,
    Inventory,
    ProtectedElement,
)
from src.normalise import grams_to_oz, normalise, parse_weight_grams, strip_for_display

_KNOWLEDGE_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "dependencies.md"

SYSTEM_TEMPLATE = """\
You are a packaging artwork expert preparing a revision brief for a design
agency. You are given (a) the atomic changes a product team requested by email
and (b) a full inventory of what is currently printed on the pack.

Produce three things.

## 1. `rows` - the brief rows

One row per element that must change.

* `origin="email"` for a change the email asked for directly.
* `origin="implied"` for a knock-on change the email never mentioned.

For every row:

* `element` - the element's name in a designer's words.
* `element_id` - the inventory id (E3, E7 ...). REQUIRED. Every row must point
  at an element that exists in the inventory you were given.
* `change_id` - the change that caused it (C1, C2 ...).
* `current_value` - copied EXACTLY from that inventory element. Never retype
  it from memory, never tidy it.
* `new_value` - the exact final text the designer should set. Not an
  instruction like "update the weight" - the literal new text, e.g. "600 g".
  For a removal write "Remove". For the barcode write
  "Leave barcode area empty (clear box, do not place any code); new code to
  follow from GS1 team".
* `location` - copied from the inventory element.
* `reason` - one sentence a brand manager would accept.
* `source` - REQUIRED:
    - email row    -> `Email: "<the change's exact source_quote>"`
    - implied row  -> `Implied by row R<n>` or `Implied by change C<n>`
* `needs_confirmation` - true when you could not determine the new value with
  certainty.

### The rule that matters most

An implied row may ONLY be created if the element is in the inventory. If the
checklist says to look for "servings per pack" and no such element exists, then
the pack does not print it and there is NO row - do not create one "just in
case", and do not invent the element. If you suspect it exists but cannot see
it, put it in `candidate_questions` instead.

### Never invent a value

Do not calculate or guess nutrition numbers, sugar values, percentages, claim
wording or barcode digits. The ONE exception is a printed unit equivalent,
which is pure arithmetic (600 g is about 21.2 oz). Everything else you cannot
derive with certainty: set `needs_confirmation=true`, write
"to be supplied by product team" as the new value, and add a candidate
question.

### Ingredient order

Changing an ingredient can change its position in the declaration, because
ingredients are listed in descending order by weight. Never re-order the list
yourself. Give the row for the entry itself and add a candidate question about
the new declared order.

## 2. `unchanged` - the do-not-change list

Every inventory element that is NOT in `rows` and is NOT the subject of a
candidate question goes here, each with a short reason to keep it ("brand
asset", "not affected by this change", "legally required"). This is the list
that stops a designer tidying up something nobody asked them to touch.
Between `rows`, `unchanged` and `candidate_questions`, every element in the
inventory must appear exactly once.

## 3. `candidate_questions`

Short plain-language questions for anything that blocks a correct row. Do not
include the barcode here - a value that is simply not available yet is a
pending row, not a question.

---

# Packaging dependency checklist

{knowledge}
"""


def load_knowledge() -> str:
    """Read the dependency checklist that is injected into the prompt."""
    return _KNOWLEDGE_PATH.read_text(encoding="utf-8")


def _format_changes(changes: ChangeList) -> str:
    lines = []
    for change in changes.changes:
        lines.append(
            f"- {change.id} | target={change.target} | action={change.action} | "
            f"status={change.status}\n"
            f"    summary   : {change.summary}\n"
            f"    new_value : {change.new_value if change.new_value is not None else 'null'}\n"
            f"    quote     : \"{change.source_quote}\""
        )
    note = f"\nGrouping note from the email stage: {changes.grouping_note}" if changes.grouping_note else ""
    return "\n".join(lines) + note


def _format_inventory(inventory: Inventory) -> str:
    lines = []
    for element in inventory.elements:
        grounded = "grounded" if element.grounded else "not-verified"
        lines.append(
            f"- {element.id} | kind={element.kind} | panel={element.panel} | "
            f"region={element.region} | page={element.page} | {grounded}\n"
            f"    current_value : {element.current_value}\n"
            f"    location      : {element.location}"
            + (f"\n    note          : {element.note}" if element.note else "")
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The stage
# --------------------------------------------------------------------------


def analyse(changes: ChangeList, inventory: Inventory) -> ImpactResult:
    """Stage 3: changes + inventory -> rows, protect list, candidate questions."""
    system = SYSTEM_TEMPLATE.format(knowledge=load_knowledge())
    content = (
        f"<requested_changes>\n{_format_changes(changes)}\n</requested_changes>\n\n"
        f"<artwork_inventory>\n{_format_inventory(inventory)}\n</artwork_inventory>"
    )

    result = forced_tool_call(
        system=system,
        content=content,
        schema_model=ImpactResult,
        tool_name="report_impact",
        tool_description="Report brief rows, the do-not-change list and candidate questions",
        max_tokens=12000,
    )

    result = enforce_existence(result, inventory)
    result = enforce_sources(result, changes)
    result = derive_unit_equivalents(result, changes, inventory)
    result = mark_pending(result, changes)
    result = ground_rows(result, inventory)
    result = assign_row_ids(result)
    result = sort_rows(result, inventory)
    result = repoint_protected(result, inventory)
    result = drop_protected_that_changed(result)
    result = fill_protect_list(result, inventory)
    return result


# --------------------------------------------------------------------------
# Enforcement passes (Python, not prompt)
# --------------------------------------------------------------------------


def enforce_existence(result: ImpactResult, inventory: Inventory) -> ImpactResult:
    """Drop rows whose element is not in the inventory - i.e. not on the pack.

    An email-origin row is kept only if we can tie it to a real element too;
    otherwise the email is asking to change something that is not printed,
    which stage 4 turns into a conflict question.
    """
    by_id = {e.id: e for e in inventory.elements}
    by_value = {normalise(e.current_value): e for e in inventory.elements}

    kept: list[BriefRow] = []
    for row in result.rows:
        named = by_id.get(row.element_id)

        # The id exists AND its printed value matches the row - the normal case.
        if named is not None and normalise(named.current_value) == normalise(row.current_value):
            kept.append(row)
            continue

        # The row names an element whose printed value is something else. Never
        # trust the id over the value: `ground_rows` would otherwise overwrite
        # `current_value` with the wrong element's text and the brief would tell
        # the designer to edit the wrong thing. Re-point by value instead.
        match = by_value.get(normalise(row.current_value))
        if match is not None:
            row.element_id = match.id
            kept.append(row)
            continue

        # The id exists but the value matches nothing on the pack: keep the row
        # only if the model at least named a real element, and flag it.
        if named is not None:
            row.needs_confirmation = True
            row.verified_on_artwork = False
            kept.append(row)
            continue
        if row.origin == "implied":
            # Hallucinated implied row - drop it and ask instead.
            result.candidate_questions.append(
                f"Does the pack print \"{row.element}\"? The analysis expected it "
                f"(because of {row.change_id or 'a requested change'}) but it is not "
                f"in the artwork inventory."
            )
            continue
        # An email row with no matching element: keep it, flagged for stage 4.
        row.needs_confirmation = True
        row.verified_on_artwork = False
        kept.append(row)

    result.rows = kept
    return result


def enforce_sources(result: ImpactResult, changes: ChangeList) -> ImpactResult:
    """No source, no row. Repair what we safely can, drop the rest."""
    quotes = {c.id: c.source_quote for c in changes.changes}
    kept: list[BriefRow] = []

    for row in result.rows:
        if row.source and row.source.strip():
            kept.append(row)
            continue
        if row.origin == "email" and row.change_id in quotes:
            row.source = f'Email: "{quotes[row.change_id]}"'
            kept.append(row)
        elif row.origin == "implied" and row.change_id:
            row.source = f"Implied by change {row.change_id}"
            kept.append(row)
        # else: no provable source -> dropped.

    result.rows = kept
    return result


def derive_unit_equivalents(
    result: ImpactResult, changes: ChangeList, inventory: Inventory
) -> ImpactResult:
    """Fill in a printed ounce equivalent, the one safe arithmetic derivation.

    Only touches rows whose current value really is an oz figure on the pack
    and where the email gave a new gram weight.
    """
    new_grams = None
    for change in changes.changes:
        if "weight" in normalise(change.target) and change.new_value:
            new_grams = parse_weight_grams(change.new_value)
            if new_grams:
                break
    if not new_grams:
        return result

    for row in result.rows:
        current = normalise(row.current_value)
        is_oz = ("oz" in current) and ("g" not in current.replace("oz", ""))
        if not is_oz:
            continue
        if row.new_value and "supplied" not in normalise(row.new_value):
            continue
        oz = grams_to_oz(new_grams)
        row.new_value = f"{oz} oz"
        row.needs_confirmation = False
        row.reason = (
            row.reason
            or f"Printed unit equivalent follows arithmetically from the new {new_grams:g} g weight."
        )
        if "Implied" not in row.source and "Email" not in row.source:
            row.source = f"Implied by change (unit conversion of {new_grams:g} g)"
    return result


def mark_pending(result: ImpactResult, changes: ChangeList) -> ImpactResult:
    """Flag rows that come from a `status="pending"` change (the barcode).

    A pending row is NOT a question - nobody here can answer it. It goes into
    the brief with an explicit instruction and into the open-items list.
    """
    pending_change_ids = {c.id for c in changes.changes if c.status == "pending"}
    for row in result.rows:
        if row.change_id in pending_change_ids:
            row.pending_item = True
            row.needs_confirmation = False
    return result


def ground_rows(result: ImpactResult, inventory: Inventory) -> ImpactResult:
    """Copy each element's grounding flag and position onto its row.

    Also re-copies `current_value` and `location` from the inventory, so a
    row can never drift from what the artwork reading actually said.
    """
    by_id = {e.id: e for e in inventory.elements}
    for row in result.rows:
        element = by_id.get(row.element_id)
        if element is None:
            row.verified_on_artwork = False
            continue
        row.current_value = element.current_value
        row.location = element.location or row.location
        row.page = element.page
        row.panel = element.panel
        row.region = element.region
        row.verified_on_artwork = element.grounded
    return result


def assign_row_ids(result: ImpactResult) -> ImpactResult:
    """Stable R1..Rn ids, and rewrite 'Implied by row ...' references."""
    old_to_new: dict[str, str] = {}
    for index, row in enumerate(result.rows, start=1):
        new_id = f"R{index}"
        if row.id and row.id != new_id:
            old_to_new[row.id] = new_id
        row.id = new_id

    for row in result.rows:
        for old, new in old_to_new.items():
            if old in row.source:
                row.source = row.source.replace(old, new)
    return result


_PANEL_ORDER = {
    "front": 0, "back": 1, "left side": 2, "right side": 3,
    "top": 4, "bottom": 5, "unknown": 6,
}

_REGION_ORDER = {
    "top-left": 0, "top-centre": 1, "top-center": 1, "top-right": 2,
    "centre-left": 3, "center-left": 3, "centre": 4, "center": 4,
    "centre-right": 5, "center-right": 5,
    "bottom-left": 6, "bottom-centre": 7, "bottom-center": 7, "bottom-right": 8,
    "unknown": 9,
}


def sort_rows(result: ImpactResult, inventory: Inventory) -> ImpactResult:
    """Same order every run: page, panel, region, element id.

    Guide E4: "Same output ordering every time (sort rows by panel then
    position)" - this is what makes the stability metric pass.
    """
    by_id = {e.id: e for e in inventory.elements}

    def key(row: BriefRow):
        element = by_id.get(row.element_id)
        y = element.bbox[1] if (element and element.bbox) else 0.0
        return (
            row.page,
            _PANEL_ORDER.get(normalise(row.panel), 6),
            _REGION_ORDER.get(normalise(row.region), 9),
            y,
            row.element_id,
        )

    result.rows.sort(key=key)
    return assign_row_ids(result)


def repoint_protected(result: ImpactResult, inventory: Inventory) -> ImpactResult:
    """Fix protect-list ids the same way rows are fixed: trust the value, not the id.

    Without this, a protected entry whose id points at a different element makes
    that element look both changed and protected, and the designer gets
    contradictory instructions about the same thing.
    """
    by_id = {e.id: e for e in inventory.elements}
    by_value = {normalise(e.current_value): e for e in inventory.elements}

    for item in result.unchanged:
        named = by_id.get(item.element_id)
        if named is not None and normalise(named.current_value) == normalise(item.current_value):
            continue
        match = by_value.get(normalise(item.current_value))
        item.element_id = match.id if match is not None else ""
    return result


def fill_protect_list(result: ImpactResult, inventory: Inventory) -> ImpactResult:
    """Guarantee coverage: every element is in rows, protect list, or a question.

    P4.2 is a manual check that nothing fell through the cracks. This makes it
    structurally true rather than hoping the model remembered.
    """
    changed_ids = {row.element_id for row in result.rows}
    protected_ids = {p.element_id for p in result.unchanged if p.element_id}
    questioned = normalise(" ".join(result.candidate_questions))

    for element in inventory.elements:
        if element.id in changed_ids or element.id in protected_ids:
            continue
        # Mentioned in a question? Then it is accounted for.
        if element.current_value and normalise(element.current_value)[:40] in questioned:
            continue
        result.unchanged.append(
            ProtectedElement(
                element=_protect_label(element),
                current_value=element.current_value,
                location=element.location,
                reason="Not affected by any requested change - leave exactly as is.",
                element_id=element.id,
            )
        )

    # De-duplicate the protect list and keep it in element order.
    order = {e.id: i for i, e in enumerate(inventory.elements)}
    seen: set[str] = set()
    unique: list[ProtectedElement] = []
    for item in result.unchanged:
        key = item.element_id or normalise(item.current_value)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    unique.sort(key=lambda p: order.get(p.element_id, 10_000))
    result.unchanged = unique
    return result


def drop_protected_that_changed(result: ImpactResult) -> ImpactResult:
    """A row wins over a protect entry for the same element.

    "Change this" and "do not change this" cannot both be true, and a designer
    who sees both will stop and email you. The row is the explicit instruction,
    so the protect entry is dropped.
    """
    changed = {row.element_id for row in result.rows if row.element_id}
    result.unchanged = [
        item for item in result.unchanged if item.element_id not in changed
    ]
    return result


_KIND_LABELS = {
    "text": "Text",
    "ingredient": "Ingredients",
    "nutrition": "Nutrition",
    "claim": "Claim",
    "logo": "Logo",
    "barcode": "Barcode",
    "image": "Illustration",
    "weight": "Net weight",
    "marketing": "Marketing copy",
    "legal": "Legal text",
    "other": "Element",
}


def _protect_label(element: Element) -> str:
    """A readable name for an element the model did not name itself.

    This string goes in front of a designer, so "Legal text - Dancing Fish
    Granola Co., Unit 7 Harbour Works..." reads better than
    "legal: Dancing Fish Granola Co., Unit 7 Harbour Works, Bristol BS1".
    Truncation happens on a word boundary, with an ellipsis.
    """
    kind = _KIND_LABELS.get(normalise(element.kind), "Element")
    value = strip_for_display(element.current_value)
    if len(value) > 48:
        cut = value[:48].rsplit(" ", 1)[0]
        value = f"{cut}..."
    return f"{kind} - {value}" if value else kind


def coverage_report(result: ImpactResult, inventory: Inventory) -> dict[str, object]:
    """Numbers for the P4.2 check and the UI."""
    changed = {r.element_id for r in result.rows if r.element_id}
    protected = {p.element_id for p in result.unchanged if p.element_id}
    all_ids = {e.id for e in inventory.elements}
    return {
        "elements": len(all_ids),
        "changed": len(changed),
        "protected": len(protected),
        "in_both": sorted(changed & protected),
        "uncovered": sorted(all_ids - changed - protected),
        "implied_rows": sum(1 for r in result.rows if r.origin == "implied"),
        "email_rows": sum(1 for r in result.rows if r.origin == "email"),
        "rows_without_source": [r.id for r in result.rows if not r.source.strip()],
        "ungrounded_rows": [r.id for r in result.rows if not r.verified_on_artwork],
    }
