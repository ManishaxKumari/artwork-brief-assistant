"""The enforcement passes - the rules that are too important to leave to a prompt."""

from __future__ import annotations

from src.models import (
    BriefRow,
    Change,
    ChangeList,
    Element,
    ImpactResult,
    Inventory,
    ProtectedElement,
)
from src.normalise import normalise
from src.stages.impact import (
    assign_row_ids,
    coverage_report,
    derive_unit_equivalents,
    drop_protected_that_changed,
    enforce_existence,
    enforce_sources,
    fill_protect_list,
    load_knowledge,
    mark_pending,
    repoint_protected,
    sort_rows,
)


def element(eid: str, value: str, panel: str = "front", region: str = "centre", **kw) -> Element:
    return Element(
        id=eid, kind=kw.pop("kind", "text"), current_value=value, panel=panel,
        region=region, location=kw.pop("location", f"{panel} panel"), **kw
    )


def row(**kw) -> BriefRow:
    defaults = dict(
        element="Thing", current_value="old", new_value="new", location="Front panel",
        reason="because", source='Email: "quote"', origin="email",
    )
    defaults.update(kw)
    return BriefRow(**defaults)


class TestEnforceExistence:
    def test_implied_row_for_a_missing_element_is_dropped(self):
        """Guide: 'Invented implied rows - drop rows without the element'."""
        inventory = Inventory(elements=[element("E1", "NET WT 480 g")])
        result = ImpactResult(
            rows=[
                row(element_id="E1", current_value="NET WT 480 g"),
                row(
                    element="Servings per pack", element_id="E9",
                    current_value="About 12 servings per pack",
                    origin="implied", source="Implied by change C1", change_id="C1",
                ),
            ],
            unchanged=[],
        )
        out = enforce_existence(result, inventory)
        assert len(out.rows) == 1
        assert out.rows[0].current_value == "NET WT 480 g"

    def test_dropping_an_implied_row_raises_a_question_instead(self):
        inventory = Inventory(elements=[element("E1", "NET WT 480 g")])
        result = ImpactResult(
            rows=[row(element="Servings per pack", element_id="E9", origin="implied")],
            unchanged=[],
        )
        out = enforce_existence(result, inventory)
        assert out.rows == []
        assert any("servings per pack" in normalise(q) for q in out.candidate_questions)

    def test_a_row_is_repointed_by_value_when_its_id_is_wrong(self):
        """The value is the authority, never the id.

        If the id were trusted, `ground_rows` would overwrite the row's current
        value with the wrong element's text and the brief would tell the
        designer to edit something nobody asked about.
        """
        inventory = Inventory(
            elements=[element("E1", "BERRY CRUNCH"), element("E2", "NET WT 480 g")]
        )
        result = ImpactResult(
            rows=[row(element_id="E1", current_value="NET WT 480 g")], unchanged=[]
        )
        out = enforce_existence(result, inventory)
        assert out.rows[0].element_id == "E2"

    def test_email_row_for_text_not_on_the_pack_is_kept_but_flagged(self):
        """The email asking to change something absent is a conflict, not a drop."""
        inventory = Inventory(elements=[element("E1", "BERRY CRUNCH")])
        result = ImpactResult(
            rows=[row(element_id="E1", current_value="Taste the ocean!", origin="email")],
            unchanged=[],
        )
        out = enforce_existence(result, inventory)
        assert len(out.rows) == 1
        assert out.rows[0].needs_confirmation
        assert not out.rows[0].verified_on_artwork


class TestEnforceSources:
    def test_row_with_no_source_and_no_change_id_is_dropped(self):
        """CLAUDE.md: no source, no row."""
        result = ImpactResult(rows=[row(source="", change_id="")], unchanged=[])
        out = enforce_sources(result, ChangeList(changes=[]))
        assert out.rows == []

    def test_email_row_source_is_repaired_from_its_change_quote(self):
        changes = ChangeList(
            changes=[
                Change(
                    id="C1", summary="s", target="net weight", action="replace",
                    new_value="600 g", source_quote="from 480 g to 600 g",
                )
            ]
        )
        result = ImpactResult(rows=[row(source="", change_id="C1")], unchanged=[])
        out = enforce_sources(result, changes)
        assert out.rows[0].source == 'Email: "from 480 g to 600 g"'

    def test_implied_row_source_is_repaired_to_name_its_cause(self):
        result = ImpactResult(
            rows=[row(source="", change_id="C3", origin="implied")], unchanged=[]
        )
        out = enforce_sources(result, ChangeList(changes=[]))
        assert out.rows[0].source == "Implied by change C3"


class TestUnitEquivalents:
    def _changes(self) -> ChangeList:
        return ChangeList(
            changes=[
                Change(
                    id="C1", summary="s", target="net weight", action="replace",
                    new_value="600 g", source_quote="from 480 g to 600 g",
                )
            ]
        )

    def test_printed_ounce_value_is_converted(self):
        inventory = Inventory(elements=[element("E1", "(16.9 oz)", kind="weight")])
        result = ImpactResult(
            rows=[
                row(element_id="E1", current_value="(16.9 oz)", new_value="", origin="implied")
            ],
            unchanged=[],
        )
        out = derive_unit_equivalents(result, self._changes(), inventory)
        assert out.rows[0].new_value == "21.2 oz"
        assert not out.rows[0].needs_confirmation

    def test_a_gram_row_is_not_touched_by_the_oz_conversion(self):
        inventory = Inventory(elements=[element("E1", "NET WT 480 g", kind="weight")])
        result = ImpactResult(
            rows=[row(element_id="E1", current_value="NET WT 480 g", new_value="600 g")],
            unchanged=[],
        )
        out = derive_unit_equivalents(result, self._changes(), inventory)
        assert out.rows[0].new_value == "600 g"


class TestPending:
    def test_pending_change_marks_its_row_and_clears_confirmation(self):
        changes = ChangeList(
            changes=[
                Change(
                    id="C5", summary="barcode", target="barcode", action="leave_empty",
                    new_value=None, source_quote="leave that empty for now",
                    status="pending",
                )
            ]
        )
        result = ImpactResult(
            rows=[row(change_id="C5", needs_confirmation=True)], unchanged=[]
        )
        out = mark_pending(result, changes)
        assert out.rows[0].pending_item
        assert not out.rows[0].needs_confirmation


class TestProtectList:
    def test_unmentioned_elements_are_added_to_the_protect_list(self):
        """Guide P4.2: every element lands in exactly one place."""
        inventory = Inventory(
            elements=[
                element("E1", "NET WT 480 g"),
                element("E2", "BERRY CRUNCH"),
                element("E3", "Dancing Fish Granola Co."),
            ]
        )
        result = ImpactResult(
            rows=[row(element_id="E1", current_value="NET WT 480 g")], unchanged=[]
        )
        out = fill_protect_list(result, inventory)
        protected = {p.element_id for p in out.unchanged}
        assert protected == {"E2", "E3"}

    def test_protect_entry_is_repointed_by_value(self):
        inventory = Inventory(
            elements=[element("E1", "BERRY CRUNCH"), element("E2", "NO PALM OIL")]
        )
        result = ImpactResult(
            rows=[],
            unchanged=[
                ProtectedElement(
                    element="No palm oil claim", current_value="NO PALM OIL",
                    location="Front", reason="still true", element_id="E1",
                )
            ],
        )
        out = repoint_protected(result, inventory)
        assert out.unchanged[0].element_id == "E2"

    def test_an_element_is_never_both_changed_and_protected(self):
        """Contradictory instructions would stop the designer dead."""
        result = ImpactResult(
            rows=[row(element_id="E1", current_value="NET WT 480 g")],
            unchanged=[
                ProtectedElement(
                    element="Net weight", current_value="NET WT 480 g",
                    location="Front", reason="brand asset", element_id="E1",
                )
            ],
        )
        out = drop_protected_that_changed(result)
        assert out.unchanged == []

    def test_coverage_report_flags_nothing_when_everything_is_covered(self):
        inventory = Inventory(
            elements=[element("E1", "NET WT 480 g"), element("E2", "BERRY CRUNCH")]
        )
        result = fill_protect_list(
            ImpactResult(
                rows=[row(element_id="E1", current_value="NET WT 480 g")], unchanged=[]
            ),
            inventory,
        )
        report = coverage_report(result, inventory)
        assert report["uncovered"] == []
        assert report["in_both"] == []
        assert report["elements"] == 2


class TestOrdering:
    def test_rows_are_sorted_front_panel_then_position(self):
        """Guide E4: same output ordering every time."""
        inventory = Inventory(
            elements=[
                element("E1", "back thing", panel="back", region="top-left"),
                element("E2", "front bottom", panel="front", region="bottom-left"),
                element("E3", "front top", panel="front", region="top-left"),
            ]
        )
        result = ImpactResult(
            rows=[
                row(element_id="E1", current_value="back thing", panel="back", region="top-left"),
                row(element_id="E2", current_value="front bottom", panel="front", region="bottom-left"),
                row(element_id="E3", current_value="front top", panel="front", region="top-left"),
            ],
            unchanged=[],
        )
        out = sort_rows(result, inventory)
        assert [r.current_value for r in out.rows] == ["front top", "front bottom", "back thing"]
        assert [r.id for r in out.rows] == ["R1", "R2", "R3"]

    def test_implied_by_row_references_follow_renumbering(self):
        result = ImpactResult(
            rows=[
                row(id="R7", element_id="E1", current_value="a"),
                row(id="R2", element_id="E2", current_value="b",
                    origin="implied", source="Implied by row R7"),
            ],
            unchanged=[],
        )
        out = assign_row_ids(result)
        assert out.rows[0].id == "R1"
        assert out.rows[1].source == "Implied by row R1"


class TestKnowledge:
    def test_dependency_checklist_is_loaded_from_the_knowledge_file(self):
        text = load_knowledge()
        for topic in ("Net weight change", "Ingredient or recipe change",
                      "Copy or marketing line change", "Barcode"):
            assert topic in text

    def test_checklist_states_the_existence_rule(self):
        # Normalised, because the markdown file hard-wraps the sentence.
        assert (
            "only becomes a brief row if the element actually exists"
            in normalise(load_knowledge())
        )
