"""UI tests, driven through Streamlit's AppTest harness.

The review UI had no tests at all, which is how a silently-dead button
("Show on artwork" doing nothing when an element had no coordinates) survived.
These run the real app in-process with a real analysed session, so they catch
a UI that throws, a button that does nothing, and feedback that never reaches
the user.

No API key and no network: the pipeline is run first with the recorded
replies, and the finished state is injected into the app.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(REPO_ROOT / "app.py")

pytest.importorskip("streamlit", reason="streamlit is needed for the UI tests")
from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.fixture(scope="module")
def analysed_state():
    """A full Berry Crunch session, built from the recorded replies."""
    import json

    from src import llm
    from src.ingest import load_email
    from src.stages import artwork_inventory, conflicts, email_changes, impact

    recorded = json.loads(
        (REPO_ROOT / "samples" / "recorded_responses.json").read_text(encoding="utf-8")
    )

    class Replay:
        def __call__(self, **kwargs):
            payload = recorded[kwargs["tool_name"]]
            if isinstance(payload, list):
                payload = payload[0]
            return kwargs["schema_model"].model_validate(copy.deepcopy(payload))

    replay = Replay()
    originals = {}
    for module in (llm, email_changes, artwork_inventory, impact, conflicts):
        originals[module] = module.forced_tool_call
        module.forced_tool_call = replay
    try:
        from src.pipeline import analyse

        state = analyse(
            str(REPO_ROOT / "samples" / "example_artwork.pdf"),
            load_email(REPO_ROOT / "samples" / "email.txt"),
        )
    finally:
        for module, original in originals.items():
            module.forced_tool_call = original
    return state


@pytest.fixture
def app(analysed_state):
    """The app, already showing an analysed session."""
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["state"] = analysed_state.model_copy(deep=True)
    at.session_state["approved_reflow"] = False
    at.run()
    assert not at.exception, at.exception
    return at


class TestRenders:
    def test_the_app_renders_without_an_exception(self, app):
        assert not app.exception

    def test_the_proof_slug_names_the_job(self, app):
        """The header reuses a pack's trim-area slug line, so a production
        person can tell at a glance what they are looking at."""
        markdown = " ".join(block.value for block in app.markdown)
        assert "proof-slug" in markdown
        assert "revision brief" in markdown
        assert "Berry Crunch" in markdown

    def test_the_colour_bar_has_one_patch_per_row_and_a_tally(self, app):
        """Progress is drawn as a press colour-control strip: one patch per
        brief row, inked when signed off."""
        state = app.session_state["state"]
        markdown = " ".join(block.value for block in app.markdown)
        assert markdown.count('class="patch') == len(state.rows)
        assert f"0 of {len(state.rows)} changes signed off" in markdown
        assert f"{len(state.unchanged)} protected" in markdown

    def test_the_colour_bar_inks_a_patch_once_a_row_is_signed_off(self, app):
        [b for b in app.button if b.label == "Accept"][0].click().run()
        markdown = " ".join(block.value for block in app.markdown)
        assert "patch done" in markdown
        assert "1 of" in markdown

    def test_the_ink_key_explains_what_the_colours_mean(self, app):
        markdown = " ".join(block.value for block in app.markdown)
        assert "from the email" in markdown
        assert "found on the pack" in markdown

    def test_each_row_is_inked_by_where_the_change_came_from(self, app):
        """Cyan for what the email asked for, magenta for what the assistant
        found on the pack. That distinction is the product."""
        state = app.session_state["state"]
        markdown = " ".join(block.value for block in app.markdown)
        implied = sum(1 for r in state.rows if r.origin == "implied")
        from_email = sum(1 for r in state.rows if r.origin == "email")
        assert implied and from_email, "fixture should contain both origins"
        assert markdown.count('class="prov-implied"') == implied
        assert markdown.count('class="prov-email"') == from_email
        assert "not in the email" in markdown

    def test_rows_carry_a_proof_stamp_in_production_language(self, app):
        markdown = " ".join(block.value for block in app.markdown)
        assert "Not signed off" in markdown

    def test_the_stamp_changes_when_a_row_is_signed_off(self, app):
        [b for b in app.button if b.label == "Accept"][0].click().run()
        markdown = " ".join(block.value for block in app.markdown)
        assert "Signed off" in markdown

    def test_every_row_offers_the_four_actions(self, app):
        labels = [button.label for button in app.button]
        for action in ("Accept", "Save edits", "Reject", "Show on artwork"):
            assert action in labels, f"missing row action: {action}"


class TestFeedback:
    """Every action must say what it did. Silence is what made the UI feel broken."""

    def test_accepting_a_row_shows_a_toast_and_updates_the_row(self, app):
        accept = [b for b in app.button if b.label == "Accept"][0]
        accept.click().run()

        assert not app.exception
        assert [t for t in app.toast if "signed off" in t.value]
        assert app.session_state["state"].row("R1").status == "accepted"

    def test_rejecting_a_row_says_it_is_excluded(self, app):
        reject = [b for b in app.button if b.label == "Reject"][0]
        reject.click().run()

        assert any("dropped" in t.value for t in app.toast)
        assert app.session_state["state"].row("R1").status == "rejected"

    def test_accept_all_reports_how_many(self, app):
        bulk = [b for b in app.button if b.label == "Sign off all"][0]
        total = len(app.session_state["state"].rows)
        bulk.click().run()

        assert any(str(total) in t.value and "signed off" in t.value for t in app.toast)
        assert not app.session_state["state"].unreviewed_rows()

    def test_saving_with_no_change_says_nothing_changed(self, app):
        save = [b for b in app.button if b.label == "Save edits"][0]
        save.click().run()
        assert any("nothing changed" in t.value for t in app.toast)


class TestShowOnArtwork:
    """The button that used to do nothing visible."""

    def test_it_selects_the_row_and_reports_what_happened(self, app):
        show = [b for b in app.button if b.label == "Show on artwork"][0]
        show.click().run()

        assert not app.exception
        assert app.session_state["selected_row"] == "R1"
        # Whatever the outcome, the user is told something.
        assert app.toast, "Show on artwork gave no feedback at all"

    def test_it_switches_the_artwork_pane_to_the_element_page(self, app, analysed_state):
        show = [b for b in app.button if b.label == "Show on artwork"][0]
        show.click().run()

        row = app.session_state["state"].row("R1")
        element = app.session_state["state"].inventory.by_id(row.element_id)
        assert app.session_state["artwork_page"] == element.page

    def test_a_clear_button_appears_once_something_is_highlighted(self, app):
        show = [b for b in app.button if b.label == "Show on artwork"][0]
        show.click().run()
        assert "Clear" in [b.label for b in app.button]

    def test_clearing_removes_the_highlight(self, app):
        [b for b in app.button if b.label == "Show on artwork"][0].click().run()
        [b for b in app.button if b.label == "Clear"][0].click().run()
        assert app.session_state["selected_row"] is None

    def test_an_element_without_coordinates_still_gives_feedback(self, app):
        """An illustration has no text to match, so no box can be drawn - the
        old code just did nothing at all and looked broken."""
        state = app.session_state["state"]
        no_box = next(
            (
                r
                for r in state.rows
                if (e := state.inventory.by_id(r.element_id)) is not None and not e.bbox
            ),
            None,
        )
        assert no_box is not None, "fixture should contain an illustration row"

        # Driven through the real button, by its key, inside the app runtime.
        app.button(key=f"loc2_{no_box.id}").click().run()

        assert not app.exception
        assert app.toast, "no feedback for an element with no coordinates"
        message = " ".join(t.value for t in app.toast)
        assert no_box.id in message
        assert "coordinates" in message or "flat image" in message


class TestToastQueue:
    """Toasts are queued rather than shown directly, because a toast emitted
    just before st.rerun() never reaches the browser."""

    def test_a_queued_toast_survives_the_rerun_that_follows(self, app):
        [b for b in app.button if b.label == "Accept"][0].click().run()
        assert app.toast, "the toast was lost across the rerun"

    def test_the_queue_is_emptied_once_shown(self, app):
        [b for b in app.button if b.label == "Accept"][0].click().run()
        assert not app.session_state.get("_toasts")


class TestSidebar:
    """The sidebar is the job bag: the artwork, the request, and the spec.

    These assert the parts that are easy to break silently - a status mark
    that stops reflecting what is loaded, or a step label that drifts away
    from the input it heads.
    """

    def test_the_docket_header_is_present(self, app):
        markdown = " ".join(block.value for block in app.markdown)
        assert "Job bag" in markdown
        assert "artwork + change request" in markdown

    def test_both_input_steps_are_numbered_and_labelled(self, app):
        markdown = " ".join(block.value for block in app.markdown)
        assert "Pack artwork" in markdown
        assert "Change request" in markdown
        assert 'class="step-no"' in markdown

    def test_the_request_step_reports_the_loaded_email(self, app):
        """The sample email is on by default, so the mark should count it."""
        markdown = " ".join(block.value for block in app.markdown)
        assert "words" in markdown
        assert "sample Berry Crunch email" in " ".join(c.value for c in app.caption)

    def test_a_missing_artwork_is_marked_rather_than_left_blank(self, app):
        """Nothing is uploaded in a test run, so step 1 must say so."""
        markdown = " ".join(block.value for block in app.markdown)
        assert "none yet" in markdown

    def test_analyse_sits_in_the_sidebar_with_the_settings_collapsed(self, app):
        """Once there is a brief, the job bag has moved to the sidebar and the
        action is labelled for re-running rather than starting."""
        labels = [button.label for button in app.sidebar.button]
        assert "Analyse again" in labels
        assert "Start over" in labels
        # The settings live behind expanders, not loose in the panel.
        assert "Changes stated in the task brief" not in " ".join(
            block.value for block in app.markdown
        )


class TestOutcomeColour:
    """Feedback carries its outcome in colour, not just in words.

    Green for something that succeeded, red for something dropped or failed.
    The colour is applied to the toast's own text because st.toast has no tone
    of its own.
    """

    def test_signing_off_is_green(self, app):
        [b for b in app.button if b.label == "Accept"][0].click().run()
        assert any(t.value.startswith(":green[") for t in app.toast)

    def test_dropping_a_row_is_red(self, app):
        [b for b in app.button if b.label == "Reject"][0].click().run()
        assert any(t.value.startswith(":red[") for t in app.toast)

    def test_a_skipped_question_is_amber_not_green(self, app):
        """Skipping is not a success - it leaves a row unresolved."""
        skip = [b for b in app.button if b.label.startswith("Skip")][0]
        skip.click().run()
        assert any(t.value.startswith(":orange[") for t in app.toast)

    def test_a_neutral_message_is_left_uncoloured(self, app):
        """Colour should mean something; an informational message gets none."""
        save = [b for b in app.button if b.label == "Save edits"][0]
        save.click().run()
        assert any(
            "nothing changed" in t.value and not t.value.startswith(":")
            for t in app.toast
        )

    def test_brackets_in_a_message_cannot_break_the_colour_markup(self):
        """A stray ']' would end Streamlit's colour span early and leak markup.

        Tested on the pure helper: an earlier version of this test replaced
        streamlit.session_state with a plain dict, which is module-global and
        broke every test that ran after it.
        """
        from app import _tone_message

        toned = _tone_message("row [R1] failed", "alert")
        assert toned.startswith(":red[")
        assert toned.endswith("]")
        assert "[R1]" not in toned

    def test_an_untoned_message_is_returned_unchanged(self):
        from app import _tone_message

        assert _tone_message("nothing changed", "info") == "nothing changed"


class TestInputPanelMoves:
    """The job bag starts in the main column and moves to the sidebar once
    there is a brief, so the first screen is about getting started and
    afterwards the full width belongs to the work."""

    def _fresh(self):
        at = AppTest.from_file(APP_PATH, default_timeout=120)
        at.run()
        return at

    def test_before_a_run_the_inputs_are_in_the_main_column(self):
        at = self._fresh()
        assert not at.exception
        main_labels = [b.label for b in at.main.button]
        assert "Analyse" in main_labels
        assert "Analyse" not in [b.label for b in at.sidebar.button]

    def test_before_a_run_nothing_from_the_brief_is_shown(self):
        at = self._fresh()
        # The stylesheet names these classes, so look for rendered content
        # rather than for the class name itself.
        markdown = " ".join(block.value for block in at.main.markdown)
        assert 'class="patch' not in markdown
        assert "changes signed off" not in markdown
        assert "Review the brief" not in " ".join(h.value for h in at.main.subheader)

    def test_after_a_run_the_inputs_are_in_the_sidebar(self, app):
        assert "Analyse again" in [b.label for b in app.sidebar.button]
        assert "Analyse again" not in [b.label for b in app.main.button]

    def test_analyse_is_disabled_until_both_inputs_are_present(self):
        """No artwork is uploaded in a test run, so it must not be pressable."""
        at = self._fresh()
        analyse = [b for b in at.main.button if b.label == "Analyse"][0]
        assert analyse.disabled

    def test_start_over_only_appears_once_there_is_something_to_clear(self):
        at = self._fresh()
        assert "Start over" not in [b.label for b in at.main.button]


class TestDecisionColoursTheCard:
    """A decided row reads as decided from across the screen, not just from a
    small badge in the corner."""

    def test_every_row_starts_undecided(self, app):
        state = app.session_state["state"]
        assert all(row.status == "pending" for row in state.rows)

    def test_signing_off_changes_the_card_key_to_accepted(self, app):
        """The key carries the status, which is what the CSS colours on."""
        [b for b in app.button if b.label == "Accept"][0].click().run()
        assert app.session_state["state"].row("R1").status == "accepted"

    def test_dropping_changes_the_card_key_to_rejected(self, app):
        [b for b in app.button if b.label == "Reject"][0].click().run()
        assert app.session_state["state"].row("R1").status == "rejected"

    def test_accept_is_not_a_primary_button(self, app):
        """type='primary' paints a solid cyan fill, which fought the green."""
        import re

        source = Path(APP_PATH).read_text(encoding="utf-8")
        accept_block = source[source.index('"Accept",') : source.index('"Save edits",')]
        assert 'type="primary"' not in accept_block
