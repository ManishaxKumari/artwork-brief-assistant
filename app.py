"""Phase 8 - the review UI.

Run with:  streamlit run app.py

Flow:
  1. upload the artwork, paste or upload the email, press Analyse
  2. see the extracted changes, each tied to an exact email quote
  3. answer the follow-up questions one at a time
  4. review every brief row: accept, edit or reject, with its source and a
     "verified on artwork" badge
  5. see the Do-not-change list and the Open items
  6. Finalise - disabled until every row has been reviewed - then download

Nothing is final until the user has acted on every row. Rejected rows are
excluded from the brief but kept in the audit log.
"""

from __future__ import annotations

import base64
import io
import traceback

import streamlit as st

from src.brief import (
    COLUMNS,
    build_brief,
    export_all,
    open_items_to_dataframe,
    protect_to_dataframe,
    rows_to_records,
)
from src.config import (
    PROVIDER_KEYS,
    SETTINGS,
    MissingAPIKey,
    has_api_key,
    sdk_install_hint,
    sdk_is_installed,
)
from src.ingest import load_artwork_bytes
from src.llm import LLMError
from src.models import ImpactResult
from src.pipeline import analyse
from src.stages.impact import coverage_report
from src.stages.qa import apply_answer, defer_question, skip_question

st.set_page_config(page_title="Artwork Revision Brief Assistant", layout="wide")

SAMPLE_EMAIL_PATH = SETTINGS.repo_root / "samples" / "email.txt"


# --------------------------------------------------------------------------
# Session helpers
# --------------------------------------------------------------------------


def init_state() -> None:
    st.session_state.setdefault("state", None)
    st.session_state.setdefault("error", None)
    st.session_state.setdefault("finalised", None)
    st.session_state.setdefault("approved_reflow", False)
    st.session_state.setdefault("selected_row", None)
    st.session_state.setdefault("continue_with_open", False)


def reset() -> None:
    for key in ("state", "error", "finalised", "selected_row", "continue_with_open"):
        st.session_state[key] = None if key != "continue_with_open" else False


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------


def sidebar() -> tuple[bytes | None, str, str, int, bool]:
    with st.sidebar:
        st.header("1. Inputs")

        if not sdk_is_installed():
            # A different failure from a missing key, with a different fix.
            st.error(
                f"**The {SETTINGS.provider} SDK is not installed**, so analysis will "
                f"fail.\n\nInstall it and restart Streamlit:\n\n"
                f"```\npip install -r requirements.txt\n```\n\n"
                f"or just `{sdk_install_hint()}`. If you installed requirements "
                f"before switching provider, the SDK was not in the list yet."
            )

        if not has_api_key():
            # Name the variable the ACTIVE provider actually needs - saying
            # "ANTHROPIC_API_KEY" to someone running on Gemini sends them to
            # the wrong console, and to a paid one at that.
            env_var, console_url = PROVIDER_KEYS[SETTINGS.provider]
            st.error(
                f"**{env_var} is not set**, so analysis will fail.\n\n"
                f"LLM_PROVIDER is currently `{SETTINGS.provider}`. Put these two lines "
                f"in a file called `.env` in the project folder, then **restart "
                f"Streamlit** (settings are read once at startup):\n\n"
                f"```\nLLM_PROVIDER={SETTINGS.provider}\n{env_var}=your-key-here\n```\n\n"
                f"Get a key at {console_url}"
                + (
                    "  \n*(Gemini has a free tier - no card needed.)*"
                    if SETTINGS.provider == "gemini"
                    else "  \n*(No free tier. For a free run instead, set "
                         "`LLM_PROVIDER=gemini`.)*"
                )
                + "\n\nRun `python -m src.config` in a terminal to check your setup."
            )

        upload = st.file_uploader(
            "Pack artwork",
            type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff"],
            help="A PDF with live text gives the strongest grounding check.",
        )

        st.markdown("**Product-team email**")
        default_email = ""
        if SAMPLE_EMAIL_PATH.exists():
            if st.checkbox("Use the sample Berry Crunch email", value=True):
                default_email = SAMPLE_EMAIL_PATH.read_text(encoding="utf-8-sig")
        email_text = st.text_area("Email text", value=default_email, height=240)

        email_upload = st.file_uploader("...or upload a .txt", type=["txt"])
        if email_upload is not None:
            email_text = email_upload.getvalue().decode("utf-8-sig")

        st.divider()
        st.header("Settings")
        change_count = st.number_input(
            "Changes stated in the task brief",
            min_value=0,
            max_value=20,
            value=3,
            help=(
                "The problem statement says 'three changes'. The assistant compares "
                "this with what the email actually contains and asks you to confirm "
                "the grouping."
            ),
        )
        st.session_state["approved_reflow"] = st.checkbox(
            "Designers may re-flow the layout after a removal",
            value=False,
            help=(
                "Changes removal wording from 'Remove' to "
                "'Remove (leave no gap; re-flow layout as needed)'."
            ),
        )

        with st.expander("Run configuration"):
            st.json(SETTINGS.describe())

        st.divider()
        analyse_clicked = st.button("Analyse", type="primary", use_container_width=True)
        if st.button("Start over", use_container_width=True):
            reset()
            st.rerun()

    return (
        upload.getvalue() if upload is not None else None,
        upload.name if upload is not None else "",
        email_text,
        int(change_count),
        analyse_clicked,
    )


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def show_changes(state) -> None:
    st.subheader("2. Changes found in the email")
    st.caption(
        "Every change is tied to an exact quote from the email. "
        "A quote that could not be found verbatim is flagged."
    )

    for change in state.changes.changes:
        badge = "verified" if change.quote_verified else "QUOTE NOT VERIFIED"
        colour = "green" if change.quote_verified else "red"
        with st.container(border=True):
            left, right = st.columns([3, 1])
            with left:
                st.markdown(f"**{change.id} - {change.summary}**")
                st.markdown(
                    f"Email said: &ldquo;{change.source_quote}&rdquo;",
                    help="Copied verbatim from the email",
                )
                st.caption(
                    f"target: {change.target} | action: {change.action} | "
                    f"new value: {change.new_value or '(none given)'}"
                )
            with right:
                st.markdown(f":{colour}[{badge}]")
                if change.status == "pending":
                    st.markdown(":orange[pending - value arrives later]")

    if state.changes.grouping_note:
        st.info(f"**How these were grouped:** {state.changes.grouping_note}")


def show_inventory(state) -> None:
    with st.expander(f"Artwork reading - {len(state.inventory.elements)} elements found"):
        if state.artwork and not state.artwork.has_live_text:
            st.warning(
                "This artwork is a flat image with no live text layer, so current "
                "values are verified by the model's reading only, not matched against "
                "the file's text."
            )
        st.dataframe(
            [
                {
                    "id": e.id,
                    "kind": e.kind,
                    "verified": "yes" if e.grounded else "no",
                    "current value": e.current_value,
                    "location": e.location,
                    "note": e.note,
                }
                for e in state.inventory.elements
            ],
            use_container_width=True,
            hide_index=True,
        )


def show_questions(state) -> None:
    st.subheader("3. Follow-up questions")
    open_questions = [q for q in state.questions if q.state == "open"]

    if not open_questions:
        st.success("No blocking questions - the assistant has what it needs.")
        return

    st.caption(
        f"{len(open_questions)} question(s). These are the ones that block a correct "
        f"brief; the assistant asks rather than guessing."
    )

    question = open_questions[0]
    with st.container(border=True):
        st.markdown(f"**{question.id} ({question.kind})** - {question.text}")
        st.caption(f"Why it matters: {question.why_it_matters}")
        if question.evidence:
            st.code(question.evidence, language=None)
        if question.blocks_rows:
            st.caption(f"Blocks rows: {', '.join(question.blocks_rows)}")

        if question.suggested_answers:
            cols = st.columns(len(question.suggested_answers))
            for index, suggestion in enumerate(question.suggested_answers):
                if cols[index].button(suggestion, key=f"sug_{question.id}_{index}"):
                    _answer(state, question.id, suggestion)

        answer = st.text_input("Your answer", key=f"ans_{question.id}")
        a, b, c = st.columns(3)
        if a.button("Submit answer", key=f"sub_{question.id}", type="primary"):
            if answer.strip():
                _answer(state, question.id, answer.strip())
            else:
                st.warning("Type an answer, or choose Skip.")
        if b.button("Skip - mark 'to be supplied'", key=f"skip_{question.id}"):
            skip_question(state, question.id)
            st.rerun()
        if c.button("Ask me later", key=f"later_{question.id}"):
            defer_question(state, question.id)
            st.rerun()

    if len(open_questions) > 1:
        with st.expander(f"{len(open_questions) - 1} more question(s) waiting"):
            for other in open_questions[1:]:
                st.markdown(f"- **{other.id}**: {other.text}")

    st.checkbox(
        "Continue to the brief with these questions still open",
        key="continue_with_open",
        help="Open items are listed clearly in the final brief.",
    )


def _answer(state, question_id: str, text: str) -> None:
    try:
        result = apply_answer(state, question_id, text)
        if result.contradicts_email:
            st.warning(
                f"That answer disagrees with the email: {result.contradiction_note} "
                f"Nothing was overwritten - please confirm which to follow."
            )
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        st.error(f"Could not apply that answer: {exc}")
    st.rerun()


def show_artwork(state) -> None:
    """Artwork preview, with the selected row's element highlighted if we can."""
    if not state.artwork:
        return
    pages = state.artwork.pages
    page = pages[0]
    if len(pages) > 1:
        labels = [f"Page {p.number}" for p in pages]
        choice = st.selectbox("Artwork page", labels, label_visibility="collapsed")
        page = pages[labels.index(choice)]

    image_bytes = base64.b64decode(page.png_base64)

    row_id = st.session_state.get("selected_row")
    row = state.row(row_id) if row_id else None
    element = state.inventory.by_id(row.element_id) if row else None

    if element and element.bbox and page.width_pt and element.page == page.number:
        image_bytes = _highlight(image_bytes, page, element.bbox)
        st.caption(f"Highlighted: {element.id} - {element.location}")

    st.image(image_bytes, use_container_width=True)


def _highlight(image_bytes: bytes, page, bbox: list[float]) -> bytes:
    """Draw a box around a bbox given in PDF points, on the rendered PNG."""
    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    scale_x = image.width / page.width_pt
    scale_y = image.height / page.height_pt
    box = [
        bbox[0] * scale_x - 4,
        bbox[1] * scale_y - 4,
        bbox[2] * scale_x + 4,
        bbox[3] * scale_y + 4,
    ]
    draw = ImageDraw.Draw(image)
    draw.rectangle(box, outline=(220, 40, 40), width=max(2, image.width // 350))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def show_review_table(state) -> None:
    st.subheader("4. Review the brief")
    st.caption(
        "Accept, edit or reject every row. Nothing is final until each row has been "
        "reviewed. Rejected rows are excluded from the brief but kept in the audit log."
    )

    if not state.rows:
        st.warning("No rows were produced. Check the changes and the artwork reading above.")
        return

    status_icon = {
        "pending": "unreviewed",
        "accepted": "accepted",
        "edited": "edited",
        "rejected": "rejected",
    }

    bulk1, bulk2, _ = st.columns([1, 1, 3])
    if bulk1.button("Accept all unreviewed"):
        for row in state.unreviewed_rows():
            state.accept_row(row.id)
        st.rerun()
    if bulk2.button("Clear all decisions"):
        for row in state.rows:
            row.status = "pending"
        state.log("user", "reset-review")
        st.rerun()

    for row in state.rows:
        with st.container(border=True):
            head, badges = st.columns([3, 1])
            with head:
                st.markdown(f"**{row.id} - {row.element}**")
            with badges:
                st.markdown(f"status: **{status_icon[row.status]}**")
                if row.verified_on_artwork:
                    st.markdown(":green[verified on artwork]")
                else:
                    st.markdown(":orange[not matched in artwork text]")
                if row.origin == "implied":
                    st.markdown(":blue[implied change]")
                if row.pending_item:
                    st.markdown(":orange[pending]")

            left, right = st.columns(2)
            with left:
                st.text_area(
                    COLUMNS[1],
                    value=row.current_value,
                    key=f"cur_{row.id}",
                    height=80,
                    disabled=True,
                    help="Read from the artwork - edit the artwork, not the brief.",
                )
                st.text_input(COLUMNS[3], value=row.location, key=f"loc_{row.id}")
            with right:
                st.text_area(COLUMNS[2], value=row.new_value, key=f"new_{row.id}", height=80)
                st.text_input(COLUMNS[4], value=row.reason, key=f"rea_{row.id}")

            st.caption(f"{COLUMNS[5]}: {row.source}")
            if row.needs_confirmation:
                st.caption(":orange[Needs confirmation - no confirmed new value yet.]")

            a, b, c, d = st.columns(4)
            if a.button("Accept", key=f"acc_{row.id}"):
                _save_edits(state, row.id)
                state.accept_row(row.id)
                st.rerun()
            if b.button("Save edits", key=f"sav_{row.id}"):
                _save_edits(state, row.id)
                st.rerun()
            if c.button("Reject", key=f"rej_{row.id}"):
                state.reject_row(row.id, reason="rejected in review")
                st.rerun()
            if d.button("Show on artwork", key=f"loc2_{row.id}"):
                st.session_state["selected_row"] = row.id
                st.rerun()


def _save_edits(state, row_id: str) -> None:
    """Copy the widget values back into the row, logging each change."""
    for field, key in (
        ("new_value", f"new_{row_id}"),
        ("location", f"loc_{row_id}"),
        ("reason", f"rea_{row_id}"),
    ):
        if key in st.session_state:
            state.edit_row(row_id, field, st.session_state[key])


def show_protect_and_open(state) -> None:
    brief = build_brief(
        state,
        approved_reflow=st.session_state["approved_reflow"],
        include_unreviewed=True,
    )

    st.subheader("5. Do NOT change")
    st.caption("The designer must leave these exactly as they are.")
    if brief.do_not_change:
        st.dataframe(protect_to_dataframe(brief), use_container_width=True, hide_index=True)
    else:
        st.info("Nothing recorded as protected yet.")

    st.subheader("6. Open items")
    if brief.open_items:
        st.dataframe(open_items_to_dataframe(brief), use_container_width=True, hide_index=True)
    else:
        st.success("No open items.")

    with st.expander("Checks (grounding, sources, coverage)"):
        report = coverage_report(
            ImpactResult(rows=state.rows, unchanged=state.unchanged), state.inventory
        )
        st.json(report)
        bad_quotes = [c.id for c in state.changes.changes if not c.quote_verified]
        st.write(
            {
                "email changes extracted": len(state.changes.changes),
                "quotes not verbatim": bad_quotes or "none",
                "rows without a source": report["rows_without_source"] or "none",
                "rows not matched in artwork text": report["ungrounded_rows"] or "none",
            }
        )


def show_finalise(state) -> None:
    st.subheader("7. Finalise")
    unreviewed = state.unreviewed_rows()
    blocking = [q for q in state.questions if q.state == "open" and q.blocks_rows]

    if unreviewed:
        st.warning(
            f"{len(unreviewed)} row(s) still unreviewed "
            f"({', '.join(r.id for r in unreviewed)}). Accept, edit or reject each one."
        )
    if blocking and not st.session_state.get("continue_with_open"):
        st.info(
            f"{len(blocking)} question(s) still open. Answer them, or tick "
            f"'Continue to the brief with these questions still open' above."
        )

    can_finalise = not unreviewed and (
        not blocking or st.session_state.get("continue_with_open")
    )

    if st.button("Finalise and export", type="primary", disabled=not can_finalise):
        brief = build_brief(
            state, approved_reflow=st.session_state["approved_reflow"]
        )
        paths = export_all(brief)
        st.session_state["finalised"] = {k: str(v) for k, v in paths.items()}
        state.log("user", "finalise", detail=f"{len(brief.rows)} rows exported")
        st.rerun()

    finalised = st.session_state.get("finalised")
    if finalised:
        st.success("Brief finalised.")
        brief = build_brief(state, approved_reflow=st.session_state["approved_reflow"])
        st.dataframe(rows_to_records(brief), use_container_width=True, hide_index=True)

        cols = st.columns(len(finalised))
        for index, (kind, path) in enumerate(finalised.items()):
            with open(path, "rb") as handle:
                cols[index].download_button(
                    f"Download {kind.upper()}",
                    data=handle.read(),
                    file_name=path.rsplit("/", 1)[-1],
                    use_container_width=True,
                )

        if state.rejected_rows():
            with st.expander(f"{len(state.rejected_rows())} rejected row(s) - audit log"):
                st.dataframe(
                    [
                        {"row": r.id, "element": r.element, "current": r.current_value}
                        for r in state.rejected_rows()
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

        with st.expander("Full audit log"):
            st.dataframe(
                [entry.model_dump() for entry in state.audit],
                use_container_width=True,
                hide_index=True,
            )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    init_state()

    st.title("Artwork Revision Brief Assistant")
    st.caption(
        "Reads a product-team email and the pack artwork, finds everything that must "
        "change (including what the email never mentions), asks when unsure, and "
        "produces a brief for the design agency with a source on every row."
    )

    artwork_bytes, artwork_name, email_text, change_count, analyse_clicked = sidebar()

    if st.session_state.get("error"):
        st.error(st.session_state["error"])
        with st.expander("Technical detail"):
            st.code(st.session_state["error"])

    if analyse_clicked:
        env_var, console_url = PROVIDER_KEYS[SETTINGS.provider]
        if not sdk_is_installed():
            st.session_state["error"] = (
                f"Cannot analyse: the {SETTINGS.provider} SDK is not installed. "
                f"Run `pip install -r requirements.txt` (or `{sdk_install_hint()}`) "
                f"and restart Streamlit. Run `python -m src.config` to check your setup."
            )
        elif not has_api_key():
            # Caught here so the user gets an instruction, not a stack trace.
            st.session_state["error"] = (
                f"Cannot analyse: {env_var} is not set (LLM_PROVIDER="
                f"{SETTINGS.provider}). Add it to .env and restart Streamlit - see the "
                f"sidebar, or run `python -m src.config` to check your setup. "
                f"No key is needed for `python -m tools.make_sample_output`."
            )
        elif artwork_bytes is None:
            st.session_state["error"] = "Upload the pack artwork first."
        elif not email_text.strip():
            st.session_state["error"] = "Paste or upload the product-team email first."
        else:
            _run_analysis(artwork_bytes, artwork_name, email_text, change_count)

    state = st.session_state["state"]
    if state is None:
        st.info(
            "Upload the pack artwork and the email in the sidebar, then press "
            "**Analyse**."
        )
        return

    table_col, art_col = st.columns([3, 2])
    with art_col:
        st.subheader("Artwork")
        show_artwork(state)
    with table_col:
        show_changes(state)
        show_inventory(state)
        show_questions(state)
        show_review_table(state)
        show_protect_and_open(state)
        show_finalise(state)


def _run_analysis(artwork_bytes: bytes, name: str, email_text: str, change_count: int) -> None:
    progress_bar = st.progress(0.0, text="Starting")
    order = ["ingest", "changes", "inventory", "impact", "questions", "done"]

    def progress(stage: str, message: str) -> None:
        step = order.index(stage) + 1 if stage in order else 1
        progress_bar.progress(step / len(order), text=message)

    try:
        artwork = load_artwork_bytes(artwork_bytes, name)
        st.session_state["state"] = analyse(
            artwork.path,
            email_text,
            progress=progress,
            task_statement_change_count=change_count,
            artwork=artwork,
        )
        st.session_state["error"] = None
    except LLMError as exc:
        # Includes the "SDK not installed" case - an instruction, not a trace.
        st.session_state["error"] = str(exc)
    except MissingAPIKey as exc:
        # Not a bug - just an unconfigured key. Show the instruction, not a trace.
        st.session_state["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - friendly message, detail in expander
        st.session_state["error"] = (
            f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=3)}"
        )
    finally:
        progress_bar.empty()
    st.rerun()


if __name__ == "__main__":
    main()
