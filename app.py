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
  7. Later: upload the agency's revised artwork and check it against the
     brief (section 8) - every row done or missed, nothing protected changed

Nothing is final until the user has acted on every row. Rejected rows are
excluded from the brief but kept in the audit log.
"""

from __future__ import annotations

import base64
import html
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
from src.revision import VERDICT_LABELS, summary_line
from src.revision import to_dataframe as to_revision_dataframe
from src.stages.impact import coverage_report
from src.stages.pack_checks import CHECK_LABELS
from src.stages.qa import apply_answer, defer_question, skip_question
from src.stages.verify_revision import check_revision, compare_rounds

st.set_page_config(page_title="Artwork Revision Brief Assistant", layout="wide")

SAMPLE_EMAIL_PATH = SETTINGS.repo_root / "samples" / "email.txt"


# --------------------------------------------------------------------------
# Session helpers
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Toasts
# --------------------------------------------------------------------------
#
# A toast shown just before st.rerun() is lost: the rerun restarts the script
# and the message never reaches the browser. So actions QUEUE a toast in
# session state and the next run flushes it. That is also why feedback
# survives the rerun a button press causes.


# Streamlit's colour names, by outcome. The message itself is coloured, since
# st.toast has no tone of its own.
_TONE_COLOUR = {"ok": "green", "alert": "red", "warn": "orange", "info": None}


def queue_toast(
    message: str, icon: str = ":material/check_circle:", tone: str = "info"
) -> None:
    """Remember a message to show after the next rerun.

    `tone` colours it: ok (green) for something that succeeded, alert (red)
    for something that failed or was dropped, warn (orange) for something
    that needs attention. A reader should know the outcome from the colour
    before reading the words.
    """
    st.session_state.setdefault("_toasts", []).append((_tone_message(message, tone), icon))


def _tone_message(message: str, tone: str) -> str:
    """Wrap a message in Streamlit's colour markdown for its tone.

    Pure, so it can be tested on its own - the escaping matters, because a
    stray ']' inside the span would end the colour early and leak markup into
    the message.
    """
    colour = _TONE_COLOUR.get(tone)
    if not colour:
        return message
    safe = message.replace("[", "(").replace("]", ")")
    return f":{colour}[{safe}]"


def flush_toasts() -> None:
    """Show and clear any queued messages. Called once, early, each run."""
    for message, icon in st.session_state.pop("_toasts", []):
        st.toast(message, icon=icon)


def init_state() -> None:
    st.session_state.setdefault("_toasts", [])
    st.session_state.setdefault("artwork_page", 1)
    st.session_state.setdefault("state", None)
    st.session_state.setdefault("error", None)
    st.session_state.setdefault("finalised", None)
    st.session_state.setdefault("approved_reflow", False)
    st.session_state.setdefault("selected_row", None)
    st.session_state.setdefault("continue_with_open", False)
    # Section 8: the agency's revision and the result of checking it.
    for key in REVISION_KEYS:
        st.session_state.setdefault(key, None)


REVISION_KEYS = (
    "revision_report",
    "revised_artwork",
    "revision_name",
    "revision_highlight",
    "revision_error",
    "revision_rounds",
)


def reset() -> None:
    for key in ("state", "error", "finalised", "selected_row", "continue_with_open", *REVISION_KEYS):
        st.session_state[key] = None if key != "continue_with_open" else False
    st.session_state["artwork_page"] = 1
    st.session_state["_toasts"] = []


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------


def _docket_head() -> None:
    """The sidebar is a job bag: the artwork, the request, and the spec for
    one job. Print production hands work over in exactly that package, so the
    sidebar is labelled as one rather than as a generic settings panel."""
    st.markdown(
        '<div class="docket-head">'
        '<span class="docket-title">Job bag</span>'
        '<span class="docket-sub">artwork + change request</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def _step(number: int, label: str, mark: str = "", mark_kind: str = "quiet") -> None:
    """A numbered input step, with an optional status mark.

    Numbered because this genuinely is a sequence: there is no brief without
    an artwork and a request, in that order.
    """
    tag = f'<span class="mark {mark_kind}">{mark}</span>' if mark else ""
    st.markdown(
        f'<div class="step"><span class="step-no">{number}</span>'
        f'<span class="step-label">{label}</span>{tag}</div>',
        unsafe_allow_html=True,
    )


def _setup_warnings() -> None:
    """Anything that will make Analyse fail, said before it is pressed."""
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
        # "ANTHROPIC_API_KEY" to someone running on Gemini sends them to the
        # wrong console, and to a paid one at that.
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


def input_panel(analysed: bool) -> tuple[bytes | None, str, str, int, bool]:
    """The job bag: artwork in, change request in, Analyse.

    It lives in the main column until there is a brief to show, then moves to
    the sidebar - so the first screen is about getting started, and afterwards
    the whole width belongs to the work. Every widget is keyed, so its value
    survives the move.
    """
    if analysed:
        target = st.sidebar
    else:
        # Centred at a readable measure. Done with columns rather than a CSS
        # wrapper: Streamlit renders each element in its own container, so an
        # unclosed <div> does not wrap the elements that follow it.
        _, target, _ = st.columns([1, 3, 1])
    with target:
        _docket_head()
        _setup_warnings()

        # ---- 1. the artwork -------------------------------------------------
        # The heading is written AFTER the widget, because its status mark
        # depends on what the widget returns. A placeholder reserves the spot
        # so the label still reads above the thing it labels.
        artwork_head = st.empty()
        artwork_note = st.empty()
        upload = st.file_uploader(
            "Pack artwork",
            type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff"],
            help="A PDF with live text gives the strongest grounding check.",
            label_visibility="collapsed",
            key="artwork_upload",
        )
        with artwork_head:
            if upload is not None:
                _step(1, "Pack artwork", upload.name, "email")
            else:
                _step(1, "Pack artwork", "none yet", "pending")
        with artwork_note:
            if upload is not None:
                kind = (
                    "PDF — text layer checked on load"
                    if upload.name.lower().endswith(".pdf")
                    else "flat image — no text layer to verify against"
                )
                st.caption(f"{kind} · {len(upload.getvalue()) / 1024:,.0f} kB")

        # ---- 2. the change request -----------------------------------------
        request_head = st.empty()
        request_note = st.empty()

        default_email = ""
        use_sample = False
        if SAMPLE_EMAIL_PATH.exists():
            use_sample = st.checkbox(
                "Use the sample Berry Crunch email", value=True, key="use_sample_email"
            )
            if use_sample:
                default_email = SAMPLE_EMAIL_PATH.read_text(encoding="utf-8-sig")

        email_text = st.text_area(
            "Email text",
            value=default_email,
            height=170 if analysed else 230,
            label_visibility="collapsed",
            placeholder="Paste the product team's email here...",
            key="email_text_input",
        )

        # Tucked away: a second full dropzone next to the first one is a lot of
        # furniture for the less common path.
        with st.expander("Upload a .txt instead"):
            email_upload = st.file_uploader(
                "Email file", type=["txt"], label_visibility="collapsed",
                key="email_upload",
            )
        if email_upload is not None:
            email_text = email_upload.getvalue().decode("utf-8-sig")

        with request_head:
            if email_text.strip():
                _step(2, "Change request", f"{len(email_text.split())} words", "email")
            else:
                _step(2, "Change request", "none yet", "pending")
        with request_note:
            if email_text.strip():
                source = (
                    email_upload.name
                    if email_upload is not None
                    else ("sample Berry Crunch email" if use_sample else "pasted text")
                )
                st.caption(source)

        # ---- the action, right after the things it acts on ------------------
        st.markdown('<div class="docket-rule"></div>', unsafe_allow_html=True)
        ready = upload is not None and bool(email_text.strip())
        analyse_clicked = st.button(
            "Analyse" if not analysed else "Analyse again",
            type="primary",
            width="stretch",
            disabled=not ready,
            help=(
                "Read the artwork, work out every change, and draft the brief."
                if ready
                else "Add the pack artwork and the change request first."
            ),
            key="analyse_button",
        )
        st.markdown(
            '<div class="docket-note">'
            + (
                "About five model calls, 30-90 seconds."
                if ready
                else "Waiting for the artwork and the change request."
            )
            + "</div>",
            unsafe_allow_html=True,
        )

        # ---- the spec: real settings, out of the way until wanted -----------
        with st.expander("Brief settings"):
            change_count = st.number_input(
                "Changes stated in the task brief",
                min_value=0,
                max_value=20,
                value=3,
                key="change_count",
                help=(
                    "The problem statement says 'three changes'. The assistant "
                    "compares this with what the email actually contains and asks "
                    "you to confirm the grouping."
                ),
            )
            st.session_state["approved_reflow"] = st.checkbox(
                "Designers may re-flow the layout after a removal",
                value=False,
                key="reflow_checkbox",
                help=(
                    "Changes removal wording from 'Remove' to "
                    "'Remove (leave no gap; re-flow layout as needed)'."
                ),
            )

        with st.expander("Run configuration"):
            st.json(SETTINGS.describe())

        if analysed and st.button("Start over", width="stretch", key="start_over"):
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
            width="stretch",
            hide_index=True,
        )


def show_pack_checks(report, what: str) -> None:
    """Arithmetic and consistency checks on the printed text of one artwork.

    `what` names the artwork ("the pack", "the revision"). Opened by default
    when something does not add up, so a finding is never hidden.
    """
    count = len(report.findings)
    label = f"Pack checks on {what} - " + (
        f"{count} thing(s) do not add up" if count else "everything adds up"
    )
    with st.expander(label, expanded=bool(count), icon=":material/calculate:"):
        st.caption(
            "Arithmetic and consistency checks on the printed text - no model call. "
            "A finding is reported with the numbers that prove it, never fixed: "
            "it goes to the brief's open items for the product team."
        )
        for note in report.notes:
            st.info(note)
        if report.checks_run:
            st.caption(
                "Checked: " + ", ".join(CHECK_LABELS.get(n, n) for n in report.checks_run)
            )
        for finding in report.findings:
            st.warning(
                f"{finding.detail}  \nPage {finding.page}.",
                title=finding.title,
                icon=":material/error:",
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
            # Rendered rather than st.code: a code block does not wrap, so long
            # evidence was clipped at the right edge - and this is a quotation
            # from the email or the pack, not code.
            st.markdown(
                f'<div class="evidence">{html.escape(question.evidence)}</div>',
                unsafe_allow_html=True,
            )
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
        if b.button("Skip - mark 'to be supplied'", key=f"skip_{question.id}",
                    width="stretch"):
            skip_question(state, question.id)
            queue_toast(
                f"{question.id} skipped - affected rows marked 'to be supplied'",
                ":material/skip_next:",
                tone="warn",
            )
            st.rerun()
        if c.button("Ask me later", key=f"later_{question.id}",
                    width="stretch"):
            defer_question(state, question.id)
            queue_toast(
                f"{question.id} deferred - listed as an open item",
                ":material/schedule:",
                tone="warn",
            )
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
            queue_toast(
                f"{question_id}: that answer disagrees with the email - nothing was "
                f"overwritten. Please confirm which to follow.",
                ":material/warning:",
                tone="warn",
            )
        else:
            updated = len(result.row_updates)
            queue_toast(
                f"{question_id} answered"
                + (f" - {updated} row{'s' if updated != 1 else ''} updated" if updated else ""),
                ":material/check_circle:",
                tone="ok",
            )
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        queue_toast(f"Could not apply that answer: {exc}", ":material/error:", tone="alert")
    st.rerun()


def locate_on_artwork(state, row) -> None:
    """Point the artwork pane at a row's element, and always say what happened.

    The old button silently did nothing whenever the element had no
    coordinates - an illustration, or any element on a flat image - which made
    it look broken. Now every outcome gets a message.
    """
    element = state.inventory.by_id(row.element_id)
    st.session_state["selected_row"] = row.id

    if element is None:
        queue_toast(f"{row.id}: no artwork element recorded", ":material/error:", tone="alert")
        return

    st.session_state["artwork_page"] = element.page

    if element.bbox:
        queue_toast(
            f"{row.id} highlighted on page {element.page} - {element.location}",
            ":material/my_location:",
            tone="info",
        )
    elif state.artwork and not state.artwork.has_live_text:
        queue_toast(
            f"{row.id}: this artwork is a flat image with no text layer, so exact "
            f"coordinates are not available. Location: {element.location}",
            ":material/info:",
            tone="warn",
        )
    else:
        queue_toast(
            f"{row.id} has no coordinates (it is "
            f"{'an illustration' if element.kind == 'image' else 'not matched in the text layer'}). "
            f"Location: {element.location}",
            ":material/info:",
            tone="warn",
        )


def show_artwork(state) -> None:
    """Artwork preview, with the selected row's element boxed in red."""
    if not state.artwork:
        return

    pages = state.artwork.pages
    page_numbers = [p.number for p in pages]

    # A row's "Show on artwork" sets this, so the right page is already shown.
    wanted = st.session_state.get("artwork_page", 1)
    if wanted not in page_numbers:
        wanted = page_numbers[0]

    if len(pages) > 1:
        wanted = st.selectbox(
            "Artwork page",
            page_numbers,
            index=page_numbers.index(wanted),
            format_func=lambda n: f"Page {n}",
            label_visibility="collapsed",
        )
        st.session_state["artwork_page"] = wanted

    page = next(p for p in pages if p.number == wanted)
    image_bytes = _decode_page(page.png_base64)

    row_id = st.session_state.get("selected_row")
    row = state.row(row_id) if row_id else None
    element = state.inventory.by_id(row.element_id) if row else None

    highlighted = False
    if (
        element
        and element.bbox
        and element.page == page.number
        and page.width_pt
        and page.height_pt
    ):
        image_bytes = _highlight_cached(
            image_bytes, page.width_pt, page.height_pt, tuple(element.bbox)
        )
        highlighted = True

    if row is not None:
        banner, clear = st.columns([4, 1])
        with banner:
            if highlighted:
                st.success(f"**{row.id}** - {row.element}", icon=":material/my_location:")
            else:
                st.info(
                    f"**{row.id}** - {row.element}  \n"
                    f"No box to draw; location: {row.location}",
                    icon=":material/info:",
                )
        with clear:
            if st.button("Clear", key="clear_highlight", width="stretch"):
                st.session_state["selected_row"] = None
                st.rerun()
    else:
        st.caption(
            "Press **Show on artwork** on any row below to box it here."
        )

    st.image(image_bytes, width="stretch")


@st.cache_data(show_spinner=False, max_entries=16)
def _decode_page(png_base64: str) -> bytes:
    """Base64 -> PNG bytes, cached.

    Streamlit reruns the whole script on every click, and the artwork is a
    multi-megabyte image. Decoding it afresh each time is the single biggest
    cause of the UI feeling sluggish, and the result never changes.
    """
    return base64.b64decode(png_base64)


@st.cache_data(show_spinner=False, max_entries=32)
def _highlight_cached(
    image_bytes: bytes, width_pt: float, height_pt: float, bbox: tuple[float, ...]
) -> bytes:
    """Cached wrapper: the same row highlighted twice costs nothing the second time."""
    return _highlight_image(image_bytes, width_pt, height_pt, list(bbox))


def _highlight_image(
    image_bytes: bytes, width_pt: float, height_pt: float, bbox: list[float]
) -> bytes:
    """Draw a box around a bbox given in PDF points, on the rendered PNG."""
    from PIL import Image, ImageDraw

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    scale_x = image.width / width_pt
    scale_y = image.height / height_pt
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

    # A proof is signed off, amended or dropped - the words a production person
    # already uses - rather than "accepted / edited / rejected".
    stamp_for = {
        "pending": ("waiting", "Not signed off"),
        "accepted": ("signed", "Signed off"),
        "edited": ("amended", "Amended"),
        "rejected": ("dropped", "Dropped"),
    }

    bulk1, bulk2, _ = st.columns([1, 1, 3])
    if bulk1.button("Sign off all", width="stretch",
                    help="Accept every row not yet decided."):
        count = len(state.unreviewed_rows())
        for row in state.unreviewed_rows():
            state.accept_row(row.id)
        queue_toast(
            f"{count} row{'s' if count != 1 else ''} signed off" if count
            else "Nothing left to review",
            ":material/done_all:" if count else ":material/info:",
            tone="ok" if count else "info",
        )
        st.rerun()
    if bulk2.button("Reset", width="stretch",
                    help="Set every row back to not-yet-signed-off."):
        for row in state.rows:
            row.status = "pending"
        state.log("user", "reset-review")
        queue_toast("All decisions cleared", ":material/restart_alt:", tone="info")
        st.rerun()

    for row in state.rows:
        stamp_class, stamp_text = stamp_for[row.status]
        # The status is in the key, so CSS can colour the whole card by it.
        # Streamlit gives every keyed element a `st-key-<key>` class.
        with st.container(border=True, key=f"rowcard_{row.status}_{row.id}"):
            # Full-width ink strip: the row's provenance, in process ink.
            st.markdown(
                f'<div class="ink-strip {row.origin}"></div>'
                f'<span class="prov-{row.origin}" hidden></span>',
                unsafe_allow_html=True,
            )
            head, badges = st.columns([3, 1])
            with head:
                st.markdown(
                    f'<span class="row-head"><span class="row-ref">{row.id}</span>'
                    f"{row.element}</span>",
                    unsafe_allow_html=True,
                )
                marks = []
                if row.origin == "implied":
                    marks.append(
                        '<span class="mark implied">not in the email</span>'
                    )
                else:
                    marks.append('<span class="mark email">from the email</span>')
                if row.pending_item:
                    marks.append('<span class="mark pending">awaiting GS1</span>')
                elif row.needs_confirmation:
                    marks.append('<span class="mark pending">needs a value</span>')
                marks.append(
                    '<span class="mark quiet">read from artwork</span>'
                    if row.verified_on_artwork
                    else '<span class="mark pending">not matched in artwork text</span>'
                )
                st.markdown("".join(marks), unsafe_allow_html=True)
            with badges:
                st.markdown(
                    f'<div style="text-align:right">'
                    f'<span class="stamp {stamp_class}">{stamp_text}</span></div>',
                    unsafe_allow_html=True,
                )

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

            a, b, c, d = st.columns(4)
            # Deliberately NOT type="primary": that paints a solid cyan fill,
            # and a green label on a blue button is neither green nor legible.
            # The outcome colours below own these two buttons completely.
            if a.button(
                "Accept",
                key=f"acc_{row.id}",
                width="stretch",
                help="Keep this row in the brief, with any edits above.",
            ):
                changed = _save_edits(state, row.id)
                state.accept_row(row.id)
                queue_toast(
                    f"{row.id} signed off" + (" with your edits" if changed else ""),
                    ":material/check_circle:",
                    tone="ok",
                )
                st.rerun()
            if b.button(
                "Save edits",
                key=f"sav_{row.id}",
                width="stretch",
                help="Keep your changes without deciding on the row yet.",
            ):
                changed = _save_edits(state, row.id)
                queue_toast(
                    f"{row.id} saved" if changed else f"{row.id}: nothing changed",
                    ":material/save:" if changed else ":material/info:",
                    tone="ok" if changed else "info",
                )
                st.rerun()
            if c.button(
                "Reject",
                key=f"rej_{row.id}",
                width="stretch",
                help="Drop this row from the brief. It stays in the audit log.",
            ):
                state.reject_row(row.id, reason="rejected in review")
                queue_toast(
                    f"{row.id} dropped - excluded from the brief",
                    ":material/block:",
                    tone="alert",
                )
                st.rerun()
            if d.button(
                "Show on artwork",
                key=f"loc2_{row.id}",
                width="stretch",
                help=(
                    "Draw a red box around this element on the artwork image, "
                    "so you can see exactly what the designer must change."
                ),
            ):
                locate_on_artwork(state, row)
                st.rerun()


def _save_edits(state, row_id: str) -> bool:
    """Copy the widget values back into the row. True if anything changed."""
    row = state.row(row_id)
    before = (row.new_value, row.location, row.reason) if row else None
    for field, key in (
        ("new_value", f"new_{row_id}"),
        ("location", f"loc_{row_id}"),
        ("reason", f"rea_{row_id}"),
    ):
        if key in st.session_state:
            state.edit_row(row_id, field, st.session_state[key])
    after = (row.new_value, row.location, row.reason) if row else None
    return before != after


def show_protect_and_open(state) -> None:
    brief = build_brief(
        state,
        approved_reflow=st.session_state["approved_reflow"],
        include_unreviewed=True,
    )

    st.subheader("5. Do NOT change")
    st.caption("The designer must leave these exactly as they are.")
    if brief.do_not_change:
        st.dataframe(protect_to_dataframe(brief), width="stretch", hide_index=True)
    else:
        st.info("Nothing recorded as protected yet.")

    st.subheader("6. Open items")
    if brief.open_items:
        st.dataframe(open_items_to_dataframe(brief), width="stretch", hide_index=True)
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
        queue_toast(
            f"Brief finalised - {len(brief.rows)} rows exported in 4 formats",
            ":material/task_alt:",
            tone="ok",
        )
        st.rerun()

    finalised = st.session_state.get("finalised")
    if finalised:
        st.success("Brief finalised.")
        brief = build_brief(state, approved_reflow=st.session_state["approved_reflow"])
        st.dataframe(rows_to_records(brief), width="stretch", hide_index=True)

        cols = st.columns(len(finalised))
        for index, (kind, path) in enumerate(finalised.items()):
            with open(path, "rb") as handle:
                cols[index].download_button(
                    f"Download {kind.upper()}",
                    data=handle.read(),
                    file_name=path.rsplit("/", 1)[-1],
                    width="stretch",
                )

        if state.rejected_rows():
            with st.expander(f"{len(state.rejected_rows())} rejected row(s) - audit log"):
                st.dataframe(
                    [
                        {"row": r.id, "element": r.element, "current": r.current_value}
                        for r in state.rejected_rows()
                    ],
                    width="stretch",
                    hide_index=True,
                )

        with st.expander("Full audit log"):
            st.dataframe(
                [entry.model_dump() for entry in state.audit],
                width="stretch",
                hide_index=True,
            )


# --------------------------------------------------------------------------
# 8. Check the agency's revision
# --------------------------------------------------------------------------
#
# Once the brief is out, the agency sends back a revised artwork. This section
# checks it against the brief with plain text matching (no model call, no API
# key): every row done or missed, every "Do not change" item left alone.

# Verdicts that need the user's attention, and the ink that marks them.
ATTENTION_MARK = {"missed": "pending", "partly_done": "pending", "changed": "implied"}


def run_revision_check(state, data: bytes, name: str) -> None:
    """Read the revised artwork, check it against the finalised brief, remember the result."""
    try:
        revised = load_artwork_bytes(data, name)
    except Exception as exc:  # noqa: BLE001 - a bad upload gets a message, not a trace
        st.session_state["revision_error"] = f"Could not read {name}: {exc}"
        return

    brief = build_brief(state, approved_reflow=st.session_state["approved_reflow"])
    report = check_revision(brief, state.artwork, revised)
    st.session_state["revision_report"] = report
    # Every check is one round; keep them all so round N can be compared with N-1.
    rounds = st.session_state.get("revision_rounds") or []
    rounds.append({"name": name, "report": report})
    st.session_state["revision_rounds"] = rounds
    st.session_state["revised_artwork"] = revised
    st.session_state["revision_name"] = name
    st.session_state["revision_highlight"] = None
    st.session_state["revision_error"] = None
    state.log("user", "check_revision", detail=f"{name}: {summary_line(report)}")

    # Unrequested text changes need the user's eye as much as a missed row.
    problems = len(report.problems()) + len(report.unrequested)
    if problems:
        queue_toast(f"Revision checked - {problems} item(s) need attention", ":material/warning:")
    else:
        queue_toast("Revision checked - it matches the brief", ":material/task_alt:")


def show_revised_page(revised, highlight: dict | None) -> None:
    """The revised artwork, with the selected leftover text boxed in red."""
    page_number = highlight["page"] if highlight else revised.pages[0].number
    page = next((p for p in revised.pages if p.number == page_number), revised.pages[0])
    image_bytes = _decode_page(page.png_base64)
    if highlight and page.width_pt and page.height_pt:
        image_bytes = _highlight_cached(
            image_bytes, page.width_pt, page.height_pt, tuple(highlight["bbox"])
        )
        alt = f"Revised artwork, page {page.number}, with {highlight['label']} boxed in red"
    else:
        alt = f"Revised artwork, page {page.number}"
    st.image(image_bytes, width="stretch", alt=alt)


def show_unrequested(report) -> None:
    """Text the agency added or removed although no brief row asked for it."""
    changes = report.unrequested
    label = "Changes nobody asked for - " + (f"{len(changes)} found" if changes else "none")
    with st.expander(label, expanded=bool(changes), icon=":material/difference:"):
        st.caption(
            "Every word added or removed in the revision that no brief row, and no "
            "Do-not-change item, explains. Line breaks are ignored."
        )
        if not changes:
            st.success("Every text change in the revision is explained by the brief.")
        for index, change in enumerate(changes):
            with st.container(border=True):
                st.markdown(
                    f'<span class="mark implied">{change.kind}</span>'
                    f'<span class="row-ref">page {change.page}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="evidence">{html.escape(change.context or change.text)}</div>',
                    unsafe_allow_html=True,
                )
                # Added text is on the revision, so it can be boxed there.
                if change.kind == "added" and change.bbox and st.button(
                    "Show on revision", icon=":material/my_location:", key=f"unrequested_show_{index}"
                ):
                    st.session_state["revision_highlight"] = {
                        "page": change.page,
                        "bbox": change.bbox,
                        "label": f"added text {change.text!r}",
                    }
                    queue_toast(f"Added text boxed on page {change.page} of the revision", ":material/my_location:")
                    st.rerun()


def show_picture_changes(report) -> None:
    """Areas outside the text whose pixels changed: pictures, barcode bars."""
    if not report.pictures_compared:
        st.caption(
            "Pictures were not compared: the two files cannot be matched pixel for pixel "
            "(different page sizes or a missing render)."
        )
        return
    changes = report.picture_changes
    label = "Picture changes - " + (f"{len(changes)} area(s)" if changes else "none")
    with st.expander(label, expanded=bool(changes), icon=":material/image:"):
        st.caption(
            "Areas outside all text where the revision's pixels differ from the original's. "
            "This says where something changed, not what - look at each one."
        )
        if not changes:
            st.success("No picture changed anywhere outside the text.")
        for index, change in enumerate(changes):
            if st.button(
                f"Show area {index + 1} (page {change.page})",
                icon=":material/my_location:",
                key=f"picture_show_{index}",
            ):
                st.session_state["revision_highlight"] = {
                    "page": change.page,
                    "bbox": change.bbox,
                    "label": f"picture area {index + 1}",
                }
                queue_toast(f"Picture area {index + 1} boxed on the revision", ":material/my_location:")
                st.rerun()


def show_round_comparison(previous: dict, current: dict, number: int) -> None:
    """What this round fixed, left open and broke, compared with the last one."""
    comparison = compare_rounds(previous["report"], current["report"])
    with st.container(border=True):
        st.markdown(f"**Round {number} compared with round {number - 1}** ({previous['name']})")
        fixed, still, new = st.columns(3)
        for column, title, labels, icon in (
            (fixed, "Fixed", comparison.fixed, ":material/check_circle:"),
            (still, "Still open", comparison.still_open, ":material/pending:"),
            (new, "New this round", comparison.new_problems, ":material/error:"),
        ):
            with column:
                st.markdown(f"{icon} **{title} ({len(labels)})**")
                for label in labels:
                    st.caption(label)


def show_revision_check(state) -> None:
    """Section 8: upload the agency's revision and check it against the brief."""
    if not st.session_state.get("finalised"):
        return

    st.subheader("8. Check the agency's revision")
    st.caption(
        "When the agency sends the revised artwork back, check it against this brief. "
        "Plain text matching on the file's text layer - no model call, no API key."
    )

    upload = st.file_uploader(
        "Revised artwork from the agency",
        type=["pdf", "png", "jpg", "jpeg"],
        key="revised_upload",
    )
    if st.button(
        "Check the revision",
        type="primary",
        icon=":material/fact_check:",
        disabled=upload is None,
        key="check_revision",
    ):
        run_revision_check(state, upload.getvalue(), upload.name)
        st.rerun()

    if st.session_state.get("revision_error"):
        st.error(st.session_state["revision_error"])

    report = st.session_state.get("revision_report")
    if report is None:
        return

    rounds = st.session_state.get("revision_rounds") or []
    st.markdown(f"**Round {len(rounds)}:** {st.session_state.get('revision_name', '')}")
    if len(rounds) > 1:
        show_round_comparison(rounds[-2], rounds[-1], len(rounds))
    st.caption(summary_line(report))
    if not report.revised_has_live_text:
        st.warning(
            "This file has no live text layer (a flat image), so nothing could be "
            "matched as text. Every item needs checking by eye.",
            title="Flat image",
        )

    problems = report.problems()
    if problems:
        st.warning(
            "These do not match the brief. Send them back to the agency.",
            title=f"{len(problems)} item(s) need attention",
        )
        for index, check in enumerate(problems):
            label = getattr(check, "row_id", "") or "Do not change"
            with st.container(border=True):
                mark = ATTENTION_MARK.get(check.verdict, "quiet")
                st.markdown(
                    f'<div class="ink-strip {"open" if mark == "pending" else "implied"}"></div>'
                    f'<span class="mark {mark}">{html.escape(VERDICT_LABELS[check.verdict])}</span>'
                    f'<span class="row-head"><span class="row-ref">{html.escape(label)}</span>'
                    f"{html.escape(check.element)}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="evidence">{html.escape(check.evidence)}</div>',
                    unsafe_allow_html=True,
                )
                leftovers = getattr(check, "old_value_hits", [])
                if leftovers and st.button(
                    "Show on revision",
                    icon=":material/my_location:",
                    key=f"revision_show_{index}",
                ):
                    hit = leftovers[0]
                    st.session_state["revision_highlight"] = {
                        "page": hit.page,
                        "bbox": hit.bbox,
                        "label": f"{label} {check.element}",
                    }
                    queue_toast(
                        f"{label}: leftover text boxed on page {hit.page} of the revision",
                        ":material/my_location:",
                    )
                    st.rerun()
    elif report.unrequested:
        st.info(
            "Every brief item that can be checked as text matches, but the agency "
            "also changed text nobody asked for - see below.",
            title="The brief items match",
        )
    else:
        st.success(
            "Every item that can be checked as text matches the brief.",
            title="The revision matches the brief",
        )

    show_unrequested(report)
    show_picture_changes(report)
    show_pack_checks(report.pack_checks, "the revision")

    st.dataframe(
        to_revision_dataframe(report),
        hide_index=True,
        alt="Every brief row and protected item with its verdict against the revised artwork",
    )
    st.download_button(
        "Download the check (CSV)",
        data=to_revision_dataframe(report).to_csv(index=False),
        file_name="revision_check.csv",
        mime="text/csv",
        icon=":material/download:",
        key="download_revision_check",
    )

    revised = st.session_state.get("revised_artwork")
    if revised is not None:
        with st.expander("Revised artwork", expanded=bool(st.session_state.get("revision_highlight"))):
            show_revised_page(revised, st.session_state.get("revision_highlight"))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Styling - "press proof"
# --------------------------------------------------------------------------
#
# The visual language is a press proof sheet, because that is what the user is
# actually doing: signing off artwork changes before they go to print.
#
# The four process inks do real work here. A row's left edge is inked by where
# the change CAME FROM - cyan for what the email asked for, magenta for what
# the assistant found on the pack that the email never mentioned. That
# distinction is the whole point of the tool, so it gets the loudest ink and
# everything else stays in key.
#
# Every rule below is cosmetic and defensive: Streamlit's internal DOM changes
# between versions, so if a selector stops matching the app still works, it
# just looks plainer.

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    /* Process inks: these say where a change CAME FROM. */
    --ink-cyan: #0090C8;
    --ink-magenta: #C8005F;
    --ink-yellow: #E8A600;
    /* Outcome colours: these say what HAPPENED to it. Kept distinct from the
       inks, because magenta was previously doing both jobs - marking an
       implied change and marking a dropped one - which is two meanings for
       one colour. */
    --ok: #1C7A4A;
    --alert: #C0362C;
    --rule: color-mix(in srgb, currentColor 16%, transparent);
    --sheet: color-mix(in srgb, currentColor 4%, transparent);
}

/* --- Proof slug: the technical marks printed in a pack's trim area ------- */
.proof-slug {
    display: flex; justify-content: space-between; align-items: baseline;
    gap: 1rem; flex-wrap: wrap; padding: 0 0 0.5rem;
    border-bottom: 1.5px solid var(--rule);
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 0.74rem; letter-spacing: 0.02em; opacity: 0.72;
}
.proof-slug .job { font-weight: 500; }

/* --- Colour bar: the control strip printed on every press sheet ----------
   One patch per brief row, inked in as each is signed off. Progress and
   press-room reference in the same object. */
.colour-bar { display: flex; gap: 2px; margin: 0.85rem 0 0.4rem; height: 15px; }
.colour-bar .patch {
    flex: 1 1 0; min-width: 3px; border: 1px solid var(--rule);
    background: transparent; transition: background-color 140ms ease;
}
.colour-bar .patch.done { background: currentColor; border-color: currentColor; }
.colour-bar .patch.done.email { background: var(--ink-cyan); border-color: var(--ink-cyan); }
.colour-bar .patch.done.implied { background: var(--ink-magenta); border-color: var(--ink-magenta); }
.colour-bar .patch.dropped {
    /* Struck through in red: dropped, not merely unreviewed. */
    background: repeating-linear-gradient(135deg,
        var(--alert) 0 2px, transparent 2px 4px);
    border-color: var(--alert);
    opacity: 0.6;
}

.bar-caption {
    display: flex; justify-content: space-between;
    font-size: 0.78rem; opacity: 0.72; margin-bottom: 0.3rem;
}
.bar-caption .tally { font-family: 'IBM Plex Mono', monospace; }

/* --- Row cards: an ink strip across the top, in the provenance colour ----
   Drawn in our own markup rather than by styling Streamlit's container: the
   container's test id changes between Streamlit versions, and a rule keyed to
   it silently stops applying. This cannot. */
.ink-strip {
    height: 3px;
    width: 100%;
    margin: 0 0 0.55rem;
    border-radius: 1px;
}
.ink-strip.email   { background: var(--ink-cyan); }
.ink-strip.implied { background: var(--ink-magenta); }
.ink-strip.open    { background: var(--ink-yellow); }

div[data-testid="stVerticalBlock"]:has(> div .ink-strip) { gap: 0.4rem; }

/* --- Marks: small inline tags carrying provenance and state ------------- */
.mark {
    display: inline-block; font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem; line-height: 1.5; padding: 0.05rem 0.4rem;
    border: 1px solid currentColor; border-radius: 2px;
    margin-right: 0.3rem; white-space: nowrap;
}
.mark.email   { color: var(--ink-cyan); }
.mark.implied { color: var(--ink-magenta); }
.mark.pending { color: var(--ink-yellow); }
.mark.quiet   { opacity: 0.55; }

/* The sign-off mark: a proof stamp, double-ruled like the real thing. */
.stamp {
    display: inline-block; white-space: nowrap; font-size: 0.72rem; letter-spacing: 0.05em;
    padding: 0.1rem 0.5rem; border: 1.5px double currentColor; border-radius: 2px;
}
.stamp.signed  { color: var(--ok); }
.stamp.amended { color: var(--ink-cyan); }
.stamp.dropped { color: var(--alert); }
.stamp.waiting { opacity: 0.45; }

.row-head { font-weight: 600; font-size: 1rem; letter-spacing: -0.005em; }
.row-ref {
    font-family: 'IBM Plex Mono', monospace; opacity: 0.5;
    font-weight: 400; margin-right: 0.45rem;
}

/* --- Transcribed artwork text is set in mono -----------------------------
   Not a flourish: that text is a verbatim reading of what is physically
   printed on the pack, and the typeface says "do not paraphrase this". */
div[data-testid="stTextArea"] textarea {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 0.82rem; line-height: 1.5;
}

/* --- The sidebar as a job bag -------------------------------------------
   Print production hands work over as a docket: the artwork, the request and
   the spec for one job. The sidebar holds exactly that, so it is labelled and
   ruled like one rather than styled as a settings panel. */
.docket-head {
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 0.5rem; padding-bottom: 0.45rem; margin-bottom: 0.9rem;
    border-bottom: 2px solid currentColor;
}
.docket-title {
    font-weight: 700; font-size: 1.05rem; letter-spacing: -0.015em;
}
.docket-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.66rem; opacity: 0.6; text-align: right;
}

.step {
    display: flex; align-items: center; gap: 0.5rem;
    margin: 0.15rem 0 0.1rem; flex-wrap: wrap;
}
.step-no {
    display: inline-flex; align-items: center; justify-content: center;
    width: 1.15rem; height: 1.15rem; flex: 0 0 auto;
    border: 1px solid currentColor; border-radius: 50%;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem;
    opacity: 0.75;
}
.step-label { font-weight: 600; font-size: 0.88rem; }
.step .mark { margin-left: auto; margin-right: 0; }

.docket-rule {
    height: 0; border-top: 1px solid var(--rule);
    margin: 1.1rem 0 0.9rem;
}
.docket-note {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.66rem; opacity: 0.55;
    text-align: center; margin: 0.35rem 0 0.2rem;
}

/* The stock dropzone is a tall dashed slab that dominates a narrow sidebar. */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    padding: 0.55rem 0.7rem;
    min-height: 0;
    border-radius: 3px;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] {
    font-size: 0.7rem;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small {
    font-size: 0.66rem; opacity: 0.65;
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] svg {
    width: 1rem; height: 1rem;
}
section[data-testid="stSidebar"] textarea {
    font-size: 0.76rem; line-height: 1.45;
}
section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem;
}
section[data-testid="stSidebar"] details summary { font-size: 0.85rem; }

/* --- Chrome --------------------------------------------------------------*/
div[data-testid="stToastContainer"] {
    top: auto !important; bottom: 1.25rem !important;
    right: 1.25rem !important; left: auto !important;
}
/* Evidence: a quotation from the email or the pack, set in the same mono as
   transcribed artwork text, and wrapped rather than clipped. */
.evidence {
    font-family: 'IBM Plex Mono', ui-monospace, monospace;
    font-size: 0.78rem; line-height: 1.55;
    padding: 0.5rem 0.7rem; margin: 0.15rem 0 0.5rem;
    border-left: 2px solid var(--rule);
    background: var(--sheet);
    white-space: pre-wrap; word-break: break-word;
    opacity: 0.85;
}

h1 { letter-spacing: -0.025em; font-weight: 700; }
h2, h3 { letter-spacing: -0.012em; }
div[data-testid="stHorizontalBlock"] button { white-space: nowrap; }

/* --- Action buttons wear the colour of what they do ----------------------
   Solid fills, not tinted outlines: these are the two decisions the whole
   review turns on, and they have to be unmistakable at a glance. Keyed to
   Streamlit's `st-key-<key>` classes, which follow the real widget keys
   rather than an nth-child position that drifts when the layout changes. */
[class*="st-key-acc_"] button,
[class*="st-key-rej_"] button {
    color: #FFFFFF !important;
    border: none !important;
    font-weight: 600;
}
[class*="st-key-acc_"] button { background: var(--ok) !important; }
[class*="st-key-acc_"] button:hover,
[class*="st-key-acc_"] button:focus {
    background: color-mix(in srgb, var(--ok) 82%, #000) !important;
    color: #FFFFFF !important;
}
[class*="st-key-rej_"] button { background: var(--alert) !important; }
[class*="st-key-rej_"] button:hover,
[class*="st-key-rej_"] button:focus {
    background: color-mix(in srgb, var(--alert) 82%, #000) !important;
    color: #FFFFFF !important;
}
/* Streamlit paints focus and active states in its own primary colour, which
   would put a blue ring around a green button. */
[class*="st-key-acc_"] button:active,
[class*="st-key-rej_"] button:active,
[class*="st-key-acc_"] button:focus-visible,
[class*="st-key-rej_"] button:focus-visible {
    box-shadow: none !important;
    outline: 2px solid currentColor !important;
    outline-offset: 2px;
}
[class*="st-key-loc2_"] button:hover {
    color: var(--ink-cyan) !important;
    border-color: var(--ink-cyan) !important;
}

/* --- A decided row is coloured all the way through -----------------------
   The ink strip along the top says where the change came from; the card
   itself says what was decided about it. Two different facts, two surfaces. */
[class*="st-key-rowcard_accepted_"],
[class*="st-key-rowcard_edited_"] {
    background: color-mix(in srgb, var(--ok) 9%, transparent) !important;
    border-color: color-mix(in srgb, var(--ok) 55%, transparent) !important;
}
[class*="st-key-rowcard_rejected_"] {
    background: color-mix(in srgb, var(--alert) 9%, transparent) !important;
    border-color: color-mix(in srgb, var(--alert) 55%, transparent) !important;
}
/* A dropped row is struck through: it is not going in the brief. */
[class*="st-key-rowcard_rejected_"] .row-head { text-decoration: line-through; opacity: 0.65; }

/* Alerts in the outcome colours rather than Streamlit's defaults. */
div[data-testid="stAlertContainer"] { border-radius: 3px; }

/* Keep the proof in view while the change list scrolls past it. */
@media (min-width: 1200px) {
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:last-child {
        position: sticky; top: 3.5rem; align-self: flex-start;
        max-height: calc(100vh - 4.5rem); overflow-y: auto;
    }
}
@media (prefers-reduced-motion: reduce) { .colour-bar .patch { transition: none; } }
</style>
"""


def proof_slug(state) -> None:
    """The technical marks a pack carries in its trim area, as a page header.

    Real artwork prints a slug line - job, SKU, version, "do not scale" - in
    the area that gets trimmed off. Reusing it here tells a production person
    what they are looking at, in a form they already read every day.
    """
    from datetime import date

    pack = state.pack_size or "pack size tbc"
    product = (state.product or "Berry Crunch").split(" - ")[-1]
    st.markdown(
        f'<div class="proof-slug">'
        f'<span class="job">{product} &nbsp;·&nbsp; {pack} &nbsp;·&nbsp; revision brief v1</span>'
        f"<span>{date.today():%d.%m.%Y} &nbsp;·&nbsp; for the design agency, not for print</span>"
        f"</div>",
        unsafe_allow_html=True,
    )


def colour_bar(state) -> None:
    """A press colour-control strip standing in for a progress bar.

    One patch per brief row, inked when the row is signed off and tinted by
    where the change came from, so progress and provenance read at once.
    """
    patches = []
    for row in state.rows:
        classes = ["patch"]
        if row.status == "rejected":
            classes.append("dropped")
        elif row.status in ("accepted", "edited"):
            classes += ["done", row.origin]
        patches.append(f'<span class="{" ".join(classes)}"></span>')

    reviewed = len(state.rows) - len(state.unreviewed_rows())
    total = len(state.rows)
    open_questions = len([q for q in state.questions if q.state == "open"])

    left = (
        "Every change signed off"
        if total and reviewed == total
        else f"{reviewed} of {total} changes signed off"
    )
    tally = [f"{len(state.unchanged)} protected"]
    if open_questions:
        tally.insert(0, f"{open_questions} question{'s' if open_questions != 1 else ''} open")

    st.markdown(
        f'<div class="colour-bar">{"".join(patches)}</div>'
        f'<div class="bar-caption"><span>{left}</span>'
        f'<span class="tally">{" · ".join(tally)}</span></div>',
        unsafe_allow_html=True,
    )


def ink_key() -> None:
    """What the inks mean. Shown once, so the colour is readable."""
    st.markdown(
        '<div style="font-size:0.76rem;opacity:0.72;margin-bottom:0.35rem">'
        '<span class="mark email">from the email</span>'
        '<span class="mark implied">found on the pack</span>'
        '<span class="mark pending">still open</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    init_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    # Show anything queued by the action that caused this rerun.
    flush_toasts()

    st.title("Artwork Revision Brief Assistant")
    if st.session_state.get("state") is None:
        # Only before a run: once there is a brief on screen, the slug line and
        # colour bar say what this is, and the blurb is just in the way.
        st.markdown(
            '<p style="max-width:62ch;opacity:0.78">Reads a product-team email and '
            "the pack artwork, finds everything that must change — including what the "
            "email never mentions — asks when unsure, and produces a brief for the "
            "design agency with a source on every row.</p>",
            unsafe_allow_html=True,
        )

    analysed = st.session_state.get("state") is not None
    artwork_bytes, artwork_name, email_text, change_count, analyse_clicked = input_panel(
        analysed
    )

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
        # The job bag above is the whole first screen; nothing else to show yet.
        return

    proof_slug(state)
    colour_bar(state)
    ink_key()

    table_col, art_col = st.columns([3, 2], gap="medium")
    with art_col:
        st.subheader("Artwork")
        show_artwork(state)
    with table_col:
        show_changes(state)
        show_inventory(state)
        show_pack_checks(state.pack_checks, "the pack")
        show_questions(state)
        show_review_table(state)
        show_protect_and_open(state)
        show_finalise(state)
        show_revision_check(state)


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
