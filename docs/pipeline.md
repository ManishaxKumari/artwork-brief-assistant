# Pipeline contract

Every stage is a pure function over Pydantic models (`src/models.py`). Nothing
calls the Anthropic SDK except `src/llm.py::forced_tool_call`.

| Stage | Module | Signature | Forced tool |
|---|---|---|---|
| 0 Ingest | `src/ingest.py` | `load_artwork(path) -> Artwork`, `load_email(path) -> str` | — |
| 1 Email changes | `src/stages/email_changes.py` | `extract_changes(email_text) -> ChangeList` | `report_changes` |
| 2 Artwork inventory | `src/stages/artwork_inventory.py` | `build_inventory(artwork, changes) -> Inventory` | `report_inventory`, `report_missed_elements` |
| 3 Impact | `src/stages/impact.py` | `analyse(changes, inventory) -> ImpactResult` | `report_impact` |
| 4 Conflicts | `src/stages/conflicts.py` | `find_issues(changes, inventory, rows, ...) -> QuestionList` | `report_questions` |
| 5 Q&A | `src/stages/qa.py` | `apply_answer(state, question_id, answer) -> AnswerResult` | `report_answer_effect` |
| 6 Brief | `src/brief.py` | `build_brief(state) -> Brief` | — |
| 7 Review | `app.py` | Streamlit over `SessionState` | — |
| Pack checks | `src/stages/pack_checks.py` | `run_pack_checks(artwork) -> PackCheckReport` | — (no model call) |
| 8 Revision check | `src/stages/verify_revision.py` | `check_revision(brief, original, revised) -> RevisionCheckReport` | — (no model call) |

`src/pipeline.py::analyse` runs stages 0–4 and returns a `SessionState`. Stages
5 and 7 are interactive. Stage 8 runs later, once the agency sends back a
revised artwork; `src/revision.py` is its command line and formatting.

## What runs after each model call

The model's answer is never the final answer. Each stage post-processes it:

**Stage 1** — `verify_quotes` checks every `source_quote` against the email
through the normaliser, and sets `quote_verified`.

**Stage 2** — `merge_elements` (de-duplicate the two passes, renumber `E1..En`,
sort by page/panel/position), `attach_bboxes` (match element text to PDF spans so
the UI can highlight it), `ground_elements` (set `grounded` per element).

**Stage 3**, in order:

1. `enforce_existence` — a row must point at a real element. Trusts the printed
   **value** over the id and re-points mismatches; drops implied rows with no
   element and raises a question instead.
2. `enforce_sources` — no source, no row. Repairs from `change_id` where
   possible, otherwise drops.
3. `derive_unit_equivalents` — fills a printed ounce figure from the new gram
   weight. The only arithmetic the assistant performs.
4. `mark_pending` — rows from a `status="pending"` change become pending items,
   not questions.
5. `ground_rows` — re-copies `current_value`, `location`, `panel` and `page` from
   the inventory so a row cannot drift.
6. `assign_row_ids` / `sort_rows` — `R1..Rn` in a deterministic order, rewriting
   any `Implied by row Rn` reference to match.
7. `repoint_protected` / `drop_protected_that_changed` — same value-over-id rule
   for the protect list; a row always beats a protect entry for the same element.
8. `fill_protect_list` — every remaining element lands on the do-not-change list,
   so nothing is unaccounted for.

**Stage 4** — `detect_mechanically` finds what string comparison can prove
(a quoted line that is not on the pack, two different printed net weights, the
grouping mismatch, rows with no value). Those go into the prompt so the model can
improve on them. Afterwards: `validate_blocked_rows` (drop stale row ids),
backstop pruning (drop a templated "what is the new value for X?" when a better
question already covers that row), `merge_questions`, `drop_barcode_questions`.

**Stage 5** — `apply_answer` sets the row's source to `User answer: Qn`. If the
model reports `contradicts_email`, nothing is written: the question reopens as a
conflict with "Follow the email" / "Follow my answer" options.

**Pack checks** — no model call. Run right after ingest on the original, and
inside `check_revision` on the revision. Each check is one function
`(Artwork) -> list[PackFinding]` registered in `CHECKS`; a finding states the
mismatch and its numbers and never a corrected value. `collect_open_items`
turns each finding into a numbered open item ("Pack check n: ...").

**Stage 8** — no model call: plain text matching on the PDF text layer, through
`find_text`, which ignores only typography and line breaks, respects word
boundaries ("480 g" never matches inside "1480 g"), and returns the page and
box of every hit. Rules, in order, for each brief row:

1. no value yet (`to be supplied`) → `waiting`
2. the revision has no text layer → `check_by_eye`
3. the current value is not printed as text on the *original* (a picture, or
   text read differently) → `check_by_eye`
4. removal (`Remove`, or the empty-barcode instruction): old value still
   printed → `missed`, else `done`
5. replacement: new value printed and old gone → `done`; both → `partly_done`;
   only old → `missed`; neither → `not_found`

The old value is matched strictly; the lenient grounding match would call a
long ingredients list "still printed" after a one-word change. The new value may
match loosely only when it is 5+ words, and is then flagged `approximate`. A
new value already printed on the original does not count. Each "Do not change"
item must be printed at least as many times as on the original (`unchanged`),
otherwise `changed`.

Around those rules, `check_revision` also:

- **checks position**: a replacement counts in place only when a new-value hit
  touches (within 6 pt) a spot where the old value was on the original. Old
  value still there and new value only elsewhere -> `missed`; old value gone
  and new value elsewhere -> `done` with `moved=True`.
- **finds changes nobody asked for** (`find_unrequested_changes`): a
  word-level `difflib` comparison per page; a run of added or removed words is
  reported unless a row's old/new value or a protected item explains it, as
  consecutive whole words.
- **compares pictures** (`src/stages/picture_diff.py::compare_page`): grey
  renders diffed, every text box of both versions blanked, changed pixels
  grouped on a 12 px grid. Used only to rule out: no picture change on a
  picture row's page -> `missed`; none on the pack for a protected picture ->
  `unchanged`; otherwise `check_by_eye` pointing at the areas.
- **compares rounds** (`compare_rounds`): every attention item gets a stable
  key, and two reports give fixed / still open / new.

## Determinism

`TEMPERATURE=0`, plus a fixed sort (page → panel → region → y position →
element id) applied before ids are assigned. Three runs produce identical tables;
`tests/test_berry_crunch.py::TestStability` asserts it.

## Testing seam

`src/llm.py::forced_tool_call` is the single function the test suite replaces
(see `tests/conftest.py::FakeLLM`). Recorded replies live in
`samples/recorded_responses.json`, shared with
`tools/make_sample_output.py`, so the committed sample output and the test
expectations can never drift apart.
