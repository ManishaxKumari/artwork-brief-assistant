# Artwork Change Request to Revision Brief

[![tests](https://github.com/ishitaag1/artwork-brief-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/ishitaag1/artwork-brief-assistant/actions/workflows/tests.yml)

An assistant that reads a product team's everyday-language email **and the pack
artwork itself**, works out everything on the pack that has to change — including
the changes the email never mentions — asks when it is unsure, and produces a
revision brief the design agency can act on, reviewed row by row by the user.

Built for **Esko AIForge — Build What's Next**, Problem 1 (Dancing Fish Granola
Co., Berry Crunch 480 g).

---

## The idea in one line

Do not just copy the email. Read the artwork, find everything the change
touches, ask when unsure, and prove every row with a source.

A vague instruction like *"make the pack 600 g"* causes design rework because it
hides half a dozen consequences: the ounce equivalent, the servings per pack, the
per-pack nutrition column, the barcode that is tied to pack size. This assistant
finds those consequences, but **only where the element is actually printed on the
pack**, and refuses to invent the values it cannot derive.

---

## How the eight required capabilities are met

| # | Capability | Where it lives | How to see it |
|---|---|---|---|
| 1 | Extract every requested change from the email | `src/stages/email_changes.py` | Changes panel in the UI; `tests/test_berry_crunch.py::TestEmailChanges` |
| 2 | Locate each affected element on the artwork | `src/stages/artwork_inventory.py` | "Artwork reading" expander; `TestInventory` |
| 3 | Find changes the email did not mention | `src/stages/impact.py` + `src/knowledge/dependencies.md` | Rows badged *implied change*; `TestRows::test_implied_rows_exist_for_things_the_email_never_mentioned` |
| 4 | Detect conflicts between email and artwork | `src/stages/conflicts.py` | Questions panel; `tests/test_conflicts.py` |
| 5 | Ask follow-up questions for missing information | `src/stages/conflicts.py`, `src/stages/qa.py` | Questions panel; `TestQuestions` |
| 6 | Produce the brief as a table | `src/brief.py` | Section 4 of the UI, and `samples/sample_output/` |
| 7 | List elements the designer must NOT change | `src/stages/impact.py::fill_protect_list` | Section 5 "Do NOT change"; `TestProtectList` |
| 8 | User accepts, edits or rejects each row | `app.py`, `src/state.py` | Section 4 buttons; `tests/test_qa.py::TestReviewActions` |

---

## Pack checks: does the pack add up?

Before any change, the assistant checks that what is printed on the pack
agrees with itself. Five checks, all plain arithmetic or text matching on the
PDF's text layer - **no model call, no API key**:

| Check | What it proves |
|---|---|
| Barcode check digit | Every printed EAN-8 / UPC-A / EAN-13 / GTIN-14 has a correct GS1 check digit |
| Ingredient percentages | Declared percentages add up to 100% or less, and never rise down the list (ingredients are declared in descending order of weight) |
| Net weight, ounces and servings | One net weight everywhere; every ounce figure is its conversion; "About N servings" fits weight / serving size |
| Nutrition panel arithmetic | Per serving and per pack columns follow from per 100 g, allowing for rounding |
| Allergen emphasis | Every allergen in the ingredients list is in bold or capitals (words in `src/knowledge/allergens.md`) |

A check **reports** a mismatch with the numbers that prove it; it never
suggests a corrected value. Every finding becomes an open item in the brief.
The same checks run on the agency's revision, which is where they earn their
keep: on the sample "good" revision they find the per-pack nutrition column
relabelled 600 g but still holding the 480 g figures, and "About 10 servings"
that no longer fits 600 g.

```bash
python -m src.checks samples/example_artwork_v2_good.pdf     # no API key needed
```

---

## Beyond the brief: checking the agency's revision

The brief is not the end of the job. The agency sends the revised artwork
back, and someone has to check it against the brief by eye. The assistant
does that check too.

Upload the revision (section 8 of the UI, or `python -m src.revision` on the
command line) and every brief row and every "Do not change" item gets a
verdict with its evidence:

| Verdict | Meaning |
|---|---|
| **Done** | The new value is printed and the old one is gone |
| **Missed** | The old value is still printed and the change was not made |
| **Partly done** | The new value is printed, but the old one is still printed too |
| **Changed without being asked** | A "Do not change" item is no longer printed as before |
| **Not found** | Neither value is printed word for word: reworded, so check by eye |
| **Check by eye** | Text cannot judge it: a picture, or a revision with no text layer |
| **Waiting on a value** | The brief had no value yet ("to be supplied"), so there is nothing to check |

There is **no model call** in this check: it is plain text matching on the
PDF's text layer, so it is free, gives the same answer every time, and runs
without an API key. Every "Missed" row points at the page and box where the old
text is still printed. The same hallucination rule applies: it never says
"Done" without text to prove it, and a flat image gets "Check by eye", never a
guess.

It also looks beyond the brief's own rows:

- **Where, not just what.** A new value only counts where the old one was
  printed. A "600 g" that turns up inside "per pack (600 g)" does not make the
  front net-weight row done; a value moved to another place is done but
  flagged "check the position".
- **Changes nobody asked for.** The two texts are compared word by word
  (re-wrapped lines are not a change), and every word added or removed that no
  brief row or Do-not-change item explains is listed with its context:
  `... and use within [6] weeks ...`.
- **Pictures.** The two renders are compared pixel by pixel outside the text.
  That says where something changed, not what, so it is only used to rule
  things out: a picture the brief asked to remove on a page where no picture
  changed is "Missed"; a protected picture on a pack where nothing outside the
  text changed is "Unchanged".
- **Rounds.** Check round 2 against round 1: what was fixed, what is still
  open, what is new. On the samples, mistakes then good gives 4 fixed, 1 still
  open and 1 new - correcting the header to 600 g exposed per-pack nutrition
  figures that were never recalculated.

Try it on the two generated revisions of the sample pack:
`example_artwork_v2_good.pdf` (everything done) and
`example_artwork_v2_mistakes.pdf` (the honey claim left in, the per-pack
nutrition header still 480 g, and "HIGH IN FIBRE" changed although the brief
says not to). The check finds exactly those three.

---

## My interpretation of the problem

**"Three changes" versus what the email contains.** The problem statement says the
product team made three changes. Counted atomically, the email actually contains
five items: net weight, oil, sweetener, marketing copy, and the barcode. The
assistant does not silently pick a number. It groups them — *1 weight, 2 recipe
(oil + sweetener), 3 marketing copy, plus the barcode as a pending item* — states
that grouping in the brief, and raises a question asking the brand manager to
confirm it. Both the grouping note and the question are visible in
`samples/sample_output/revision_brief.txt`.

**A pending value is not a question.** The barcode is coming from GS1 next week.
Nobody in the conversation can answer "what is the new barcode?", so asking would
be noise. It becomes a brief row with explicit wording — *"Leave barcode area
empty (clear box, do not place any code); new code to follow from GS1 team"* — and
an **open item** with GS1 named as the owner.

**An implied change needs a real element.** The dependency checklist says a weight
change may affect "servings per pack". If the pack does not print servings per
pack, there is no row. The element must exist in the artwork inventory or the row
is dropped and a question is raised instead.

**Derivation versus invention.** Converting 600 g to 21.2 oz is arithmetic, so the
assistant does it — but only when an ounce figure is actually printed. Nutrition
values, sugar content, ingredient percentages, declared ingredient order and
dietary logos are *not* derivable. Those become questions or
"to be supplied by product team", never a guessed number.

**Removing honey does not make a product vegan.** That is a certification
decision. The assistant flags the vegetarian logo and asks; it never upgrades a
dietary claim on its own authority.

---

## Pipeline

```
email text + artwork file (PDF / PNG / JPG)
          |
          v
 [0 Ingest]        render pages to PNG; extract text + bounding boxes (PyMuPDF)
          |
          v
 [1 Email -> changes]   forced tool call -> list[Change], each with a verbatim quote
          |             then: every quote is checked against the email itself
          v
 [2 Artwork inventory]  vision + text layer, TWO passes:
          |             pass 1 inventories everything printed
          |             pass 2 hunts every place each changed concept appears
          |             then: merge, de-duplicate, attach bboxes, GROUND each value
          v
 [3 Impact analysis]    match changes to elements + apply dependency checklist
          |             then: drop rows with no element, drop rows with no source,
          |             derive unit equivalents, sort, build the protect list
          v
 [4 Conflicts and gaps] mechanical detection + model review -> list[Question]
          |             then: validate blocked rows, merge duplicates, prune backstops
          v
 [5 Q and A loop]       answers fill rows; source becomes 'User answer: Qn';
          |             an answer that contradicts the email is FLAGGED, not applied
          v
 [6 Brief builder]      six-column table + do-not-change list + open items
          |
          v
 [7 Review UI]          accept / edit / reject every row, then finalise and export
          |
          v   (later, when the agency sends the revised artwork back)
 [8 Revision check]     no model call: text matching proves each row done or
                        missed, and every protected item unchanged
```

Each stage is a pure function over Pydantic models. See `docs/pipeline.md` for
the stage-by-stage contract and `src/models.py` for the schemas.

### The brief's six columns

Fixed, in this order, never renamed or reordered (`src/brief.py::COLUMNS`):

`Element | Current value on artwork | New value | Location on artwork | Reason for change | Source (email line or user answer)`

The **Do not change** list and the **Open items** list are separate sections, not
extra columns.

---

## How hallucination is avoided

This is the part the project is actually about, so the guarantees are enforced in
Python after the model answers — not just requested in a prompt.

| Guarantee | Enforced by | What happens when it fails |
|---|---|---|
| Every quote is really in the email | `normalise.quote_is_verbatim`, called on every change | The change is marked `quote_verified=False`, shown in red in the UI, and logged |
| Every current value is really on the pack | `artwork_inventory.ground_elements` matches it against the PDF's live text | The element is flagged "not found in the artwork's live text — verify by eye" |
| No row for an element that is not on the pack | `impact.enforce_existence` | Implied rows are **dropped** and replaced by a question |
| A row never drifts from the artwork | `impact.ground_rows` re-copies current value and location from the inventory | — |
| A row's id can never point at the wrong element | `impact.enforce_existence` trusts the **printed value**, not the id, and re-points the row | — |
| Every row has a source | `impact.enforce_sources` | The row is repaired from its change id, or **dropped** |
| Nothing is both changed and protected | `impact.drop_protected_that_changed` | The protect entry is dropped; the explicit row wins |
| Every element is accounted for | `impact.fill_protect_list` + `coverage_report` | Any element in neither a row nor a question is added to the protect list |
| No invented values | Prompts forbid it; the only arithmetic allowed is a printed unit conversion | Unknown becomes a question or "to be supplied by product team" |
| A user answer cannot silently overwrite the email | `qa.apply_answer` checks `contradicts_email` | The question reopens as a conflict and the user chooses which to follow |

Because the normaliser treats straight and curly quotes, `&` vs `and`, line
breaks and odd spacing as equal, a *correct* quote never fails the check — the
failure mode the guide warns about.

**Determinism.** Temperature 0, and rows are always sorted by page, panel, region
then position before export, so three runs produce byte-identical tables
(`TestStability::test_three_runs_produce_the_same_table`).

---

## Setup

Tested from a fresh clone.

```bash
git clone https://github.com/ishitaag1/artwork-brief-assistant.git
cd artwork-brief-assistant

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### API key

```bash
cp .env.example .env
```

Two providers are supported, chosen with `LLM_PROVIDER` in `.env`. The eight
stages and all their prompts are identical either way — the difference lives
entirely in `src/llm.py`.

| | `gemini` (free) | `anthropic` (paid) |
|---|---|---|
| Cost | Free tier, not a trial, does not expire | No free tier; needs prepaid credit |
| Get a key | [aistudio.google.com/api-keys](https://aistudio.google.com/api-keys), no card | [console.anthropic.com](https://console.anthropic.com) |
| Default model | `gemini-3.5-flash-lite` | `claude-sonnet-5-5` |
| Structured output | `response_format` constrains decoding to the JSON Schema | Forced tool call |
| Vision | Yes (needed to read the artwork) | Yes |

**Free route** — put this in `.env` and nothing else:

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=...
```

**Paid route** — create the key, add a little credit, **set a low monthly spend
limit**, then:

```
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

Check your setup at any time with:

```bash
python -m src.config
```

It reports which interpreter is running, whether a virtualenv is active, which provider is
selected, whether that provider's SDK actually imports, whether the key it needs is present, and
whether `.env` was found at all — including the common case where Windows has
saved it as `.env.txt`. It never prints the key itself, so the output is safe to
paste when asking for help.

Leave `MODEL_ID` blank to take the provider's default. Gemini model ids change
often, so if you set one, copy it from
[aistudio.google.com](https://aistudio.google.com) rather than from a tutorial.

`.env` is git-ignored. The key is read from the environment only and is never
printed, logged or committed — `Settings.describe()` reports only whether a key
is present.

#### Three things to know about the free tier

- **The daily quota is the real budget, and it is per model.** One analysis
  costs about five calls: one for the email, two for the artwork (the two-pass
  read), one for impact, one for conflicts — plus two more per extra artwork
  page. Free-tier allowances differ sharply between models:

  | Model | Requests/minute | Requests/day | Analyses/day |
  |---|---|---|---|
  | `gemini-3.5-flash-lite` *(default)* | 15 | ~500 | ~100 |
  | `gemini-3.8-flash` | 5 | ~20 | ~4 |

  That is why the default is Flash-Lite, not Flash. Both read images and both
  honour `response_format`, which is all this project needs. Quotas are per
  model, so if one is exhausted, switching `MODEL_ID` gives a fresh allowance
  immediately. They reset at midnight Pacific.

- **Per-minute and per-day limits are handled differently.** A per-minute 429
  is retried after a wait. A *daily* one is not retried at all: a failed
  request still counts against the allowance, so retrying would spend more of a
  quota that will not reset for hours. The error says which it is and what to
  do.

- **Temperature is ignored.** Gemini 3.6+ and Gemini 4 ignore `temperature` and
  return deprecation warnings, so the Gemini path does not send it. Determinism
  does not depend on it: rows are always sorted by page, panel, region then
  position before export, so the table is stable regardless of provider.

### Run

```bash
streamlit run app.py
```

Upload the artwork, paste the email (the sample loads by default), press
**Analyse**, answer the questions, review each row, then **Finalise and export**.
When the agency's revised artwork comes back, upload it in section 8 and press
**Check the revision**.

### The interface

A near-black "studio sheet": oversized grotesk type (Space Grotesk), numbered
sections on hairline rules, and small monospace labels (JetBrains Mono). The
first screen leads with a big two-line title and one plain paragraph about
what the tool does; once there is a brief, the title shrinks and the work gets
the space.

Only two colours are loud, and each has one job:

| Colour | Means |
|---|---|
| **Lime** | Done - signed off, and the main action on each screen |
| **Violet** | Found on the pack - a change the email never mentioned, which is the point of the tool - and anything that needs attention |
| Outline | Asked for in the email |
| Dashed | Still open - not filled in yet |
| Coral text | Dropped from the brief |

Every colour sits next to a word, so nothing relies on colour alone.

The email's changes are small tick cards, two to a row. The brief rows are a
**swipe deck**: one card at a time (where the change came from, its decision,
the old and new value, and **Sign off / Save edits / Drop / Show on
artwork**), with a strip of dots, Previous / Next and a row picker. Sign off
or Drop brings up the next undecided row; "Show all rows" lists them all.

Beside the brief, under the artwork, a rail stays in view as you scroll:
signed-off and open-question tiles, the colour key, the pack checks, and short
lists of what to leave alone and what is still open. The revision check opens
with count tiles - done, needs attention, waiting, check by eye.

The words are written the way a colleague would say them ("A few questions
first", "Leave these alone", "Check what the agency sent back"), not as
system labels.

Text read off the pack is set in monospace: it is a quotation of what is
printed, and the typeface says *do not paraphrase this*.

The job panel (the pack and the email) starts in the middle of the first
screen and moves to the sidebar once there is a brief.

The theme lives in `.streamlit/config.toml` (locked to dark); the stylesheet in
`app.py` only does what the theme cannot - dark text on lime buttons, the
title, tags and tiles. Delete the config file for stock Streamlit styling.

### Command line

```bash
python -m src.ingest    samples/example_artwork.pdf samples/email.txt   # no API key needed
python -m src.pipeline  samples/example_artwork.pdf samples/email.txt   # needs the API key
python -m src.checks    samples/example_artwork.pdf                     # pack checks, no API key

# Check a revised artwork against a finished brief - no API key needed.
# Exit code 1 when anything needs attention, 0 when it matches the brief.
python -m src.revision samples/sample_output/revision_brief.json samples/example_artwork.pdf samples/example_artwork_v2_mistakes.pdf [--csv check.csv]

# Several revisions, oldest first, are compared as rounds.
python -m src.revision samples/sample_output/revision_brief.json samples/example_artwork.pdf samples/example_artwork_v2_mistakes.pdf samples/example_artwork_v2_good.pdf
```

### Tests

```bash
python -m pytest
```

483 tests, and **they all run with no API key and no network**: every stage
reaches the API through the single function `src/llm.py::forced_tool_call`, which
the suite replaces with recorded replies from
`samples/recorded_responses.json`. So the tests exercise the real pipeline —
every enforcement pass, the grounding, the sorting, the wording rules — not a
mock of it.

The same suite runs in CI on Python 3.11, 3.12 and 3.13
(`.github/workflows/tests.yml`). CI also asserts that no API key is present, and
regenerates `samples/sample_output/` to check the committed brief has not drifted
from the code — so the sample in this repo is always what the current code
actually produces.

---

## Sample input and output

| File | What it is |
|---|---|
| `samples/email.txt` | The Berry Crunch email, with the straight/curly quote mix the real one has |
| `samples/example_artwork.pdf` | A generated stand-in 480 g pack (see the note below) |
| `samples/example_artwork_v2_good.pdf` | A generated agency revision with every brief row done |
| `samples/example_artwork_v2_mistakes.pdf` | A generated agency revision with three planted mistakes |
| `samples/example_bag.pdf` | A second generated pack: a two-page portrait bag (front page 1, back page 2), same wording |
| `samples/example_bag_v2_good.pdf`, `..._v2_mistakes.pdf` | The bag's agency revisions; the careless one has three different mistakes |
| `samples/example_artwork_flat.png`, `example_artwork_v2_good_flat.jpg` | Flat images with no text layer: everything falls back to "check by eye" |
| `samples/example_artwork_v2_unrequested.pdf` | Revision with edits nobody asked for (storage text, best-before line) |
| `samples/example_artwork_v2_moved.pdf` | Revision with the net weight moved to the back panel |
| `samples/example_artwork_v2_bad_barcode.pdf` | Revision with a wrong barcode printed where the area should be empty |
| `samples/example_artwork_v2_no_mascot.pdf` | Revision with the protected fish mascot removed |
| `samples/example_artwork_checks_fail.pdf` | A 480 g pack where all five pack checks fail |
| `samples/emails/` | Three more product-team emails to try in the app (see its README) |
| `samples/recorded_responses.json` | Recorded model replies, used by the tests and the sample generator |
| `samples/sample_output/` | The finished brief: CSV, JSON, DOCX, PDF, plain text, plus `checks.json` |

Regenerate the sample output with no API key:

```bash
python -m tools.make_sample_output
```

**About the artwork file.** The real client artwork was not supplied with the
problem statement, so `tools/make_example_artwork.py` generates a plausible
Berry Crunch pack with a live text layer: 480 g with a printed 16.9 oz
equivalent, an ingredients list containing honey and two oils, a "MADE WITH REAL
HONEY" claim, a honey-drop illustration, a vegetarian logo, a nutrition panel
with a per-pack column, "About 10 servings per pack", and a barcode with its
human-readable digits. Nothing in the pipeline is tuned to this file — drop the
real artwork in and it reads that instead. The elements this README calls
"affected" are what the assistant *found on this file*, not assumptions about
the real pack.

---

## Limitations and trade-offs

- **Flat images degrade the guarantee, not the output.** A JPG or a PDF with no
  live text still produces a full brief, but nothing can be matched against the
  file, so every row is marked "not matched in artwork text" and the user is
  told so explicitly. A PDF with live text is strongly preferred.
- **No layout engine.** The assistant cannot tell whether new copy physically
  fits the space it is replacing, or what the new pack dimensions should be. It
  flags both for the agency to confirm instead of guessing.
- **No legal or regulatory verification.** Regional labelling rules (EU FIC,
  FDA, FSSAI), allergen emphasis rules and claim regulations are **not** checked.
  The brief is a design brief, not a compliance sign-off. The dependency
  checklist encodes common packaging practice, not law.
- **Ingredient order is never recalculated.** Ingredients are declared in
  descending order by weight and the assistant has no recipe data, so it always
  asks rather than re-ordering the declaration.
- **The revision check sees position, not layout.** A new value must be
  printed where the old one was, but the check cannot tell whether it fits or
  looks right. The picture comparison says where pixels changed, not what
  changed, so a changed picture is still for the eye. Changes nobody asked for
  are found by reading order, so a panel the agency reflowed into a different
  order can show up as removed and added text. Added punctuation alone
  ("BERRY CRUNCH!") is not reported.
- **No dieline.** A separate dieline or technical drawing is not read.
- **The inventory is as good as the model's reading.** The two-pass search plus
  the grounding check catch a lot, but on a dense back panel an element can still
  be missed. The protect list makes misses visible: an element that appears in
  neither list is reported by `coverage_report`.
- **The Gemini path's live call is less exercised than the Claude one.** Its
  request translation, response parsing and error classification are unit
  tested against a stub, and the payload shape is validated against the real
  SDK, but it has had less real-world mileage than the Anthropic path.
- **Very complex schemas.** Gemini compiles the JSON Schema into a decoding
  grammar and rejects schemas that are too deep or too branchy. The schemas
  here are flattened (`$ref`s inlined) partly for that reason. If a stage ever
  fails with `INVALID_ARGUMENT`, that is the cause.
- **Cost.** Each run is roughly one call for the email, two per artwork page, one
  for impact and one for conflicts. Images are downscaled to 2000 px and pages
  capped at 8; stage results are cached by request hash during development.

---

## Project layout

```
app.py                          Streamlit review UI (phase 8)
src/
  config.py                     Environment settings; API key handling
  llm.py                        The ONLY place that calls a model API
                                (both the Anthropic and Gemini backends)
  models.py                     Every Pydantic schema
  normalise.py                  Quote normalisation, grounding, unit conversion
  ingest.py                     Phase 1 - artwork and email loading
  pipeline.py                   Orchestration for stages 0-4
  state.py                      Session state, review actions, audit log
  brief.py                      Phase 7 - brief builder and CSV/JSON/DOCX/PDF export
  revision.py                   Revision check: command line and report formatting
  checks.py                     Pack checks: command line and formatting
  stages/
    email_changes.py            Phase 2
    artwork_inventory.py        Phase 3
    impact.py                   Phase 4
    conflicts.py                Phase 5
    qa.py                       Phase 6
    verify_revision.py          Stage 8 - revised artwork vs brief (no model call)
    pack_checks.py              Pack checks - does the printed pack add up (no model call)
    picture_diff.py             Pixel comparison of two renders, outside the text
  knowledge/
    dependencies.md             The packaging dependency checklist (data, not code)
    allergens.md                Allergen words for the emphasis check (data, not code)
tools/
  make_example_artwork.py       Generates the stand-in pack and two agency revisions
  make_bag_artwork.py           Generates the two-page bag and its revisions
  make_flat_artwork.py          Renders flat PNG / JPG versions (no text layer)
  make_edge_artwork.py          Generates the one-problem-each edge cases
  make_sample_output.py         Generates samples/sample_output/ with no API key
tests/                          483 tests, all runnable without an API key
  test_app.py                   Review UI, driven through Streamlit's AppTest
docs/pipeline.md                Stage-by-stage contract
.github/workflows/tests.yml     CI: the suite on 3.11-3.13, no API key
```

To teach the assistant a new packaging dependency, edit
`src/knowledge/dependencies.md` — no code change required.

---

## Honesty note

This project was built with the help of an AI coding assistant (Claude), working
from a build guide I prepared. I reviewed, ran and tested the code, and I can
explain every stage, every enforcement pass and every test in it.
