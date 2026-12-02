"""Phase 2 - turn the product-team email into atomic Change objects.

The email is written like real life: one sentence can carry several changes.
This stage splits it, and every change must quote the email verbatim. We then
check that quote ourselves - a paraphrasing model fails the check and the
change is flagged rather than trusted.
"""

from __future__ import annotations

from src.llm import forced_tool_call
from src.models import Change, ChangeList
from src.normalise import quote_is_verbatim

SYSTEM = """\
You read an everyday-language email from a product team about a change to food
packaging, and you extract the requested changes as structured data.

Rules, in order of importance:

1. ATOMIC. Split compound sentences. "the oil is now sunflower oil only, and
   we're also replacing the honey with date syrup" is TWO changes, not one.
   One change = one thing a designer would edit on the pack.

2. VERBATIM QUOTES. `source_quote` must be copied character for character from
   the email - the exact fragment that requests the change. Do not tidy it, do
   not re-punctuate it, do not stitch together words from different sentences.
   Copy the quote marks exactly as the email prints them (the email mixes
   straight and curly quotes; reproduce what is there).

3. NO INVENTION. `new_value` is filled in ONLY when the email states the new
   value. If the email asks for something to change but gives no value, set
   `new_value` to null. Never guess a weight, a number, a claim or a barcode.

4. PENDING. When the email says a value will arrive later from someone else
   (for example "the new barcode is coming from the GS1 team next week, so
   leave that empty for now"), set action="leave_empty" and status="pending".
   The new value is not unknown-and-blocking, it is deliberately empty for now.

5. ONLY WHAT IS THERE. Do not infer knock-on changes to other parts of the pack
   (that is a later stage's job, and it needs the artwork). Extract only what
   the email itself asks for.

6. GROUPING NOTE. The task statement that accompanies this email may say the
   product team made "three changes" while the email actually contains more
   items. Say in `grouping_note` how your atomic changes map onto that count -
   for example "1 weight, 2 recipe (oil + sweetener), 3 marketing copy, plus
   the barcode as a pending item" - and flag any other ambiguity you noticed.
   State your grouping; do not silently pick one.

Use ids C1, C2, C3 ... in the order the changes appear in the email.

For `target`, name the thing on the pack in a designer's words: "net weight",
"ingredients list - oil", "ingredients list - sweetener", "front-of-pack
marketing line", "barcode".
"""


def extract_changes(email_text: str) -> ChangeList:
    """Stage 1: email text -> validated list of atomic changes."""
    result = forced_tool_call(
        system=SYSTEM,
        content=f"<email>\n{email_text}\n</email>",
        schema_model=ChangeList,
        tool_name="report_changes",
        tool_description="Report the atomic changes requested by the email",
        max_tokens=4000,
    )
    return verify_quotes(result, email_text)


def verify_quotes(change_list: ChangeList, email_text: str) -> ChangeList:
    """Post-check: is every `source_quote` really a fragment of the email?

    Comparison is done on normalised text, so straight-vs-curly quotes, '&'
    vs 'and', line breaks and double spaces do not cause a false failure -
    the exact problem listed in the guide's "Common problems" table.
    """
    for change in change_list.changes:
        change.quote_verified = quote_is_verbatim(change.source_quote, email_text)
    return change_list


def unverified_quotes(change_list: ChangeList) -> list[Change]:
    """Changes whose quote could not be found in the email. Should be empty."""
    return [c for c in change_list.changes if not c.quote_verified]


def format_changes(change_list: ChangeList) -> str:
    """Readable dump for the CLI check in P2.1."""
    lines = [f"{len(change_list.changes)} atomic change(s) extracted", ""]
    for change in change_list.changes:
        tick = "verified" if change.quote_verified else "QUOTE NOT FOUND IN EMAIL"
        lines += [
            f"[{change.id}] {change.summary}",
            f"      target     : {change.target}",
            f"      action     : {change.action}",
            f"      new value  : {change.new_value if change.new_value is not None else '(none given)'}",
            f"      status     : {change.status}",
            f"      source     : \"{change.source_quote}\"  ({tick})",
            "",
        ]
    if change_list.grouping_note:
        lines += ["Grouping note:", f"  {change_list.grouping_note}", ""]
    return "\n".join(lines)
