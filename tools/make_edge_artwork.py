"""Generate edge-case Berry Crunch samples: one problem each.

Each revision starts from the GOOD agency revision and changes ONE thing, so
a test can say exactly what the check must find:

  * example_artwork_v2_unrequested.pdf  storage text says "within 6 weeks",
                                        and the best-before line is gone -
                                        edits nobody asked for
  * example_artwork_v2_moved.pdf        the net weight is moved from the front
                                        to the back panel
  * example_artwork_v2_bad_barcode.pdf  a barcode with a wrong check digit is
                                        printed where the area should be empty
  * example_artwork_v2_no_mascot.pdf    the fish mascot (do not change) is gone

And one ORIGINAL-style pack where every pack check fails:

  * example_artwork_checks_fail.pdf     ingredients over 100% and out of order,
                                        a plain allergen, a wrong ounce figure,
                                        a per-pack fat figure that does not
                                        follow, and a wrong barcode check digit

Run:  python -m tools.make_edge_artwork
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm

from tools.make_example_artwork import BARCODE_DIGITS, GOOD_REVISION, SAMPLES, build

TITLE = "Dancing Fish Granola Co. - Berry Crunch 600 g - agency revision"

OUT_UNREQUESTED = SAMPLES / "example_artwork_v2_unrequested.pdf"
OUT_MOVED = SAMPLES / "example_artwork_v2_moved.pdf"
OUT_BAD_BARCODE = SAMPLES / "example_artwork_v2_bad_barcode.pdf"
OUT_NO_MASCOT = SAMPLES / "example_artwork_v2_no_mascot.pdf"
OUT_CHECKS_FAIL = SAMPLES / "example_artwork_checks_fail.pdf"

UNREQUESTED_REVISION: dict[str, str] = {
    **GOOD_REVISION,
    "within 4 weeks": "within 6 weeks",
    "Best before: see top of pack.": "",
}

# The front net weight is removed; the new one is printed on the back panel.
MOVED_REVISION: dict[str, str] = {**GOOD_REVISION, "NET WT 480 g": ""}
MOVED_TO = (landscape(A4)[0] / 2 + 10 * mm, 60 * mm, "NET WT 600 g")

WRONG_BARCODE = "5 012345 678909"  # the right check digit for 501234567890 is 0
BAD_BARCODE_REVISION: dict[str, str] = {**GOOD_REVISION, BARCODE_DIGITS: WRONG_BARCODE}

# Applied to the ORIGINAL 480 g pack, not to a revision.
CHECKS_FAIL_EDITS: dict[str, str] = {
    "Wholegrain OAT flakes (58%)": "Wholegrain oat flakes (58%)",  # allergen not emphasised
    "ALMONDS (4%)": "ALMONDS (40%)",                               # 129% in total, and rising
    "(16.9 oz)": "(18.5 oz)",                                      # 480 g is 16.9 oz
    "77.8 g": "70.0 g",                                            # fat per pack: 16.2 x 4.8 = 77.8
    BARCODE_DIGITS: "5 012345 678905",                             # wrong check digit
}


def build_edge_cases() -> list[Path]:
    """All five edge-case samples."""
    return [
        build(OUT_UNREQUESTED, replacements=UNREQUESTED_REVISION, honey_drop=False, barcode=False, title=TITLE),
        build(OUT_MOVED, replacements=MOVED_REVISION, honey_drop=False, barcode=False,
              extras=[MOVED_TO], title=TITLE),
        build(OUT_BAD_BARCODE, replacements=BAD_BARCODE_REVISION, honey_drop=False, barcode=True, title=TITLE),
        build(OUT_NO_MASCOT, replacements=GOOD_REVISION, honey_drop=False, barcode=False, fish=False, title=TITLE),
        build(OUT_CHECKS_FAIL, replacements=CHECKS_FAIL_EDITS,
              title="Dancing Fish Granola Co. - Berry Crunch 480 g - pack checks demo"),
    ]


if __name__ == "__main__":
    for written in build_edge_cases():
        print(f"Wrote {written}")
