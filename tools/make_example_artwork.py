"""Generate a stand-in Berry Crunch pack artwork PDF.

The real client artwork was not supplied with the problem statement, and it may
be confidential anyway. This script builds a plausible 480 g pack with a live
text layer so that:

  * the pipeline can be demonstrated end to end
  * the grounding check has real text to match against
  * the implied-change logic has something to find (a printed oz equivalent, a
    servings-per-pack line, a honey claim, honey imagery, a vegetarian logo, a
    nutrition panel with a per-pack column, a barcode with digits)

Run:  python -m tools.make_example_artwork
Out:  samples/example_artwork.pdf             the original 480 g pack
      samples/example_artwork_v2_good.pdf     a correct agency revision
      samples/example_artwork_v2_mistakes.pdf a revision with three mistakes

Replace it with the real artwork when you have it - nothing in the pipeline is
tuned to this file.
"""

from __future__ import annotations

from pathlib import Path

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
OUT = SAMPLES / "example_artwork.pdf"
OUT_V2_GOOD = SAMPLES / "example_artwork_v2_good.pdf"
OUT_V2_MISTAKES = SAMPLES / "example_artwork_v2_mistakes.pdf"

BARCODE_DIGITS = "5 012345 678900"

# What a careful agency would send back for the sample brief: every row that
# has a value is done, every "to be supplied" row is left alone for now.
GOOD_REVISION: dict[str, str] = {
    "Start tapping, swishing & shaking your tail fins!": "Berry good mornings start with a splash of crunch",
    "MADE WITH REAL HONEY": "",
    "NET WT 480 g": "NET WT 600 g",
    "(16.9 oz)": "(21.2 oz)",
    "Coconut oil (6%), ": "",
    "Honey (9%)": "Date syrup",
    "per pack (480 g)": "per pack (600 g)",
    BARCODE_DIGITS: "",
}

# A careless revision with three planted mistakes, for testing and demos.
MISTAKES_REVISION: dict[str, str] = {
    **{k: v for k, v in GOOD_REVISION.items() if k not in ("MADE WITH REAL HONEY", "per pack (480 g)")},
    "HIGH IN FIBRE": "HIGH FIBRE",  # touched a claim the brief says not to change
}

CREAM = colors.HexColor("#FDF6E3")
BERRY = colors.HexColor("#8E2A52")
TEAL = colors.HexColor("#1F7A79")
INK = colors.HexColor("#2B2B2B")
GOLD = colors.HexColor("#E8A33D")


def _fish(c: canvas.Canvas, x: float, y: float, scale: float = 1.0) -> None:
    """The brand mascot: a simple dancing fish, drawn as vectors."""
    c.saveState()
    c.translate(x, y)
    c.scale(scale, scale)
    c.setFillColor(TEAL)
    c.setStrokeColor(TEAL)
    path = c.beginPath()
    path.moveTo(0, 0)
    path.curveTo(14, 12, 38, 12, 50, 0)
    path.curveTo(38, -12, 14, -12, 0, 0)
    path.close()
    c.drawPath(path, fill=1, stroke=0)
    tail = c.beginPath()
    tail.moveTo(50, 0)
    tail.lineTo(66, 11)
    tail.lineTo(62, 0)
    tail.lineTo(66, -11)
    tail.close()
    c.drawPath(tail, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.circle(16, 3, 3.2, fill=1, stroke=0)
    c.setFillColor(INK)
    c.circle(16, 3, 1.5, fill=1, stroke=0)
    c.restoreState()


def _honey_drop(c: canvas.Canvas, x: float, y: float, scale: float = 1.0) -> None:
    """A honey drop illustration - an implied change when honey is removed."""
    c.saveState()
    c.translate(x, y)
    c.scale(scale, scale)
    c.setFillColor(GOLD)
    path = c.beginPath()
    path.moveTo(0, 14)
    path.curveTo(7, 4, 8, -2, 0, -8)
    path.curveTo(-8, -2, -7, 4, 0, 14)
    path.close()
    c.drawPath(path, fill=1, stroke=0)
    c.restoreState()


def _barcode(c: canvas.Canvas, x: float, y: float, w: float, h: float, digits: str) -> None:
    """A placeholder barcode plus its human-readable digits.

    Empty `digits` draws only the clear white box: the barcode area left
    empty, as the brief asks while the new code comes from GS1.
    """
    c.saveState()
    c.setFillColor(colors.white)
    c.rect(x - 3, y - 3, w + 6, h + 14, fill=1, stroke=0)
    if not digits.strip():
        c.restoreState()
        return
    c.setFillColor(INK)
    widths = [1.1, 0.6, 1.8, 0.6, 1.1, 2.2, 0.6, 1.1, 0.6, 1.8, 1.1, 0.6,
              2.2, 0.6, 1.1, 1.8, 0.6, 1.1, 0.6, 2.2, 1.1, 0.6, 1.8, 0.6]
    cursor = x
    for index, width in enumerate(widths):
        if index % 2 == 0:
            c.rect(cursor, y, width, h, fill=1, stroke=0)
        cursor += width + 0.7
        if cursor > x + w:
            break
    c.setFont("Helvetica", 7)
    c.drawString(x, y - 9, digits)
    c.restoreState()


def build(
    path: Path = OUT,
    *,
    replacements: dict[str, str] | None = None,
    honey_drop: bool = True,
    barcode: bool = True,
    fish: bool = True,
    extras: list[tuple[float, float, str]] | None = None,
    title: str = "Dancing Fish Granola Co. - Berry Crunch 480 g - artwork v4",
) -> Path:
    """Draw the pack. With no arguments this is the original v4 artwork.

    The keyword arguments let us draw an agency's *revision* of the same pack
    (see GOOD_REVISION, MISTAKES_REVISION and build_revisions): `replacements`
    swaps text before it is drawn (an empty replacement removes the line),
    `honey_drop` switches the honey drop picture off, `barcode=False`
    leaves the barcode area as an empty white box, `fish=False` leaves out the
    mascot, and `extras` draws additional lines of text as (x pt, y pt, text)
    with y measured up from the bottom, PDF style (used to move a value to a
    different place on the pack).
    """
    edits = replacements or {}

    def t(text: str) -> str:
        """Apply the revision's text edits to one piece of text."""
        for old, new in edits.items():
            text = text.replace(old, new)
        return text

    def draw(x: float, y: float, text: str) -> None:
        """drawString, but a line the revision emptied is not drawn at all."""
        text = t(text)
        if text.strip():
            c.drawString(x, y, text)

    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = landscape(A4)
    c = canvas.Canvas(str(path), pagesize=landscape(A4))
    c.setTitle(title)

    c.setFillColor(CREAM)
    c.rect(0, 0, width, height, fill=1, stroke=0)

    mid = width / 2
    c.setStrokeColor(colors.HexColor("#CCCCCC"))
    c.setDash(3, 3)
    c.line(mid, 10 * mm, mid, height - 10 * mm)
    c.setDash()

    c.setFont("Helvetica", 7)
    c.setFillColor(colors.HexColor("#999999"))
    draw(14 * mm, height - 8 * mm, "FRONT PANEL")
    draw(mid + 8 * mm, height - 8 * mm, "BACK PANEL")

    # ---------------- FRONT PANEL ----------------
    left = 16 * mm
    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 13)
    draw(left, height - 26 * mm, "Dancing Fish Granola Co.")

    c.setFillColor(BERRY)
    c.setFont("Helvetica-Bold", 36)
    draw(left, height - 44 * mm, "BERRY CRUNCH")

    c.setFillColor(INK)
    c.setFont("Helvetica-Oblique", 12)
    draw(left, height - 54 * mm, "Crunchy oat granola with real berries & honey")

    if fish:
        _fish(c, left + 8 * mm, height - 80 * mm, 1.5)
    if honey_drop:
        _honey_drop(c, left + 72 * mm, height - 78 * mm, 1.6)

    c.setFillColor(GOLD)
    c.setFont("Helvetica-Bold", 10)
    draw(left + 82 * mm, height - 76 * mm, "MADE WITH REAL HONEY")

    # The marketing line the email wants removed.
    c.setFillColor(BERRY)
    c.setFont("Helvetica-BoldOblique", 13)
    draw(left, height - 100 * mm, "Start tapping, swishing & shaking your tail fins!")

    # Net weight, plus the printed ounce equivalent (an implied change).
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 20)
    draw(left, 24 * mm, "NET WT 480 g")
    c.setFont("Helvetica", 11)
    draw(left + 52 * mm, 25 * mm, "(16.9 oz)")

    c.setFont("Helvetica-Bold", 9)
    c.setFillColor(TEAL)
    draw(left, 16 * mm, "HIGH IN FIBRE")
    draw(left + 32 * mm, 16 * mm, "NO PALM OIL")
    draw(left + 66 * mm, 16 * mm, "V  SUITABLE FOR VEGETARIANS")

    # ---------------- BACK PANEL ----------------
    right = mid + 10 * mm
    top = height - 22 * mm
    c.setFillColor(INK)

    c.setFont("Helvetica-Bold", 10)
    draw(right, top, "INGREDIENTS")
    c.setFont("Helvetica", 8)
    ingredients = (
        "Wholegrain OAT flakes (58%), Dried berries (12%) (cranberries, "
        "blueberries, strawberries), Honey (9%), Coconut oil (6%), Sunflower oil (4%), "
        "ALMONDS (4%), Rice flour, Sea salt, Natural flavouring."
    )
    text = c.beginText(right, top - 10)
    text.setFont("Helvetica", 8)
    text.setLeading(10)
    for line in _wrap(t(ingredients), 92):
        text.textLine(line)
    c.drawText(text)

    c.setFont("Helvetica-Bold", 8)
    draw(right, top - 46, "ALLERGENS: Contains ALMONDS. May contain traces of other NUTS.")

    c.setFont("Helvetica", 8)
    draw(right, top - 60, "Sweetened only with honey - no refined sugar added.")

    # Nutrition table, including a per-pack column tied to the pack size.
    c.setFont("Helvetica-Bold", 10)
    draw(right, top - 80, "NUTRITION")
    c.setFont("Helvetica", 7.5)
    rows = [
        ("Typical values", "per 100 g", "per 50 g serving", "per pack (480 g)"),
        ("Energy", "1823 kJ / 436 kcal", "912 kJ / 218 kcal", "8750 kJ / 2093 kcal"),
        ("Fat", "16.2 g", "8.1 g", "77.8 g"),
        ("  of which saturates", "5.4 g", "2.7 g", "25.9 g"),
        ("Carbohydrate", "58.1 g", "29.1 g", "278.9 g"),
        ("  of which sugars", "19.4 g", "9.7 g", "93.1 g"),
        ("Fibre", "8.2 g", "4.1 g", "39.4 g"),
        ("Protein", "9.6 g", "4.8 g", "46.1 g"),
        ("Salt", "0.31 g", "0.16 g", "1.49 g"),
    ]
    y = top - 92
    for index, row in enumerate(rows):
        c.setFont("Helvetica-Bold" if index == 0 else "Helvetica", 7.5)
        draw(right, y, row[0])
        draw(right + 54 * mm, y, row[1])
        draw(right + 82 * mm, y, row[2])
        draw(right + 112 * mm, y, row[3])
        y -= 9.5

    c.setFont("Helvetica-Bold", 8)
    draw(right, y - 6, "About 10 servings per pack")

    c.setFont("Helvetica", 7.5)
    draw(right, y - 22, "Store in a cool, dry place. Once opened, reseal and use within 4 weeks.")
    draw(right, y - 32, "Best before: see top of pack.")
    draw(right, y - 46, "Dancing Fish Granola Co., Unit 7 Harbour Works, Bristol BS1 4TR, United Kingdom.")
    draw(right, y - 56, "Produced in the UK. www.dancingfishgranola.example")

    _barcode(c, right, 20 * mm, 42 * mm, 14 * mm, t(BARCODE_DIGITS) if barcode else "")

    c.setFont("Helvetica", 6.5)
    c.setFillColor(colors.HexColor("#777777"))
    draw(right + 60 * mm, 22 * mm, "Artwork v4  |  SKU DFG-BC-480  |  do not scale")

    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 14)
    for x, y, text in extras or []:
        c.drawString(x, y, text)

    c.showPage()
    c.save()
    return path


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def build_revisions() -> list[Path]:
    """The two revised packs the agency 'sends back', for the revision check.

    Mistakes made in the careless one: the honey claim is left in, the
    per-pack nutrition header still says 480 g, and "HIGH IN FIBRE" (on the
    do-not-change list) became "HIGH FIBRE".
    """
    title = "Dancing Fish Granola Co. - Berry Crunch 600 g - agency revision"
    return [
        build(OUT_V2_GOOD, replacements=GOOD_REVISION, honey_drop=False, barcode=False, title=title),
        build(OUT_V2_MISTAKES, replacements=MISTAKES_REVISION, honey_drop=False, barcode=False, title=title),
    ]


if __name__ == "__main__":
    for written in [build(), *build_revisions()]:
        print(f"Wrote {written}")
