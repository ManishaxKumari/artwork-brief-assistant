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


def _honey_drop(c: canvas.Canvas, x: float, y: float, scale: float = 1.0, colour=None) -> None:
    """A honey drop illustration - an implied change when honey is removed."""
    c.saveState()
    c.translate(x, y)
    c.scale(scale, scale)
    c.setFillColor(colour or GOLD)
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


# --------------------------------------------------------------------------
# Decoration - shapes only, never text, so the text layer is untouched
# --------------------------------------------------------------------------
#
# Every decoration is drawn the same way in the original and in every
# revision, so the picture comparison only ever sees what an agency really
# changed. Shapes that depend on a printed word (a claim's pill) are sized
# from the ORIGINAL wording, never from the edited one, for the same reason.

BERRY_DEEP = colors.HexColor("#6E1A3F")    # front of pack
PAPER = colors.HexColor("#FFF8EE")          # back of pack
CREAM_TEXT = colors.HexColor("#FFF6E8")
BLUSH = colors.HexColor("#F6DCE6")
ROW_TINT = colors.HexColor("#FBEDF2")
BROWN = colors.HexColor("#5A3A0A")
BLUEBERRY = colors.HexColor("#3B4A9C")
RASPBERRY = colors.HexColor("#D23A5B")
OAT_LIGHT = colors.HexColor("#E3B26B")
OAT_MID = colors.HexColor("#C98B4A")
OAT_DARK = colors.HexColor("#A8692F")
LEAF = colors.HexColor("#3E8E5A")
HONEY_PALE = colors.HexColor("#F9DE9C")
AMBER = colors.HexColor("#D9801A")


def _blueberry(c: canvas.Canvas, x: float, y: float, r: float) -> None:
    """A blueberry: a round berry with a small star-shaped crown."""
    c.setFillColor(BLUEBERRY)
    c.circle(x, y, r, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#28356F"))
    c.circle(x + r * 0.25, y + r * 0.35, r * 0.28, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#6F7FC9"))
    c.circle(x - r * 0.35, y + r * 0.3, r * 0.18, fill=1, stroke=0)


def _raspberry(c: canvas.Canvas, x: float, y: float, r: float) -> None:
    """A raspberry: a little cluster of drupelets with a leaf on top."""
    c.setFillColor(RASPBERRY)
    for dx, dy in [(0, 0), (-0.55, 0.35), (0.55, 0.35), (-0.5, -0.4), (0.5, -0.4), (0, 0.8), (0, -0.8)]:
        c.circle(x + dx * r, y + dy * r, r * 0.52, fill=1, stroke=0)
    c.setFillColor(LEAF)
    leaf = c.beginPath()
    leaf.moveTo(x, y + r * 1.2)
    leaf.curveTo(x + r * 0.9, y + r * 1.9, x + r * 1.4, y + r * 1.3, x + r * 1.5, y + r * 1.1)
    leaf.curveTo(x + r * 0.9, y + r * 1.0, x + r * 0.4, y + r * 1.0, x, y + r * 1.2)
    leaf.close()
    c.drawPath(leaf, fill=1, stroke=0)


def _granola(c: canvas.Canvas, x: float, y: float, scale: float = 1.0) -> None:
    """A heap of granola clusters, dotted with berries."""
    for dx, dy, r, colour in [
        (0, 0, 16, OAT_MID), (22, 6, 13, OAT_LIGHT), (-20, 4, 12, OAT_DARK),
        (8, 18, 11, OAT_LIGHT), (-8, 16, 9, OAT_MID), (30, -8, 9, OAT_DARK),
        (-30, -8, 10, OAT_LIGHT), (14, -12, 10, OAT_DARK),
    ]:
        c.setFillColor(colour)
        c.circle(x + dx * scale, y + dy * scale, r * scale, fill=1, stroke=0)
    _blueberry(c, x + 4 * scale, y + 6 * scale, 6 * scale)
    _raspberry(c, x - 16 * scale, y + 20 * scale, 4.5 * scale)
    _blueberry(c, x + 26 * scale, y + 14 * scale, 5 * scale)


def _wave_band(c: canvas.Canvas, x0: float, x1: float, y_low: float, y_high: float) -> None:
    """A cream band with wavy edges across the front, like water for the fish."""
    w = x1 - x0
    band = c.beginPath()
    band.moveTo(x0, y_low)
    band.curveTo(x0 + w * 0.3, y_low - 10, x0 + w * 0.6, y_low + 10, x1, y_low)
    band.lineTo(x1, y_high)
    band.curveTo(x0 + w * 0.65, y_high + 12, x0 + w * 0.35, y_high - 12, x0, y_high)
    band.close()
    c.setFillColor(CREAM)
    c.drawPath(band, fill=1, stroke=0)


def _pill(c: canvas.Canvas, x: float, y: float, w: float, h: float, *, fill=None, stroke=None) -> None:
    """A rounded pill shape, filled or outlined."""
    if fill is not None:
        c.setFillColor(fill)
    if stroke is not None:
        c.setStrokeColor(stroke)
        c.setLineWidth(0.9)
    c.roundRect(x, y, w, h, h / 2, fill=1 if fill is not None else 0, stroke=1 if stroke is not None else 0)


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
    `honey_drop` switches the honey badge (drop and gold pill) off,
    `barcode=False` leaves the barcode area as an empty white box,
    `fish=False` leaves out the mascot, and `extras` draws additional lines of
    text as (x pt, y pt, text) with y measured up from the bottom, PDF style
    (used to move a value to a different place on the pack).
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
    mid = width / 2
    left = 16 * mm

    # ---------------- FRONT PANEL: deep berry, cream wave ----------------
    c.setFillColor(BERRY_DEEP)
    c.rect(0, 0, mid, height, fill=1, stroke=0)
    _wave_band(c, 0, mid, y_low=height - 112 * mm, y_high=height - 64 * mm)

    # Fruit and granola in the corners, clear of every line of text.
    _blueberry(c, mid - 58, height - 34, 9)
    _raspberry(c, mid - 34, height - 58, 8)
    _blueberry(c, mid - 26, height - 26, 6)
    _granola(c, mid - 62, 165, 1.15)
    _raspberry(c, mid - 108, 214, 6)
    _blueberry(c, mid - 20, 222, 7)

    c.setFont("Helvetica", 7)
    c.setFillColor(BLUSH)
    draw(14 * mm, height - 8 * mm, "FRONT PANEL")

    c.setFillColor(CREAM_TEXT)
    c.setFont("Helvetica-Bold", 13)
    draw(left, height - 26 * mm, "Dancing Fish Granola Co.")

    c.setFont("Helvetica-Bold", 36)
    draw(left, height - 44 * mm, "BERRY CRUNCH")

    c.setFillColor(BLUSH)
    c.setFont("Helvetica-Oblique", 12)
    draw(left, height - 54 * mm, "Crunchy oat granola with real berries & honey")

    if fish:
        _fish(c, left + 8 * mm, height - 80 * mm, 1.5)
    if honey_drop:
        # The honey badge: a gold pill with the drop inside it.
        _pill(c, left + 66 * mm, height - 82 * mm, 62 * mm, 11 * mm, fill=HONEY_PALE)
        _honey_drop(c, left + 72 * mm, height - 78 * mm, 1.6, colour=AMBER)

    c.setFillColor(BROWN)
    c.setFont("Helvetica-Bold", 10)
    draw(left + 82 * mm, height - 76 * mm, "MADE WITH REAL HONEY")

    # The marketing line the email wants removed, on the cream wave.
    c.setFillColor(BERRY)
    c.setFont("Helvetica-BoldOblique", 13)
    draw(left, height - 100 * mm, "Start tapping, swishing & shaking your tail fins!")

    # Net weight on a cream badge, with the printed ounce equivalent.
    c.setFillColor(CREAM)
    c.roundRect(left - 9, 20 * mm, 76 * mm, 13 * mm, 6, fill=1, stroke=0)
    c.setFillColor(BERRY_DEEP)
    c.setFont("Helvetica-Bold", 20)
    draw(left, 24 * mm, "NET WT 480 g")
    c.setFillColor(BERRY)
    c.setFont("Helvetica", 11)
    draw(left + 52 * mm, 25 * mm, "(16.9 oz)")

    # Claims as outlined pills along the bottom strip.
    c.setFont("Helvetica-Bold", 9)
    for x, claim in (
        (left, "HIGH IN FIBRE"),
        (left + 32 * mm, "NO PALM OIL"),
        (left + 66 * mm, "V  SUITABLE FOR VEGETARIANS"),
    ):
        _pill(c, x - 6, 16 * mm - 5, c.stringWidth(claim, "Helvetica-Bold", 9) + 12, 15, stroke=BLUSH)
        c.setFillColor(CREAM_TEXT)
        draw(x, 16 * mm, claim)

    # ---------------- BACK PANEL: paper, berry header band ----------------
    c.setFillColor(PAPER)
    c.rect(mid, 0, width - mid, height, fill=1, stroke=0)
    c.setFillColor(BERRY_DEEP)
    c.rect(mid, height - 12 * mm, width - mid, 12 * mm, fill=1, stroke=0)
    c.setFont("Helvetica", 7)
    c.setFillColor(BLUSH)
    draw(mid + 8 * mm, height - 8 * mm, "BACK PANEL")

    right = mid + 10 * mm
    top = height - 22 * mm

    c.setFillColor(BERRY)
    c.setFont("Helvetica-Bold", 10)
    draw(right, top, "INGREDIENTS")
    ingredients = (
        "Wholegrain OAT flakes (58%), Dried berries (12%) (cranberries, "
        "blueberries, strawberries), Honey (9%), Coconut oil (6%), Sunflower oil (4%), "
        "ALMONDS (4%), Rice flour, Sea salt, Natural flavouring."
    )
    c.setFillColor(INK)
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

    # Nutrition table: a blush card, a berry header band, tinted alternate rows.
    c.setFillColor(BERRY)
    c.setFont("Helvetica-Bold", 10)
    draw(right, top - 80, "NUTRITION")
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
    first_y = top - 92
    table_x = right - 5
    table_w = width - table_x - 2 * mm   # wide enough for the per-pack column
    c.setFillColor(BLUSH)
    c.roundRect(table_x, first_y - 9.5 * (len(rows) - 1) - 4, table_w, 9.5 * len(rows) + 6, 5, fill=1, stroke=0)
    for index in range(len(rows)):
        band_y = first_y - 9.5 * index - 3
        if index == 0:
            c.setFillColor(BERRY_DEEP)
            c.roundRect(table_x, band_y, table_w, 11, 4, fill=1, stroke=0)
        elif index % 2 == 0:
            c.setFillColor(ROW_TINT)
            c.rect(table_x + 2, band_y, table_w - 4, 9.5, fill=1, stroke=0)
    y = first_y
    for index, row in enumerate(rows):
        c.setFillColor(CREAM_TEXT if index == 0 else INK)
        c.setFont("Helvetica-Bold" if index == 0 else "Helvetica", 7.5)
        draw(right, y, row[0])
        draw(right + 54 * mm, y, row[1])
        draw(right + 82 * mm, y, row[2])
        draw(right + 112 * mm, y, row[3])
        y -= 9.5

    c.setFillColor(BERRY_DEEP)
    c.setFont("Helvetica-Bold", 8)
    draw(right, y - 6, "About 10 servings per pack")

    c.setFillColor(INK)
    c.setFont("Helvetica", 7.5)
    draw(right, y - 22, "Store in a cool, dry place. Once opened, reseal and use within 4 weeks.")
    draw(right, y - 32, "Best before: see top of pack.")
    draw(right, y - 46, "Dancing Fish Granola Co., Unit 7 Harbour Works, Bristol BS1 4TR, United Kingdom.")
    draw(right, y - 56, "Produced in the UK. www.dancingfishgranola.example")

    # A small berry sprig in the empty bottom-right of the back panel.
    _raspberry(c, width - 34 * mm, 52 * mm, 6)
    _blueberry(c, width - 26 * mm, 48 * mm, 7)
    _blueberry(c, width - 19 * mm, 54 * mm, 5)

    _barcode(c, right, 20 * mm, 42 * mm, 14 * mm, t(BARCODE_DIGITS) if barcode else "")

    c.setFont("Helvetica", 6.5)
    c.setFillColor(colors.HexColor("#777777"))
    draw(right + 60 * mm, 22 * mm, "Artwork v4  |  SKU DFG-BC-480  |  do not scale")

    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 14)
    for x, y_extra, text_extra in extras or []:
        c.drawString(x, y_extra, text_extra)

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
