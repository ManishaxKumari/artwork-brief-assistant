"""Generate a second Berry Crunch artwork: a two-page portrait bag.

The first stand-in (tools/make_example_artwork.py) is one landscape sheet with
front and back side by side. This one is laid out differently on purpose:

  * portrait bag panels, 120 x 190 mm
  * page 1 is the FRONT, page 2 is the BACK - so the pipeline and the checks
    have to read across pages
  * the same printed wording as the first pack, so the committed sample brief
    applies to it unchanged and the two layouts can be compared like for like

Plus two agency revisions of the bag, with DIFFERENT mistakes from the first
pack's careless revision:

  * example_bag_v2_good.pdf      every brief row with a value done
  * example_bag_v2_mistakes.pdf  the ounce figure left at 16.9 oz, coconut oil
                                 left in the ingredients, and "NO PALM OIL"
                                 (on the do-not-change list) became
                                 "PALM OIL FREE"

Run:  python -m tools.make_bag_artwork
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from tools.make_example_artwork import (
    BARCODE_DIGITS,
    BERRY,
    CREAM,
    GOLD,
    GOOD_REVISION,
    INK,
    SAMPLES,
    TEAL,
    _barcode,
    _fish,
    _honey_drop,
    _wrap,
)

OUT_BAG = SAMPLES / "example_bag.pdf"
OUT_BAG_V2_GOOD = SAMPLES / "example_bag_v2_good.pdf"
OUT_BAG_V2_MISTAKES = SAMPLES / "example_bag_v2_mistakes.pdf"

PAGE = (120 * mm, 190 * mm)  # portrait bag panel

# The careless bag revision: three different mistakes from the first pack's.
BAG_MISTAKES_REVISION: dict[str, str] = {
    **{k: v for k, v in GOOD_REVISION.items() if k not in ("(16.9 oz)", "Coconut oil (6%), ")},
    "NO PALM OIL": "PALM OIL FREE",  # reworded a claim the brief says not to change
}


def build_bag(
    path: Path = OUT_BAG,
    *,
    replacements: dict[str, str] | None = None,
    honey_drop: bool = True,
    barcode: bool = True,
    title: str = "Dancing Fish Granola Co. - Berry Crunch 480 g bag - artwork v4",
) -> Path:
    """Draw the two-page bag. With no arguments this is the original 480 g bag.

    The keyword arguments work as in tools.make_example_artwork.build:
    `replacements` swaps text before it is drawn (empty removes it),
    `honey_drop=False` leaves out the honey drop, `barcode=False` leaves the
    barcode area as an empty white box.
    """
    edits = replacements or {}

    def t(text: str) -> str:
        for old, new in edits.items():
            text = text.replace(old, new)
        return text

    def draw(x: float, y: float, text: str) -> None:
        text = t(text)
        if text.strip():
            c.drawString(x, y, text)

    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = PAGE
    c = canvas.Canvas(str(path), pagesize=PAGE)
    c.setTitle(title)
    left = 10 * mm

    # ---------------- PAGE 1: FRONT ----------------
    c.setFillColor(CREAM)
    c.rect(0, 0, width, height, fill=1, stroke=0)
    c.setFont("Helvetica", 6)
    c.setFillColor(colors.HexColor("#999999"))
    draw(left, height - 6 * mm, "FRONT OF BAG")

    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 11)
    draw(left, height - 18 * mm, "Dancing Fish Granola Co.")

    c.setFillColor(BERRY)
    c.setFont("Helvetica-Bold", 30)
    draw(left, height - 34 * mm, "BERRY CRUNCH")

    c.setFillColor(INK)
    c.setFont("Helvetica-Oblique", 9.5)
    draw(left, height - 42 * mm, "Crunchy oat granola with real berries & honey")

    # Mascot centred, the honey drop and claim stacked under it.
    _fish(c, width / 2 - 50, height - 80 * mm, 1.6)
    if honey_drop:
        _honey_drop(c, left + 6 * mm, height - 104 * mm, 1.4)
    c.setFillColor(GOLD)
    c.setFont("Helvetica-Bold", 9)
    draw(left + 12 * mm, height - 106 * mm, "MADE WITH REAL HONEY")

    c.setFillColor(BERRY)
    c.setFont("Helvetica-BoldOblique", 8.5)
    draw(left, height - 122 * mm, "Start tapping, swishing & shaking your tail fins!")

    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 7.5)
    draw(left, 34 * mm, "HIGH IN FIBRE")
    draw(left + 28 * mm, 34 * mm, "NO PALM OIL")
    draw(left + 54 * mm, 34 * mm, "V  SUITABLE FOR VEGETARIANS")

    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 18)
    draw(left, 16 * mm, "NET WT 480 g")
    c.setFont("Helvetica", 10)
    draw(left + 46 * mm, 17 * mm, "(16.9 oz)")
    c.showPage()

    # ---------------- PAGE 2: BACK ----------------
    c.setFillColor(CREAM)
    c.rect(0, 0, width, height, fill=1, stroke=0)
    c.setFont("Helvetica", 6)
    c.setFillColor(colors.HexColor("#999999"))
    draw(left, height - 6 * mm, "BACK OF BAG")

    top = height - 16 * mm
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 9)
    draw(left, top, "INGREDIENTS")
    ingredients = (
        "Wholegrain OAT flakes (58%), Dried berries (12%) (cranberries, "
        "blueberries, strawberries), Honey (9%), Coconut oil (6%), Sunflower oil (4%), "
        "ALMONDS (4%), Rice flour, Sea salt, Natural flavouring."
    )
    text = c.beginText(left, top - 10)
    text.setFont("Helvetica", 7)
    text.setLeading(9)
    for line in _wrap(t(ingredients), 70):
        text.textLine(line)
    c.drawText(text)

    c.setFont("Helvetica-Bold", 7)
    draw(left, top - 58, "ALLERGENS: Contains ALMONDS. May contain traces of other NUTS.")
    c.setFont("Helvetica", 7)
    draw(left, top - 70, "Sweetened only with honey - no refined sugar added.")

    c.setFont("Helvetica-Bold", 9)
    draw(left, top - 90, "NUTRITION")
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
    y = top - 102
    for index, row in enumerate(rows):
        c.setFont("Helvetica-Bold" if index == 0 else "Helvetica", 5.8)
        draw(left, y, row[0])
        draw(left + 24 * mm, y, row[1])
        draw(left + 47 * mm, y, row[2])
        draw(left + 72 * mm, y, row[3])
        y -= 8.5

    c.setFont("Helvetica-Bold", 7)
    draw(left, y - 6, "About 10 servings per pack")
    c.setFont("Helvetica", 6)
    draw(left, y - 20, "Store in a cool, dry place. Once opened, reseal and use within 4 weeks.")
    draw(left, y - 29, "Best before: see top of pack.")
    draw(left, y - 41, "Dancing Fish Granola Co., Unit 7 Harbour Works, Bristol BS1 4TR, United Kingdom.")
    draw(left, y - 50, "Produced in the UK. www.dancingfishgranola.example")

    _barcode(c, left, 14 * mm, 38 * mm, 13 * mm, t(BARCODE_DIGITS) if barcode else "")
    c.setFont("Helvetica", 5.5)
    c.setFillColor(colors.HexColor("#777777"))
    draw(left + 50 * mm, 14 * mm, "Artwork v4  |  SKU DFG-BC-480  |  do not scale")

    c.showPage()
    c.save()
    return path


def build_bag_revisions() -> list[Path]:
    """The bag's two agency revisions (see the module docstring for the mistakes)."""
    title = "Dancing Fish Granola Co. - Berry Crunch 600 g bag - agency revision"
    return [
        build_bag(OUT_BAG_V2_GOOD, replacements=GOOD_REVISION, honey_drop=False, barcode=False, title=title),
        build_bag(OUT_BAG_V2_MISTAKES, replacements=BAG_MISTAKES_REVISION, honey_drop=False, barcode=False, title=title),
    ]


if __name__ == "__main__":
    for written in [build_bag(), *build_bag_revisions()]:
        print(f"Wrote {written}")
