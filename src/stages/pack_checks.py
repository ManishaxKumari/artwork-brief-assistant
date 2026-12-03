"""Pack checks - arithmetic and consistency checks on the printed text.

These check that what is printed on the pack agrees with itself: a barcode
whose check digit is right, ingredient percentages that add up, one net weight
everywhere, a nutrition panel whose columns follow from each other, allergens
emphasised in the ingredients list.

There is NO model call: every check is arithmetic or text matching on the
artwork's live text layer, so it is free, deterministic and runs with no API
key. A check only ever REPORTS a mismatch with the numbers that prove it. It
never suggests a replacement value (CLAUDE.md: never invent values) - a
finding becomes an open item for the product team.

The checks run on whatever artwork they are given, so the same code checks the
original pack at analysis time and the agency's revision in section 8.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from src.models import Artwork, Page, PackCheckReport, PackFinding, TextSpan
from src.normalise import grams_to_oz

# Plain names for each check, in the order they run. Shown in the UI and CLI.
CHECK_LABELS: dict[str, str] = {
    "barcode": "Barcode check digit",
    "ingredient_percentages": "Ingredient percentages",
    "net_weight": "Net weight, ounces and servings",
    "nutrition": "Nutrition panel arithmetic",
    "allergen_emphasis": "Allergen emphasis",
}


# --------------------------------------------------------------------------
# Barcode check digit (GS1)
# --------------------------------------------------------------------------

# 8 to 14 digits, optionally grouped with single spaces ("5 012345 678900"),
# not glued to other digits on either side.
_GTIN_PATTERN = re.compile(r"(?<!\d)\d(?: ?\d){7,13}(?!\d)")

# The GS1 barcode lengths: EAN-8, UPC-A (12), EAN-13, GTIN-14.
GTIN_LENGTHS = (8, 12, 13, 14)


def gtin_check_digit(body: str) -> int:
    """The GS1 check digit for a code without its last digit.

    Standard GS1 rule: starting from the RIGHTMOST digit of the body, multiply
    the digits by 3, 1, 3, 1, ... and add them up. The check digit is what
    takes that sum up to the next multiple of 10.
    """
    total = 0
    for position, digit in enumerate(reversed(body)):
        weight = 3 if position % 2 == 0 else 1
        total += int(digit) * weight
    return (10 - total % 10) % 10


def is_valid_gtin(code: str) -> bool:
    """True when `code` (spaces allowed) is a GS1 length with a correct check digit."""
    digits = code.replace(" ", "")
    if not digits.isdigit() or len(digits) not in GTIN_LENGTHS:
        return False
    return gtin_check_digit(digits[:-1]) == int(digits[-1])


def check_barcodes(artwork: Artwork) -> list[PackFinding]:
    """Every barcode number printed on the pack must have a correct check digit."""
    findings: list[PackFinding] = []
    for page in artwork.pages:
        for span in page.spans:
            for match in _GTIN_PATTERN.finditer(span.text):
                digits = match.group().replace(" ", "")
                if len(digits) not in GTIN_LENGTHS or is_valid_gtin(digits):
                    continue
                expected = gtin_check_digit(digits[:-1])
                findings.append(
                    PackFinding(
                        check="barcode",
                        title="Barcode check digit is wrong",
                        detail=(
                            f'The printed code "{match.group()}" ends in {digits[-1]}, but the GS1 '
                            f"check digit for its first {len(digits) - 1} digits is {expected}. "
                            "A scanner will reject it - confirm the code with the GS1 team."
                        ),
                        page=page.number,
                        bbox=span.bbox,
                    )
                )
    return findings


# --------------------------------------------------------------------------
# Ingredient percentages
# --------------------------------------------------------------------------

# "INGREDIENTS: a, b (5%), c." - the list runs to the first full stop that is
# followed by a space (so "0.5%" does not end it), or to an allergen statement.
_INGREDIENTS_PATTERN = re.compile(
    r"\bingredients\b\s*:?\s*(?P<list>.+?)(?=\.\s|\.$|\s+allergens?\b|$)",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")

# Ingredients under this share may be listed in any order after the others.
SMALL_INGREDIENT_PERCENT = 2.0


def joined_spans(page: Page) -> tuple[str, list[tuple[int, int, TextSpan]]]:
    """The page's live text joined with single spaces, plus where each span sits in it.

    Case is kept (the allergen check needs it). The positions let a match in
    the joined text be traced back to its span - and so to its bbox and font.
    """
    parts: list[str] = []
    placed: list[tuple[int, int, TextSpan]] = []
    pos = 0
    for span in page.spans:
        text = span.text.strip()
        if not text:
            continue
        if parts:
            pos += 1  # the joining space
        placed.append((pos, pos + len(text), span))
        parts.append(text)
        pos += len(text)
    return " ".join(parts), placed


def page_text(page: Page) -> str:
    """The page's live text, spans joined with single spaces (case kept)."""
    return joined_spans(page)[0]


def split_top_level(ingredients: str) -> list[str]:
    """Split a declaration on the commas that are not inside brackets.

    "Oats (58%), Berries (12%) (cranberries, blueberries)" gives two items:
    the berries' own contents stay with the berries.
    """
    items, depth, current = [], 0, ""
    for char in ingredients:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if char == "," and depth == 0:
            items.append(current.strip())
            current = ""
        else:
            current += char
    if current.strip():
        items.append(current.strip())
    return items


def declared_percentage(item: str) -> float | None:
    """The item's own percentage: the first "(n%)" directly in its first brackets.

    "Dried berries (12%) (cranberries (5%))" -> 12. A percentage deeper in the
    brackets belongs to a sub-ingredient and is not the item's own.
    """
    depth = 0
    for index, char in enumerate(item):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif depth == 1:
            match = _PERCENT.match(item, index)
            if match and (index == 0 or not item[index - 1].isdigit()):
                return float(match.group(1).replace(",", "."))
    return None


def _item_name(item: str) -> str:
    """'Dried berries (12%) (cranberries, ...)' -> 'Dried berries'."""
    return item.split("(")[0].strip() or item


def check_ingredient_percentages(artwork: Artwork) -> list[PackFinding]:
    """Declared percentages may not exceed 100% in total, and must not rise.

    Ingredients are declared in descending order of weight, so a later
    ingredient cannot have a higher percentage than an earlier one (except
    among the small ones, under 2%, which may be listed in any order).
    """
    findings: list[PackFinding] = []
    for page in artwork.pages:
        heading = next((s for s in page.spans if "ingredients" in s.text.lower()), None)
        for match in _INGREDIENTS_PATTERN.finditer(page_text(page)):
            declared = [
                (_item_name(item), pct)
                for item in split_top_level(match.group("list"))
                if (pct := declared_percentage(item)) is not None
            ]
            total = sum(pct for _, pct in declared)
            if total > 100:
                listed = " + ".join(f"{pct:g}%" for _, pct in declared)
                findings.append(
                    PackFinding(
                        check="ingredient_percentages",
                        title="Ingredient percentages add up to more than 100%",
                        detail=f"The declared percentages add up to {total:g}% ({listed}).",
                        page=page.number,
                        bbox=heading.bbox if heading else None,
                    )
                )
            for (before, before_pct), (after, after_pct) in zip(declared, declared[1:]):
                if after_pct > before_pct and after_pct > SMALL_INGREDIENT_PERCENT:
                    findings.append(
                        PackFinding(
                            check="ingredient_percentages",
                            title="Ingredient percentages are out of order",
                            detail=(
                                f"Ingredients are declared in descending order of weight, but "
                                f'"{after}" ({after_pct:g}%) comes after "{before}" ({before_pct:g}%).'
                            ),
                            page=page.number,
                            bbox=heading.bbox if heading else None,
                        )
                    )
    return findings


# --------------------------------------------------------------------------
# Net weight, ounces and servings
# --------------------------------------------------------------------------

_NUMBER = r"(\d+(?:[.,]\d+)?)"
# "NET WT 480 g", "Net weight: 0.6 kg", "net 480g"
_NET_WEIGHT = re.compile(rf"\bnet\s*(?:wt\.?|weight|contents)?\s*:?\s*{_NUMBER}\s*(kg|g)\b", re.IGNORECASE)
# "per pack (480 g)"
_PER_PACK = re.compile(rf"\bper\s+pack\s*\(\s*{_NUMBER}\s*(kg|g)\s*\)", re.IGNORECASE)
# "(16.9 oz)", "16.9oz"
_OUNCES = re.compile(rf"(?<![\d.]){_NUMBER}\s*oz\b", re.IGNORECASE)
# "per 50 g serving"
_SERVING_SIZE = re.compile(rf"\bper\s+{_NUMBER}\s*g\s+serving\b", re.IGNORECASE)
# "About 10 servings per pack", "10 servings per pack"
_SERVINGS = re.compile(rf"\b(about\s+|approx\.?\s+)?{_NUMBER}\s+servings?\s+per\s+pack\b", re.IGNORECASE)

# An ounce figure may differ from the exact conversion by this much (rounding).
OZ_TOLERANCE = 0.1


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def _grams(value: str, unit: str) -> float:
    return _number(value) * (1000 if unit.lower() == "kg" else 1)


def _span_for(page: Page, text: str) -> list[float] | None:
    """The bbox of the first span that contains `text`, if it sits in one span."""
    span = next((s for s in page.spans if text in s.text), None)
    return span.bbox if span else None


def check_net_weight(artwork: Artwork) -> list[PackFinding]:
    """One net weight everywhere, ounces that match it, servings that fit it.

    The reference is the net weight statement (or, if there is none, the
    per-pack figure). The ounce conversion is the one derivation the project
    allows (README: derivation versus invention), and here it only CHECKS a
    printed figure - it never writes one.
    """
    findings: list[PackFinding] = []
    for page in artwork.pages:
        text = page_text(page)

        # 1. Every gram figure for the whole pack must agree.
        weights = [(m.group(0), _grams(m.group(1), m.group(2))) for m in _NET_WEIGHT.finditer(text)]
        weights += [(m.group(0), _grams(m.group(1), m.group(2))) for m in _PER_PACK.finditer(text)]
        if not weights:
            continue
        reference_text, reference = weights[0]
        for printed, grams in weights[1:]:
            if grams != reference:
                findings.append(
                    PackFinding(
                        check="net_weight",
                        title="Two different pack weights are printed",
                        detail=f'"{reference_text}" says {reference:g} g, but "{printed}" says {grams:g} g.',
                        page=page.number,
                        bbox=_span_for(page, printed),
                    )
                )

        # 2. Every ounce figure must be the conversion of that weight.
        expected_oz = grams_to_oz(reference)
        for match in _OUNCES.finditer(text):
            printed_oz = _number(match.group(1))
            if abs(printed_oz - expected_oz) > OZ_TOLERANCE:
                findings.append(
                    PackFinding(
                        check="net_weight",
                        title="The ounce figure does not match the net weight",
                        detail=(
                            f'"{match.group(0)}" is printed, but {reference:g} g is '
                            f"{expected_oz:g} oz ({reference_text})."
                        ),
                        page=page.number,
                        bbox=_span_for(page, match.group(0)),
                    )
                )

        # 3. "About N servings" must fit the weight and the serving size.
        size = _SERVING_SIZE.search(text)
        servings = _SERVINGS.search(text)
        if size and servings:
            serving_g = _number(size.group(1))
            printed = _number(servings.group(2))
            exact = reference / serving_g
            approximate = bool(servings.group(1))
            fits = round(exact) == printed if approximate else abs(exact - printed) < 1e-9
            if not fits:
                findings.append(
                    PackFinding(
                        check="net_weight",
                        title="The number of servings does not fit the pack weight",
                        detail=(
                            f'"{servings.group(0)}" is printed, but {reference:g} g in '
                            f"{serving_g:g} g servings is {exact:g} servings."
                        ),
                        page=page.number,
                        bbox=_span_for(page, servings.group(0)),
                    )
                )
    return findings


# --------------------------------------------------------------------------
# Nutrition panel arithmetic
# --------------------------------------------------------------------------

_PER_100 = re.compile(r"^per\s+100\s*(?:g|ml)$", re.IGNORECASE)
_PER_SERVING_HEADER = re.compile(rf"^per\s+{_NUMBER}\s*g\s+serving$", re.IGNORECASE)
_PER_PACK_HEADER = re.compile(rf"^per\s+pack\s*\(\s*{_NUMBER}\s*(kg|g)\s*\)$", re.IGNORECASE)
_VALUE = re.compile(r"\d+(?:[.,]\d+)?")

# Spans whose vertical centres are this close (PDF points) are on one row,
# and a value belongs to a column when it starts this close to its header.
ROW_TOLERANCE = 2.0
COLUMN_TOLERANCE = 6.0


def _decimals(value: str) -> int:
    """How many decimals a printed number has: '77.8' -> 1, '8750' -> 0."""
    value = value.replace(",", ".")
    return len(value.split(".")[1]) if "." in value else 0


def _centre_y(bbox: list[float]) -> float:
    return (bbox[1] + bbox[3]) / 2


def _cell(page: Page, column_x: float, row_y: float):
    """The span that sits in this column on this row, if any."""
    return next(
        (
            s
            for s in page.spans
            if abs(s.bbox[0] - column_x) <= COLUMN_TOLERANCE
            and abs(_centre_y(s.bbox) - row_y) <= ROW_TOLERANCE
        ),
        None,
    )


def _label(page: Page, header_x: float, row_y: float) -> str:
    """The row's name: the left-most span on the row, left of the value columns."""
    candidates = [
        s for s in page.spans
        if abs(_centre_y(s.bbox) - row_y) <= ROW_TOLERANCE and s.bbox[0] < header_x - COLUMN_TOLERANCE
    ]
    return min(candidates, key=lambda s: s.bbox[0]).text.strip() if candidates else "a row"


def _follows(per_100: str, printed: str, factor: float) -> tuple[bool, float]:
    """Does `printed` equal per_100 x factor, allowing for how both were rounded?

    Both figures are rounded on the pack, so the tolerance is half a unit of
    the printed figure's last decimal, plus half a unit of the per-100 figure's
    last decimal scaled up by the factor. Returns (follows, the exact product).
    """
    exact = float(per_100.replace(",", ".")) * factor
    tolerance = 0.5 * 10 ** -_decimals(printed) + 0.5 * 10 ** -_decimals(per_100) * factor
    return abs(float(printed.replace(",", ".")) - exact) <= tolerance + 1e-9, exact


def check_nutrition(artwork: Artwork) -> list[PackFinding]:
    """The per-serving and per-pack columns must follow from the per-100 g column.

    Reads the table from text positions: the header row gives each column's x
    position, and every row below it is matched to those columns. A column
    that does not follow is reported once, with how many rows differ and one
    worked example - never with replacement figures, which only the product
    team can supply.
    """
    findings: list[PackFinding] = []
    for page in artwork.pages:
        per_100 = next((s for s in page.spans if _PER_100.match(s.text.strip())), None)
        if per_100 is None:
            continue
        header_y = _centre_y(per_100.bbox)

        # The columns to check, each with its weight in grams.
        columns = []
        for span in page.spans:
            if abs(_centre_y(span.bbox) - header_y) > ROW_TOLERANCE:
                continue
            if m := _PER_SERVING_HEADER.match(span.text.strip()):
                columns.append((span, _number(m.group(1))))
            elif m := _PER_PACK_HEADER.match(span.text.strip()):
                columns.append((span, _grams(m.group(1), m.group(2))))

        # The value rows: every distinct row below the header with a per-100 value.
        row_ys = sorted(
            {
                round(_centre_y(s.bbox), 1)
                for s in page.spans
                if abs(s.bbox[0] - per_100.bbox[0]) <= COLUMN_TOLERANCE
                and _centre_y(s.bbox) > header_y + ROW_TOLERANCE
                and _VALUE.search(s.text)
            }
        )

        for header, grams in columns:
            factor = grams / 100
            wrong: list[str] = []
            example = ""
            for row_y in row_ys:
                base, cell = _cell(page, per_100.bbox[0], row_y), _cell(page, header.bbox[0], row_y)
                if base is None or cell is None:
                    continue
                for base_value, printed in zip(_VALUE.findall(base.text), _VALUE.findall(cell.text)):
                    ok, exact = _follows(base_value, printed, factor)
                    if not ok:
                        name = _label(page, per_100.bbox[0], row_y)
                        wrong.append(name)
                        if not example:
                            example = (
                                f"{name}: {base_value} per 100 g x {factor:g} = {round(exact, 3):g}, "
                                f"but {printed} is printed"
                            )
                        break  # one mismatch is enough to count the row
            if wrong:
                findings.append(
                    PackFinding(
                        check="nutrition",
                        title=f'The "{header.text.strip()}" column does not follow from per 100 g',
                        detail=(
                            f"{len(wrong)} of {len(row_ys)} rows differ ({', '.join(wrong)}). "
                            f"For example, {example}. The product team must confirm the figures."
                        ),
                        page=page.number,
                        bbox=header.bbox,
                    )
                )
    return findings


# --------------------------------------------------------------------------
# Allergen emphasis
# --------------------------------------------------------------------------

_ALLERGENS_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "allergens.md"


def load_allergen_words(text: str | None = None) -> dict[str, str]:
    """Every allergen word -> its group, read from src/knowledge/allergens.md.

    Data, not code: lines look like "- Milk: milk, butter, cream". Pass `text`
    to parse something else (the tests do).
    """
    if text is None:
        text = _ALLERGENS_PATH.read_text(encoding="utf-8")
    words: dict[str, str] = {}
    for line in text.splitlines():
        if not line.startswith("- ") or ":" not in line:
            continue
        group, listed = line[2:].split(":", 1)
        for word in listed.split(","):
            if word.strip():
                words[word.strip().lower()] = group.strip()
    return words


def check_allergen_emphasis(artwork: Artwork) -> list[PackFinding]:
    """Every allergen in the ingredients list must stand out: bold or CAPITALS.

    A word counts as emphasised when it is printed in capitals, or when the
    span it sits in is set in a bold font. Common UK/EU labelling practice,
    not a legal verdict - see src/knowledge/allergens.md.
    """
    words = load_allergen_words()
    # Longest first, so "brazil nuts" wins over "nuts"-like shorter entries.
    alternatives = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    pattern = re.compile(rf"\b(?:{alternatives})\b", re.IGNORECASE)

    findings: list[PackFinding] = []
    for page in artwork.pages:
        text, placed = joined_spans(page)
        for ingredients in _INGREDIENTS_PATTERN.finditer(text):
            offset = ingredients.start("list")
            plain: list[str] = []
            for match in pattern.finditer(ingredients.group("list")):
                at = offset + match.start()
                span = next((sp for start, end, sp in placed if start <= at < end), None)
                if match.group(0).isupper() or (span is not None and span.bold):
                    continue
                if match.group(0) not in plain:
                    plain.append(match.group(0))
            if plain:
                groups = sorted({words[w.lower()] for w in plain})
                listed = ", ".join(f'"{w}"' for w in plain)
                findings.append(
                    PackFinding(
                        check="allergen_emphasis",
                        title="Allergens in the ingredients list are not emphasised",
                        detail=(
                            f"{listed} ({', '.join(groups)}) "
                            f"{'is' if len(plain) == 1 else 'are'} printed like the rest of the list. "
                            "Allergens should stand out - in bold or in capitals."
                        ),
                        page=page.number,
                        bbox=next(
                            (sp.bbox for start, end, sp in placed if start <= offset < end), None
                        ),
                    )
                )
    return findings


# --------------------------------------------------------------------------
# Running the checks
# --------------------------------------------------------------------------

# name -> function. A new check is one function plus one line here.
CHECKS: dict[str, Callable[[Artwork], list[PackFinding]]] = {
    "barcode": check_barcodes,
    "ingredient_percentages": check_ingredient_percentages,
    "net_weight": check_net_weight,
    "nutrition": check_nutrition,
    "allergen_emphasis": check_allergen_emphasis,
}


def run_pack_checks(artwork: Artwork) -> PackCheckReport:
    """Run every pack check on one artwork. Pure: no model call, no file I/O."""
    if not artwork.has_live_text:
        return PackCheckReport(
            notes=[
                "The artwork has no live text layer (a flat image), so the pack "
                "checks could not read any numbers. Check them by eye."
            ]
        )
    report = PackCheckReport()
    for name, check in CHECKS.items():
        report.checks_run.append(name)
        report.findings.extend(check(artwork))
    return report
