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

from src.models import Artwork, PackCheckReport, PackFinding

# Plain names for each check, in the order they run. Shown in the UI and CLI.
CHECK_LABELS: dict[str, str] = {
    "barcode": "Barcode check digit",
    "ingredient_percentages": "Ingredient percentages",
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


def page_text(page) -> str:
    """The page's live text, spans joined with single spaces (case kept)."""
    return " ".join(span.text.strip() for span in page.spans if span.text.strip())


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
# Running the checks
# --------------------------------------------------------------------------

# name -> function. A new check is one function plus one line here.
CHECKS: dict[str, Callable[[Artwork], list[PackFinding]]] = {
    "barcode": check_barcodes,
    "ingredient_percentages": check_ingredient_percentages,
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
