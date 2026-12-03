"""Picture comparison - which areas OUTSIDE the text changed between two artworks.

Text matching cannot see pictures: the honey drop, the fish mascot, the
barcode bars. This compares the two rendered pages pixel by pixel instead.

Steps, per page:
  1. decode both renders to greyscale (they come from the same renderer at the
     same resolution, so an untouched area is pixel-identical)
  2. mark every pixel that differs by more than a small threshold
  3. blank out every text box of BOTH versions - text has its own checks,
     and re-set type would otherwise show up everywhere
  4. group what is left into rectangles on a coarse grid

No model call, deterministic. It says WHERE pixels changed, not WHAT changed:
it never claims a picture was "removed" or "replaced" - the verdict rules in
verify_revision only use it to rule things out ("no picture changed at all").
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from src.models import Page, PictureChange

# A pixel counts as changed when its grey level moves by more than this (0-255).
PIXEL_THRESHOLD = 40
# Text boxes are blanked with this much padding (pixels), for anti-aliasing.
TEXT_PADDING_PX = 3
# Changed pixels are grouped on a grid of cells this many pixels wide...
CELL_PX = 12
# ...and a cell only counts when at least this many of its pixels changed.
MIN_CHANGED_PIXELS = 4


def _greyscale(page: Page) -> np.ndarray | None:
    """The page render as a 2-D array of grey levels, or None if there is none."""
    if not page.png_base64:
        return None
    image = Image.open(io.BytesIO(base64.b64decode(page.png_base64))).convert("L")
    return np.asarray(image, dtype=np.int16)


def _text_mask(shape: tuple[int, int], pages: list[Page], scale: float) -> np.ndarray:
    """True wherever any text box of the given pages sits (in pixels)."""
    mask = np.zeros(shape, dtype=bool)
    for page in pages:
        for span in page.spans:
            x0, y0, x1, y1 = (v * scale for v in span.bbox)
            mask[
                max(0, int(y0) - TEXT_PADDING_PX) : int(y1) + TEXT_PADDING_PX + 1,
                max(0, int(x0) - TEXT_PADDING_PX) : int(x1) + TEXT_PADDING_PX + 1,
            ] = True
    return mask


def _regions(cells: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Group touching changed cells (8 neighbours) into (row0, col0, row1, col1) boxes."""
    seen = np.zeros_like(cells, dtype=bool)
    boxes = []
    rows, cols = cells.shape
    for r in range(rows):
        for c in range(cols):
            if not cells[r, c] or seen[r, c]:
                continue
            stack, box = [(r, c)], [r, c, r, c]
            seen[r, c] = True
            while stack:
                y, x = stack.pop()
                box = [min(box[0], y), min(box[1], x), max(box[2], y), max(box[3], x)]
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < rows and 0 <= nx < cols and cells[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            boxes.append(tuple(box))
    return boxes


def compare_page(before: Page, after: Page) -> list[PictureChange] | None:
    """Areas outside all text where `after` differs from `before`.

    Returns None when the two pages cannot be compared (no render, different
    sizes, or no page size in points to map pixels back to the PDF).
    """
    a, b = _greyscale(before), _greyscale(after)
    if a is None or b is None or a.shape != b.shape or not before.width_pt:
        return None

    scale = a.shape[1] / before.width_pt  # pixels per PDF point
    changed = np.abs(a - b) > PIXEL_THRESHOLD
    changed &= ~_text_mask(a.shape, [before, after], scale)

    # Count changed pixels per grid cell (pad to a whole number of cells first).
    rows, cols = -(-a.shape[0] // CELL_PX), -(-a.shape[1] // CELL_PX)
    padded = np.zeros((rows * CELL_PX, cols * CELL_PX), dtype=bool)
    padded[: a.shape[0], : a.shape[1]] = changed
    per_cell = padded.reshape(rows, CELL_PX, cols, CELL_PX).sum(axis=(1, 3))

    changes = []
    for r0, c0, r1, c1 in _regions(per_cell >= MIN_CHANGED_PIXELS):
        changes.append(
            PictureChange(
                page=after.number,
                bbox=[
                    round(c0 * CELL_PX / scale, 1),
                    round(r0 * CELL_PX / scale, 1),
                    round((c1 + 1) * CELL_PX / scale, 1),
                    round((r1 + 1) * CELL_PX / scale, 1),
                ],
            )
        )
    return changes
