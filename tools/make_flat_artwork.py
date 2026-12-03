"""Generate flat-image versions of the Berry Crunch packs: no text layer at all.

A JPG or PNG of a pack has pixels but no selectable text, so nothing can be
matched as text. These samples exist to prove the assistant then falls back
to "check by eye" everywhere and never claims a row is done without proof.

  * example_artwork_flat.png         the original pack, as a PNG
  * example_artwork_v2_good_flat.jpg the good agency revision, as a JPG

Run:  python -m tools.make_flat_artwork   (needs the PDFs; builds them if missing)
"""

from __future__ import annotations

from pathlib import Path

try:  # PyMuPDF renamed its import from `fitz` to `pymupdf`.
    import pymupdf
except ImportError:  # pragma: no cover - older PyMuPDF
    import fitz as pymupdf  # type: ignore

from PIL import Image

from tools.make_example_artwork import OUT, OUT_V2_GOOD, SAMPLES, build, build_revisions

OUT_FLAT_PNG = SAMPLES / "example_artwork_flat.png"
OUT_FLAT_V2_JPG = SAMPLES / "example_artwork_v2_good_flat.jpg"

# Enough to read every word by eye, small enough to keep the repo light.
DPI = 110


def _render(pdf: Path, out: Path) -> Path:
    """Render page 1 of `pdf` to an image file (format from the file extension)."""
    with pymupdf.open(pdf) as document:
        pixmap = document[0].get_pixmap(dpi=DPI)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    if out.suffix.lower() in (".jpg", ".jpeg"):
        image.save(out, quality=85)
    else:
        image.save(out, optimize=True)
    return out


def build_flat() -> list[Path]:
    """Both flat images, rendering the source PDFs first if they are missing."""
    if not OUT.exists():
        build()
    if not OUT_V2_GOOD.exists():
        build_revisions()
    return [_render(OUT, OUT_FLAT_PNG), _render(OUT_V2_GOOD, OUT_FLAT_V2_JPG)]


if __name__ == "__main__":
    for written in build_flat():
        print(f"Wrote {written}")
