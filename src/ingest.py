"""Phase 1 - ingest the artwork and the email.

Turns any artwork file (PDF, PNG, JPG) into a list of `Page` objects carrying
a base64 PNG plus, for PDFs with a real text layer, text spans with bounding
boxes. Those spans are what later lets us *prove* a 'current value' is really
printed on the pack instead of trusting the model's reading.

CLI:
    python -m src.ingest samples/artwork.pdf
"""

from __future__ import annotations

import base64
import hashlib
import io
import sys
from pathlib import Path

from PIL import Image

from src.config import SETTINGS
from src.models import Artwork, Page, TextSpan

# PyMuPDF renamed its import from `fitz` to `pymupdf`. Support both.
try:  # pragma: no cover - import shim
    import pymupdf  # type: ignore
except ImportError:  # pragma: no cover
    import fitz as pymupdf  # type: ignore

PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


class UnsupportedArtwork(ValueError):
    """The file is not a PDF or a supported raster image."""


# --------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------


def downscale(image: Image.Image, max_side: int) -> Image.Image:
    """Shrink so the longest side is at most `max_side` px.

    Cost control (guide E4) and an API limit: very large pack artwork would
    otherwise be an expensive, slow request for no extra legibility.
    """
    longest = max(image.size)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(new_size, Image.LANCZOS)


def to_png_base64(image: Image.Image) -> tuple[str, int, int]:
    """Encode a PIL image as base64 PNG. Returns (b64, width, height)."""
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return (
        base64.b64encode(buffer.getvalue()).decode("ascii"),
        image.width,
        image.height,
    )


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------


# PyMuPDF's span "flags" bit for bold text.
_BOLD_FLAG = 16


def _is_bold(span: dict) -> bool:
    """True when PyMuPDF reports the span as bold, by flag or by font name.

    Some PDFs set the flag, others only name the font ("Helvetica-Bold"), so
    both are checked.
    """
    return bool(span.get("flags", 0) & _BOLD_FLAG) or "bold" in str(span.get("font", "")).lower()


def _load_pdf(path: Path) -> list[Page]:
    pages: list[Page] = []
    with pymupdf.open(path) as doc:
        page_count = min(len(doc), SETTINGS.max_pages)
        for index in range(page_count):
            pdf_page = doc[index]

            # Render to a PNG at the configured dpi, then downscale.
            pixmap = pdf_page.get_pixmap(dpi=SETTINGS.render_dpi)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            image = downscale(image, SETTINGS.max_image_px)
            png_b64, width_px, height_px = to_png_base64(image)

            # Pull the live text layer, if any, span by span with its bbox.
            spans: list[TextSpan] = []
            text_dict = pdf_page.get_text("dict")
            for block in text_dict.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = (span.get("text") or "").strip()
                        if not text:
                            continue
                        x0, y0, x1, y1 = span.get("bbox", (0, 0, 0, 0))
                        spans.append(
                            TextSpan(
                                text=text,
                                bbox=[float(x0), float(y0), float(x1), float(y1)],
                                page=index + 1,
                                bold=_is_bold(span),
                            )
                        )

            pages.append(
                Page(
                    number=index + 1,
                    png_base64=png_b64,
                    width_px=width_px,
                    height_px=height_px,
                    width_pt=float(pdf_page.rect.width),
                    height_pt=float(pdf_page.rect.height),
                    spans=spans,
                )
            )
    return pages


def _load_image(path: Path) -> list[Page]:
    with Image.open(path) as raw:
        image = downscale(raw.convert("RGB"), SETTINGS.max_image_px)
        png_b64, width_px, height_px = to_png_base64(image)
    # A flat image has no text layer, so `spans` stays empty and every
    # 'current value' can only ever be "read by the model", not "proved".
    return [
        Page(
            number=1,
            png_base64=png_b64,
            width_px=width_px,
            height_px=height_px,
            spans=[],
        )
    ]


def load_artwork(path: str | Path) -> Artwork:
    """Load a PDF or raster artwork file into page images plus text spans."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Artwork file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        return Artwork(path=str(path), file_kind="pdf", pages=_load_pdf(path))
    if suffix in IMAGE_SUFFIXES:
        return Artwork(path=str(path), file_kind="image", pages=_load_image(path))
    raise UnsupportedArtwork(
        f"{path.name}: expected a PDF or an image "
        f"({', '.join(sorted(PDF_SUFFIXES | IMAGE_SUFFIXES))})"
    )


def load_artwork_bytes(data: bytes, filename: str) -> Artwork:
    """Same as `load_artwork` but for an in-memory upload (Streamlit)."""
    suffix = Path(filename).suffix.lower() or ".pdf"
    tmp_dir = SETTINGS.repo_root / "outputs" / "_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{hashlib.sha256(data).hexdigest()[:16]}{suffix}"
    tmp_path.write_bytes(data)
    return load_artwork(tmp_path)


def load_email(path: str | Path) -> str:
    """Read the product-team email as plain text, verbatim apart from BOM."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Email file not found: {path}")
    return path.read_text(encoding="utf-8-sig")


def artwork_fingerprint(path: str | Path) -> str:
    """Stable hash of the artwork file, used as a cache key."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return digest[:16]


# --------------------------------------------------------------------------
# CLI (verification step P1.1)
# --------------------------------------------------------------------------


def _main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: python -m src.ingest <artwork.pdf|artwork.png> [email.txt]")
        return 2

    artwork = load_artwork(argv[1])
    print(f"File       : {artwork.path}")
    print(f"Kind       : {artwork.file_kind}")
    print(f"Pages      : {len(artwork.pages)}")
    print(f"Live text  : {'yes' if artwork.has_live_text else 'no (flat image)'}")
    for page in artwork.pages:
        print(
            f"  page {page.number}: {page.width_px}x{page.height_px} px, "
            f"{len(page.spans)} text spans"
        )

    spans = [s for p in artwork.pages for s in p.spans]
    if spans:
        print("\nFirst 20 text spans:")
        for span in spans[:20]:
            box = ", ".join(f"{v:.0f}" for v in span.bbox)
            print(f"  p{span.page} [{box}]  {span.text!r}")
    else:
        print("\nNo live text layer - grounding will rely on the model's reading.")

    # Save page 1 as a PNG so the user can open it and confirm the render.
    out_dir = SETTINGS.repo_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "page1_render.png"
    out_path.write_bytes(base64.b64decode(artwork.pages[0].png_base64))
    print(f"\nSaved render of page 1 to {out_path} - open it and check it looks right.")

    if len(argv) > 2:
        email = load_email(argv[2])
        print(f"\nEmail      : {len(email)} characters, {len(email.splitlines())} lines")

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main(sys.argv))
