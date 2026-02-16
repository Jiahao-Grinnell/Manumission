#!/usr/bin/env python3
"""
Combine selected page images into a single PDF and stamp FILE numbers.

Assumptions:
- Each page image is named like 0041.jpg (4-digit), but the script also tries 41.jpg
  and common extensions.

Dependencies:
  pip install pillow reportlab
"""

import argparse
import re
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageOps
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.units import inch

EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


def find_image(input_dir: Path, page: int) -> Optional[Path]:
    """Find a page image by trying multiple filename patterns and extensions."""
    stems = [f"{page:04d}", str(page)]
    for stem in stems:
        for ext in EXTS:
            p = input_dir / f"{stem}{ext}"
            if p.exists() and p.is_file():
                return p
            p2 = input_dir / f"{stem}{ext.upper()}"
            if p2.exists() and p2.is_file():
                return p2
    return None


def prepare_image(
    img_path: Path,
    tmp_dir: Path,
    max_long_side: int,
    jpeg_quality: int,
) -> Tuple[Path, int, int]:
    """
    Fix EXIF rotation, optionally downscale, and re-encode to JPEG for smaller PDFs.
    """
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)  # fixes orientation if needed
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")

        w, h = im.size
        long_side = max(w, h)

        if max_long_side > 0 and long_side > max_long_side:
            scale = max_long_side / float(long_side)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            im = im.resize((new_w, new_h), resample=Image.LANCZOS)
            w, h = im.size

        out_path = tmp_dir / (img_path.stem + ".jpg")
        # Pillow docs recommend avoiding >95 for JPEG quality (big files, little gain)
        im.save(
            out_path,
            format="JPEG",
            quality=jpeg_quality,
            optimize=True,
            progressive=True,
        )
        return out_path, w, h


def read_pages_file(pages_file: Path) -> List[int]:
    """
    Reads a pages file containing comma/space/newline-separated tokens like:
      0041, 0085, 0137
    Also supports ranges like 41-45 (optional).
    """
    text = pages_file.read_text(encoding="utf-8", errors="ignore")
    # split on commas or whitespace
    tokens = [t.strip() for t in re.split(r"[,\s]+", text) if t.strip()]

    pages: List[int] = []
    for tok in tokens:
        if "-" in tok:
            a, b = tok.split("-", 1)
            a_i, b_i = int(a), int(b)
            step = 1 if b_i >= a_i else -1
            pages.extend(list(range(a_i, b_i + step, step)))
        else:
            pages.append(int(tok))
    return pages


def make_pdf(
    input_dir: Path,
    output_pdf: Path,
    pages: List[int],
    max_long_side: int,
    jpeg_quality: int,
    margin_in: float,
    skip_missing: bool,
):
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    margin = margin_in * inch

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)

        items = []
        missing = []
        for p in pages:
            img = find_image(input_dir, p)
            if not img:
                missing.append(p)
                if skip_missing:
                    continue
                else:
                    continue

            processed_path, w, h = prepare_image(
                img_path=img,
                tmp_dir=tmp_dir,
                max_long_side=max_long_side,
                jpeg_quality=jpeg_quality,
            )
            items.append((p, processed_path, w, h))

        if missing and not skip_missing:
            raise FileNotFoundError(
                "Missing images for pages: " + ", ".join(f"{m:04d}" for m in missing)
            )
        if not items:
            raise RuntimeError("No images found to write into the PDF.")

        c = canvas.Canvas(str(output_pdf))
        total = len(items)

        for i, (page_no, img_path, w_px, h_px) in enumerate(items, start=1):
            ps = landscape(letter) if w_px > h_px else letter
            c.setPageSize(ps)
            pw, ph = ps

            stamp_h = 0.45 * inch
            avail_w = pw - 2 * margin
            avail_h = ph - 2 * margin - stamp_h

            scale = min(avail_w / w_px, avail_h / h_px)
            draw_w = w_px * scale
            draw_h = h_px * scale
            x = (pw - draw_w) / 2.0
            y = margin + stamp_h + (avail_h - draw_h) / 2.0

            c.drawImage(
                str(img_path),
                x,
                y,
                width=draw_w,
                height=draw_h,
                preserveAspectRatio=True,
                mask="auto",
            )

            # Stamp band + text
            band_y = margin
            c.setFillGray(1.0)
            c.rect(margin, band_y, pw - 2 * margin, stamp_h, fill=1, stroke=0)

            c.setFillGray(0.0)
            c.setFont("Helvetica", 10)
            c.drawString(margin + 6, band_y + 0.18 * inch, f"FILE: {page_no:04d}.txt")
            c.drawRightString(pw - margin - 6, band_y + 0.18 * inch, f"{i}/{total}")

            c.showPage()

        c.save()


def main():
    ap = argparse.ArgumentParser(
        description="Combine selected page images (from a pages.txt list) into a stamped PDF."
    )
    ap.add_argument("--input_dir", required=True, help="Folder containing images (e.g., 0041.jpg).")
    ap.add_argument("--pages_file", required=True, help="Text file containing page numbers separated by commas/spaces.")
    ap.add_argument("--output", required=True, help="Output PDF path.")
    ap.add_argument("--max_long_side", type=int, default=2200,
                    help="Downscale: longest side <= this many pixels. 0 disables resizing.")
    ap.add_argument("--jpeg_quality", type=int, default=85,
                    help="JPEG quality (1-95). Default 85 is a good clarity/size tradeoff.")
    ap.add_argument("--margin_in", type=float, default=0.5, help="Page margin (inches).")
    ap.add_argument("--skip_missing", action="store_true", help="Skip missing images instead of erroring.")
    args = ap.parse_args()

    pages = read_pages_file(Path(args.pages_file))
    make_pdf(
        input_dir=Path(args.input_dir),
        output_pdf=Path(args.output),
        pages=pages,
        max_long_side=args.max_long_side,
        jpeg_quality=args.jpeg_quality,
        margin_in=args.margin_in,
        skip_missing=args.skip_missing,
    )
    print(f"Saved PDF: {args.output}")


if __name__ == "__main__":
    main()


#pip install pillow reportlab
""" python make_pages_pdf_from_file.py --input_dir ./page_images --pages_file ./pages.txt --output reconciled_pages.pdf """
