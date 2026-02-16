import os
import fitz  # PyMuPDF

def extract_images_by_page(pdf_path: str, out_dir: str = "page_images", render_if_missing: bool = False, dpi: int = 200):
    """
    Extract (largest) embedded image from each page of a PDF and save as page-numbered files.
    If a page has no embedded image and render_if_missing=True, render the page to PNG.
    """
    os.makedirs(out_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    total_pages = doc.page_count

    print(f"PDF: {pdf_path}")
    print(f"Pages: {total_pages}")
    print(f"Output folder: {out_dir}\n")

    for i in range(total_pages):
        page = doc.load_page(i)
        page_number = i + 1  # 1-based page numbering

        # Get all images on the page
        img_list = page.get_images(full=True)

        if img_list:
            # Pick the largest image (by pixel area)
            best = None
            best_area = -1

            for img in img_list:
                xref = img[0]
                img_info = doc.extract_image(xref)
                w = img_info.get("width", 0)
                h = img_info.get("height", 0)
                area = w * h

                if area > best_area:
                    best_area = area
                    best = img_info

            img_bytes = best["image"]
            ext = best["ext"]  # e.g., "jpg", "png"

            # Name as page number (zero-padded)
            out_path = os.path.join(out_dir, f"{page_number:04d}.{ext}")

            with open(out_path, "wb") as f:
                f.write(img_bytes)

            print(f"[OK] Page {page_number:4d}: saved {out_path}")

        else:
            # No embedded image found
            if render_if_missing:
                # Render the whole page as PNG
                zoom = dpi / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat)
                out_path = os.path.join(out_dir, f"{page_number:04d}.png")
                pix.save(out_path)
                print(f"[RENDER] Page {page_number:4d}: saved {out_path}")
            else:
                print(f"[SKIP] Page {page_number:4d}: no images found")

    doc.close()
    print("\nDone!")


PDF_PATH = "pdf.pdf"  # change if needed
extract_images_by_page(
    pdf_path=PDF_PATH,
    out_dir="page_images",
    render_if_missing=False,   # change to True if you want PNG rendering fallback
    dpi=200
    )
