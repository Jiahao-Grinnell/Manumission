import os
import fitz  # PyMuPDF

def render_pages_for_ocr(pdf_path: str, out_dir: str = "page_images", dpi: int = 350):
    """
    Render each PDF page to a high-DPI PNG for best OCR results.
    (Better than extracting embedded images, which may be compressed/downsampled.)
    """
    os.makedirs(out_dir, exist_ok=True)

    doc = fitz.open(pdf_path)
    total_pages = doc.page_count

    print(f"PDF: {pdf_path}")
    print(f"Pages: {total_pages}")
    print(f"Output folder: {out_dir}")
    print(f"DPI: {dpi}\n")

    for i in range(total_pages):
        page = doc.load_page(i)
        page_number = i + 1  # 1-based numbering

        # PyMuPDF supports direct dpi=... rendering
        # Docs: page.get_pixmap(dpi=300) is recommended for OCR-quality images.
        pix = page.get_pixmap(dpi=dpi, alpha=False)  # alpha=False keeps it simpler for OCR
        out_path = os.path.join(out_dir, f"{page_number:04d}.png")
        pix.save(out_path)

        print(f"[RENDER] Page {page_number:4d}: saved {out_path}")

    doc.close()
    print("\nDone!")

if __name__ == "__main__":
    PDF_PATH = "pdf.pdf"  # change if needed
    render_pages_for_ocr(PDF_PATH, out_dir="page_images", dpi=350)
