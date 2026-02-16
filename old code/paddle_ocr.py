"""
paddle_ocr.py  (PaddleOCR 3.x / PaddleX pipeline compatible)

Goal:
- OCR printed ENGLISH text from scanned pages
- filter out obvious non-English/noise lines (Arabic, handwriting artifacts, stamps, etc.)
- output one .txt per image

Key fixes vs older PaddleOCR 2.x examples:
- PaddleOCR 3.x: use `predict()` (recommended) instead of deprecated `ocr()`
- PaddleOCR 3.x returns result objects/dicts (with res/json), not `[box, (text, score)]` tuples
  (PaddleOCR 3.x pipeline usage + PaddleX OCR pipeline docs)  :contentReference[oaicite:0]{index=0}
"""

import os
import re
import time
from pathlib import Path

import cv2
import numpy as np


# ---------------------------
# (Windows) Ensure Paddle bundled DLLs resolve first
# ---------------------------
# If you don't need this, you can remove it, but it's helpful on Windows.
try:
    import paddle  # noqa: E402

    paddle_libs = Path(paddle.__file__).resolve().parent / "libs"
    if paddle_libs.exists():
        os.add_dll_directory(str(paddle_libs))
except Exception:
    # Don't hard-fail here; user may be on non-Windows or already configured.
    pass


# ---------------------------
# PaddleOCR 3.x
# ---------------------------
from paddleocr import PaddleOCR  # noqa: E402


# ---------------------------
# 1) Image enhancement
# ---------------------------
def enhance_gray(img_bgr, target_long=2600):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    long_side = max(h, w)

    # downscale very large images for speed (keep details)
    if target_long and long_side > target_long:
        scale = target_long / float(long_side)
        gray = cv2.resize(
            gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC
        )

    # background normalization
    bg = cv2.medianBlur(gray, 31)
    norm = cv2.divide(gray, bg, scale=255)

    # local contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    norm = clahe.apply(norm)

    # mild sharpening
    blur = cv2.GaussianBlur(norm, (0, 0), 1.1)
    sharp = cv2.addWeighted(norm, 1.35, blur, -0.35, 0)
    return sharp


def deskew(gray):
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = 255 - bw
    coords = np.column_stack(np.where(inv > 0))
    if coords.size < 2000:
        return gray

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.7:
        return gray

    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def crop_foreground(gray, margin=60):
    inv = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        41,
        12,
    )
    coords = np.column_stack(np.where(inv > 0))
    if coords.size == 0:
        h, w = gray.shape
        return gray, (0, 0, w, h)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    h, w = gray.shape

    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(w - 1, x1 + margin)
    y1 = min(h - 1, y1 + margin)

    crop = gray[y0 : y1 + 1, x0 : x1 + 1]
    return crop, (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def ink_ratio(gray):
    h, w = gray.shape
    long_side = max(h, w)
    if long_side > 1200:
        scale = 1200 / float(long_side)
        gray = cv2.resize(
            gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )

    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = 255 - bw
    return float(np.mean(inv > 0))


# ---------------------------
# 2) English-only filtering
# ---------------------------
_word_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-\.,;:()/%&'\"?!\[\]]*$")


def _ascii_ratio(s: str) -> float:
    if not s:
        return 0.0
    ascii_count = sum(1 for ch in s if ord(ch) < 128)
    return ascii_count / len(s)


def _latin_letter_ratio(s: str) -> float:
    if not s:
        return 0.0
    letters = sum(1 for ch in s if ch.isalpha())
    latin = sum(1 for ch in s if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    return (latin / letters) if letters else 0.0


def keep_token(token: str) -> bool:
    token = token.strip()
    if not token:
        return False

    # reject non-ascii tokens (filters Arabic + many artifacts)
    try:
        token.encode("ascii")
    except UnicodeEncodeError:
        return False

    # allow short pure numbers
    if not any(ch.isalpha() for ch in token):
        return token.isdigit() and len(token) <= 6

    return bool(_word_re.match(token))


def clean_line(text: str) -> str:
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def keep_line_english(text: str) -> bool:
    t = text.strip()
    if not t:
        return False

    # mostly ASCII
    if _ascii_ratio(t) < 0.92:
        return False

    # if there are letters, insist they are mostly A-Z
    if any(ch.isalpha() for ch in t) and _latin_letter_ratio(t) < 0.90:
        return False

    # must contain at least one alnum
    if not any(ch.isalnum() for ch in t):
        return False

    return True


def merge_hyphenated_lines(lines):
    out = []
    i = 0
    while i < len(lines):
        if lines[i].endswith("-") and i + 1 < len(lines) and lines[i + 1]:
            out.append(lines[i][:-1] + lines[i + 1].lstrip())
            i += 2
        else:
            out.append(lines[i])
            i += 1
    return out


# ---------------------------
# 3) PaddleOCR engine + OCR per page
# ---------------------------
def make_ocr_engine():
    """
    PaddleOCR 3.x:
    - use_textline_orientation replaces deprecated use_angle_cls
    - lang='en' for English recognition
    (PaddleOCR 3.x OCR pipeline usage) :contentReference[oaicite:1]{index=1}
    """
    return PaddleOCR(
        lang="en",
        use_textline_orientation=True,
    )


def _extract_res_from_result_obj(obj):
    """
    PaddleOCR 3.x / PaddleX pipeline returns result objects that can expose:
      - obj.res (dict)
      - obj.json (dict) containing 'res'
      - or be a dict already
    PaddleX OCR pipeline docs describe res/json output. :contentReference[oaicite:2]{index=2}
    """
    if obj is None:
        return {}

    if isinstance(obj, dict):
        return obj.get("res", obj)

    if hasattr(obj, "res"):
        r = getattr(obj, "res")
        if isinstance(r, dict):
            return r

    if hasattr(obj, "json"):
        j = getattr(obj, "json")
        if isinstance(j, dict):
            r = j.get("res", j)
            if isinstance(r, dict):
                return r

    return {}


def postprocess_paddle_result(results, min_score: float = 0.55) -> str:
    """
    Accepts PaddleOCR 3.x results: list(result_obj) for a single image.
    Expected res fields commonly include:
      - dt_polys: polygons for detection
      - rec_texts: recognized strings
      - rec_scores: confidence scores
    (PaddleX OCR pipeline docs) :contentReference[oaicite:3]{index=3}
    """
    if not results:
        return ""

    # You pass one image at a time, so use the first result object.
    res = _extract_res_from_result_obj(results[0])
    if not res:
        return ""

    dt_polys = res.get("dt_polys", []) or res.get("dt_polygons", [])
    rec_texts = res.get("rec_texts", []) or res.get("rec_text", [])
    rec_scores = res.get("rec_scores", []) or res.get("rec_score", [])

    if not dt_polys or not rec_texts:
        return ""

    items = []
    for i, poly in enumerate(dt_polys):
        text = rec_texts[i] if i < len(rec_texts) else ""
        score = float(rec_scores[i]) if i < len(rec_scores) else 1.0
        if not text:
            continue

        pts = np.array(poly, dtype=np.float32).reshape((-1, 2))
        items.append((pts, text, score))

    # sort top-to-bottom, left-to-right
    items.sort(key=lambda it: (float(np.min(it[0][:, 1])), float(np.min(it[0][:, 0]))))

    lines = []
    for pts, text, score in items:
        if score < min_score:
            continue

        text = clean_line(text)
        tokens = [t for t in text.split() if keep_token(t)]
        if not tokens:
            continue

        text2 = clean_line(" ".join(tokens))
        if not keep_line_english(text2):
            continue

        lines.append(text2)

    if not lines:
        return ""

    lines = merge_hyphenated_lines(lines)
    return "\n".join(lines).strip()


def paddle_ocr_page(
    ocr: PaddleOCR,
    image_path: str,
    min_score: float = 0.55,
    target_long: int = 2600,
    sparse_ink_thresh: float = 0.004,
) -> str:
    img = cv2.imread(image_path)
    if img is None:
        return ""

    gray = enhance_gray(img, target_long=target_long)

    # quick handling for very blank pages
    if ink_ratio(gray) < sparse_ink_thresh:
        crop, _ = crop_foreground(gray)
        bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        results = list(ocr.predict(bgr))  # PaddleOCR 3.x API :contentReference[oaicite:4]{index=4}
        return postprocess_paddle_result(results, min_score=min_score)

    gray = deskew(gray)
    crop, _ = crop_foreground(gray)
    bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

    results = list(ocr.predict(bgr))  # PaddleOCR 3.x API :contentReference[oaicite:5]{index=5}
    return postprocess_paddle_result(results, min_score=min_score)


# ---------------------------
# 4) Batch runner
# ---------------------------
def run_folder(
    input_dir: str,
    out_dir: str = "typed_english_text_paddle",
    min_score: float = 0.55,
    resume: bool = True,
):
    input_path = Path(input_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    images = sorted([p for p in input_path.iterdir() if p.suffix.lower() in exts])

    print(f"Found {len(images)} images in {input_dir}")

    ocr = make_ocr_engine()
    t0 = time.time()

    for idx, img_file in enumerate(images, start=1):
        out_file = out_path / f"{img_file.stem}.txt"
        if resume and out_file.exists() and out_file.stat().st_size > 0:
            print(f"[SKIP] {img_file.name} (already done)")
            continue

        start = time.time()
        text = paddle_ocr_page(
            ocr,
            str(img_file),
            min_score=min_score,
            target_long=2600,
            sparse_ink_thresh=0.004,
        )
        out_file.write_text(text, encoding="utf-8")
        dt = time.time() - start
        print(f"[OK] {idx:03d}/{len(images):03d} {img_file.name}  ({dt:.1f}s)")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes.")


if __name__ == "__main__":
    # Change "test images" to your folder of page images
    # Example: run_folder(r"C:\path\to\page_images")
    run_folder("page_images", out_dir="typed_english_text_paddle", min_score=0.55, resume=True)
