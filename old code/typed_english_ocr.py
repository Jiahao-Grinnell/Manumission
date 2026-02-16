import os
import re
import time
import shutil
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pytesseract


# ---------------------------
# 0) Tesseract discovery (Windows / Conda friendly)
# ---------------------------
def configure_tesseract():
    if shutil.which("tesseract") is not None:
        return

    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\Public\Tesseract-OCR\tesseract.exe",
    ]

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(str(Path(conda_prefix) / "Library" / "bin" / "tesseract.exe"))

    for p in candidates:
        if Path(p).exists():
            pytesseract.pytesseract.tesseract_cmd = p
            return

    raise RuntimeError(
        "Cannot find tesseract.exe.\n"
        "Fix with one of:\n"
        "  1) conda install -c conda-forge tesseract\n"
        "  2) Install Tesseract and add it to PATH\n"
        "Then test:\n"
        "  tesseract --version\n"
    )


# ---------------------------
# 1) Image enhancement
# ---------------------------
def enhance_gray(img_bgr, target_long=2600):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    long_side = max(h, w)

    # Keep more pixels than your old 1600; typewriter pages benefit from detail
    if target_long and long_side > target_long:
        scale = target_long / float(long_side)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    # illumination correction (helps faded pages)
    bg = cv2.medianBlur(gray, 31)
    norm = cv2.divide(gray, bg, scale=255)

    # contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    norm = clahe.apply(norm)

    # mild sharpen
    blur = cv2.GaussianBlur(norm, (0, 0), 1.1)
    sharp = cv2.addWeighted(norm, 1.35, blur, -0.35, 0)
    return sharp


def deskew(gray):
    # Otsu then measure angle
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
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def crop_foreground(gray, margin=60):
    inv = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        41, 12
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

    crop = gray[y0:y1 + 1, x0:x1 + 1]
    return crop, (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def ink_ratio(gray):
    """
    Estimate how much "ink" is on the page.
    Used to fast-path cover/blank pages like your 0004.png.
    """
    h, w = gray.shape
    long_side = max(h, w)
    if long_side > 1200:
        scale = 1200 / float(long_side)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = 255 - bw
    return float(np.mean(inv > 0))


# ---------------------------
# 2) Typed-English word filter (fixed: allow "I", "A")
# ---------------------------
word_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-\.,;:()/%&'?!]*$")


def keep_word(token: str) -> bool:
    token = token.strip()
    if not token:
        return False

    # reject non-ASCII (filters Arabic & many handwritten marks)
    try:
        token.encode("ascii")
    except UnicodeEncodeError:
        return False

    # allow short pure numbers
    if not any(ch.isalpha() for ch in token):
        return token.isdigit() and len(token) <= 4

    # FIX: allow single-letter words like "I"
    if len(token) < 1:
        return False

    return bool(word_re.match(token))


# ---------------------------
# 3) OCR + reconstruction
# ---------------------------
def ocr_rows(img, psm: int, timeout_sec: float = 60.0):
    # keep spacing a bit better + help if DPI metadata missing
    config = f"--oem 1 --psm {psm} -c preserve_interword_spaces=1 -c user_defined_dpi=300"
    try:
        data = pytesseract.image_to_data(
            img,
            output_type=pytesseract.Output.DICT,
            lang="eng",
            config=config,
            timeout=timeout_sec,  # prevents “hang forever”
        )
    except RuntimeError:
        return []  # timeout or tesseract killed

    rows = []
    for i, t in enumerate(data["text"]):
        t = (t or "").strip()
        if not t:
            continue
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0

        rows.append({
            "text": t,
            "conf": conf,
            "block": data["block_num"][i],
            "par": data["par_num"][i],
            "line": data["line_num"][i],
            "left": data["left"][i],
            "top": data["top"][i],
        })
    return rows


def rows_to_text(rows, min_conf=35):
    kept = []
    for r in rows:
        if r["conf"] < min_conf:
            continue
        if not keep_word(r["text"]):
            continue
        kept.append(r)

    if not kept:
        return ""

    grouped = defaultdict(list)
    for r in kept:
        grouped[(r["block"], r["par"], r["line"])].append(r)

    lines = []
    for _, items in sorted(
        grouped.items(),
        key=lambda kv: (min(i["top"] for i in kv[1]), min(i["left"] for i in kv[1]))
    ):
        items = sorted(items, key=lambda x: x["left"])
        line = " ".join(i["text"] for i in items)
        line = re.sub(r"\s+([,.;:?!])", r"\1", line).strip()
        if line:
            lines.append(line)

    # join hyphenated line breaks: "enquir-" + "ies" -> "enquiries"
    out = []
    i = 0
    while i < len(lines):
        if lines[i].endswith("-") and i + 1 < len(lines) and lines[i + 1]:
            out.append(lines[i][:-1] + lines[i + 1].lstrip())
            i += 2
        else:
            out.append(lines[i])
            i += 1

    return "\n".join(out).strip()


def ocr_typed_english(image_path: str,
                     min_conf: int = 35,
                     target_long: int = 2600,
                     sparse_ink_thresh: float = 0.004,
                     timeout_sec: float = 60.0) -> str:
    img = cv2.imread(image_path)
    if img is None:
        return ""

    gray = enhance_gray(img, target_long=target_long)

    # FAST PATH: cover/blank pages (your “picture 4” type)
    r = ink_ratio(gray)
    if r < sparse_ink_thresh:
        crop, _ = crop_foreground(gray)
        # downscale for speed
        if max(crop.shape) > 1800:
            s = 1800 / float(max(crop.shape))
            crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)

        rows = ocr_rows(crop, psm=11, timeout_sec=timeout_sec)  # sparse text
        return rows_to_text(rows, min_conf=max(20, min_conf - 10))

    # NORMAL PATH
    gray = deskew(gray)
    crop, _ = crop_foreground(gray)

    _, otsu = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt = cv2.adaptiveThreshold(
        crop, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        41, 11
    )

    variants = [otsu, crop, adapt]

    # Stage 1: fast PSMS
    psms_fast = [4, 6]
    # Stage 2: slower rescue modes (only if needed)
    psms_slow = [3, 11]

    best_text = ""
    best_score = -1.0

    def score_text(text: str, rows):
        confs = [r["conf"] for r in rows if r["conf"] >= 0]
        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        return len(text) + 0.4 * avg_conf

    # Pass 1 (fast)
    for v in variants:
        for psm in psms_fast:
            rows = ocr_rows(v, psm=psm, timeout_sec=timeout_sec)
            text = rows_to_text(rows, min_conf=min_conf)
            sc = score_text(text, rows)
            if sc > best_score:
                best_score, best_text = sc, text

    # Pass 2 (only if too short)
    if len(best_text) < 120:
        for v in variants:
            for psm in psms_slow:
                rows = ocr_rows(v, psm=psm, timeout_sec=timeout_sec)
                text = rows_to_text(rows, min_conf=min_conf)
                sc = score_text(text, rows)
                if sc > best_score:
                    best_score, best_text = sc, text

    return best_text


# ---------------------------
# 4) Batch runner
# ---------------------------
def run_folder(input_dir: str,
               out_dir: str = "typed_english_text",
               min_conf: int = 35,
               resume: bool = True):
    input_path = Path(input_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    images = sorted([p for p in input_path.iterdir() if p.suffix.lower() in exts])

    print(f"Found {len(images)} images in {input_dir}")
    t0 = time.time()

    for idx, img_file in enumerate(images, start=1):
        out_file = out_path / f"{img_file.stem}.txt"
        if resume and out_file.exists() and out_file.stat().st_size > 0:
            print(f"[SKIP] {img_file.name} (already done)")
            continue

        start = time.time()
        text = ocr_typed_english(
            str(img_file),
            min_conf=min_conf,
            target_long=2600,
            sparse_ink_thresh=0.004,
            timeout_sec=60.0
        )
        out_file.write_text(text, encoding="utf-8")
        dt = time.time() - start

        print(f"[OK] {idx:03d}/{len(images):03d} {img_file.name} -> {out_file}  ({dt:.1f}s)")

    print(f"\nDone in {(time.time() - t0)/60:.1f} minutes.")


if __name__ == "__main__":
    configure_tesseract()
    run_folder("page_images", out_dir="typed_english_text", min_conf=35, resume=True)
