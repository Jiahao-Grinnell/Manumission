"""
glm_ocr_local.py  (GLM-OCR from local folder, NO Ollama)

You said your local model folder is:  .\GLM-OCR
This script loads GLM-OCR from that folder and runs OCR on a folder of page images.

Why this exists:
- Your previous script called Ollama's /api/generate endpoint. fileciteturn40file0L45-L64
- This version removes all Ollama HTTP calls and runs the model directly with Transformers.

Recommended GPU settings for your machine:
- NVIDIA RTX 5000 Ada Laptop GPU (16GB VRAM): use CUDA + fp16 (default here).
"""

import argparse
import re
import time
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import cv2
import numpy as np
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText


# ---------------------------
# Image utilities (kept from your Ollama script)
# ---------------------------

def enhance_gray(img_bgr, target_long: int = 2600):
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


def crop_foreground(gray, margin: int = 60):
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


def resize_long_side(img, target_long: int, upscale_limit: float = 2.0):
    """Resize image so its long side becomes target_long."""
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side == 0:
        return img

    scale = target_long / float(long_side)
    if scale > 1.0:
        scale = min(scale, upscale_limit)
    if abs(scale - 1.0) < 1e-3:
        return img

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def split_vertical_with_overlap(img, parts: int = 2, overlap_px: int = 200):
    """Split a tall page into N horizontal slices with overlap."""
    h, w = img.shape[:2]
    if parts <= 1 or h < 900:
        return [img]

    step = h // parts
    slices = []
    for i in range(parts):
        y0 = max(0, i * step - (overlap_px if i > 0 else 0))
        y1 = min(h, (i + 1) * step + (overlap_px if i < parts - 1 else 0))
        slices.append(img[y0:y1, :])
    return slices


# ---------------------------
# Text cleanup (kept / improved)
# ---------------------------

_FENCE_LINE = re.compile(r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*$")

def cleanup_ocr_text(s: str) -> str:
    if not s:
        return ""
    lines = []
    for line in s.splitlines():
        if _FENCE_LINE.match(line):
            continue
        lines.append(line.rstrip())
    out = "\n".join(lines).strip()
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def is_effectively_empty(s: str) -> bool:
    if not s:
        return True
    cleaned = cleanup_ocr_text(s)
    return len(cleaned.strip()) < 5


# ---------------------------
# Local GLM-OCR runner (Transformers)
# ---------------------------

def _pick_device_map(force_cpu: bool) -> str:
    if force_cpu:
        return "cpu"
    return "auto"


def _pick_torch_dtype(dtype_arg: str) -> torch.dtype:
    # Best default for your RTX 5000 Ada Laptop GPU: fp16
    dtype_arg = (dtype_arg or "").lower().strip()
    if dtype_arg in ("fp16", "float16", "half"):
        return torch.float16
    if dtype_arg in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dtype_arg in ("fp32", "float32", "full"):
        return torch.float32
    # auto
    return torch.float16 if torch.cuda.is_available() else torch.float32


class GLMOCRLocal:
    def __init__(
        self,
        model_dir: str,
        force_cpu: bool = False,
        torch_dtype: torch.dtype = torch.float16,
        local_files_only: bool = True,
    ):
        self.model_dir = model_dir
        self.local_files_only = local_files_only

        # Speed helpers (safe defaults)
        if torch.cuda.is_available() and not force_cpu:
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        device_map = _pick_device_map(force_cpu)

        self.processor = AutoProcessor.from_pretrained(
            model_dir,
            local_files_only=local_files_only,
            trust_remote_code=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir,
            torch_dtype=torch_dtype,
            device_map=device_map,
            local_files_only=local_files_only,
            trust_remote_code=True,
        )
        self.model.eval()

        # Useful for logging
        self._device = getattr(self.model, "device", None)
        if self._device is None:
            try:
                self._device = next(self.model.parameters()).device
            except Exception:
                self._device = torch.device("cpu")

    @property
    def device(self):
        return self._device

    def ocr_pil(
        self,
        image_pil: Image.Image,
        prompt: str = "Text Recognition:",
        max_new_tokens: int = 1200,
    ) -> str:
        """
        Returns OCR text for a single PIL image.
        Uses the model-card style chat template if available; falls back to processor(images=..., text=...).
        """
        # Attempt 1: chat-template path (most compatible with VLM chat models)
        inputs = None
        try:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image_pil},
                    {"type": "text", "text": prompt},
                ],
            }]
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        except Exception:
            inputs = None

        # Attempt 2: direct processor call
        if inputs is None:
            inputs = self.processor(
                text=prompt,
                images=image_pil,
                return_tensors="pt",
            )

        # Some model cards recommend removing token_type_ids
        if isinstance(inputs, dict):
            inputs.pop("token_type_ids", None)

        # Move tensors to a reasonable "main" device.
        # (With device_map="auto", model parameters can be sharded, but inputs should still go to the first device.)
        main_device = self.device
        for k, v in list(inputs.items()):
            if hasattr(v, "to"):
                inputs[k] = v.to(main_device)

        input_len = int(inputs["input_ids"].shape[1]) if "input_ids" in inputs else 0

        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
            )

        # Decode only newly generated part (same idea as your earlier HF snippet)
        gen_ids = generated[0][input_len:] if input_len > 0 else generated[0]
        try:
            text = self.processor.decode(gen_ids, skip_special_tokens=True)
        except Exception:
            # fallback
            text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=True)

        return cleanup_ocr_text(text)


def glm_ocr_page(
    ocr_engine: GLMOCRLocal,
    image_path: str,
    preprocess_long: int = 2600,
    min_long_for_ocr: int = 3200,
    tile: bool = True,
    max_new_tokens: int = 1200,
    debug_dir: Optional[Path] = None,
) -> str:
    img = cv2.imread(image_path)
    if img is None:
        return ""

    gray = enhance_gray(img, target_long=preprocess_long)
    gray = deskew(gray)
    crop, _ = crop_foreground(gray)

    # upscale for OCR (helps small type)
    crop = resize_long_side(crop, target_long=min_long_for_ocr, upscale_limit=2.0)
    bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

    slices = split_vertical_with_overlap(bgr, parts=2, overlap_px=200) if tile else [bgr]

    texts: List[str] = []
    for si, sl in enumerate(slices):
        # Convert slice -> PIL (RGB)
        rgb = cv2.cvtColor(sl, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        if debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_dir / f"{Path(image_path).stem}__prep_{si}.png"), sl)

        raw_text = ocr_engine.ocr_pil(pil_img, prompt="Text Recognition:", max_new_tokens=max_new_tokens)

        if debug_dir:
            (debug_dir / f"{Path(image_path).stem}__raw_{si}.txt").write_text(raw_text, encoding="utf-8")

        if not is_effectively_empty(raw_text):
            texts.append(raw_text)

    # Fallback: if tiling produced nothing, try full image once
    if not texts and tile:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        raw_text = ocr_engine.ocr_pil(pil_img, prompt="Text Recognition:", max_new_tokens=max_new_tokens)

        if debug_dir:
            (debug_dir / f"{Path(image_path).stem}__raw_full.txt").write_text(raw_text, encoding="utf-8")

        if not is_effectively_empty(raw_text):
            texts.append(raw_text)

    return "\n\n".join(texts).strip()


def should_skip_existing(out_file: Path) -> bool:
    """Skip only if the existing file looks like real text (not just fences)."""
    try:
        if not out_file.exists():
            return False
        if out_file.stat().st_size == 0:
            return False
        head = out_file.read_text(encoding="utf-8", errors="ignore")[:2000]
        return not is_effectively_empty(head)
    except Exception:
        return False


def run_folder(
    input_dir: str,
    out_dir: str,
    model_dir: str,
    resume: bool = True,
    debug: bool = True,
    tile: bool = True,
    max_new_tokens: int = 900,
    force_cpu: bool = False,
    torch_dtype: str = "fp16",
    local_only: bool = True,
):
    input_path = Path(input_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    debug_dir = out_path / "_debug" if debug else None
    log_file = out_path / "run_status.log"

    # Load model ONCE
    dtype = _pick_torch_dtype(torch_dtype)
    engine = GLMOCRLocal(
        model_dir=model_dir,
        force_cpu=force_cpu,
        torch_dtype=dtype,
        local_files_only=local_only,
    )

    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    images = sorted([p for p in input_path.iterdir() if p.suffix.lower() in exts])

    header = (
        f"=== GLM-OCR run ===\n"
        f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"in_dir: {input_dir}\n"
        f"out_dir: {out_dir}\n"
        f"model_dir: {model_dir}\n"
        f"tile: {tile}\n"
        f"max_new_tokens: {max_new_tokens}\n"
        f"force_cpu: {force_cpu}\n"
        f"dtype: {dtype}\n"
        f"device(main): {engine.device}\n"
        f"torch.cuda.is_available: {torch.cuda.is_available()}\n"
        f"num_images: {len(images)}\n"
        f"====================\n"
    )
    print(header)
    log_file.write_text(header, encoding="utf-8")

    t0 = time.time()
    for idx, img_file in enumerate(images, start=1):
        out_file = out_path / f"{img_file.stem}.txt"

        if resume and should_skip_existing(out_file):
            msg = f"[SKIP] {idx:03d}/{len(images):03d} {img_file.name} (already done)"
            print(msg)
            with log_file.open("a", encoding="utf-8") as f:
                f.write(msg + "\n")
            continue

        start = time.time()
        try:
            text = glm_ocr_page(
                engine,
                str(img_file),
                preprocess_long=2600,
                min_long_for_ocr=3200,
                tile=tile,
                max_new_tokens=max_new_tokens,
                debug_dir=debug_dir,
            )
            out_file.write_text(text, encoding="utf-8")

            dt = time.time() - start
            msg = f"[OK ] {idx:03d}/{len(images):03d} {img_file.name}  ({dt:.1f}s)  chars={len(text)}"
            print(msg)
            with log_file.open("a", encoding="utf-8") as f:
                f.write(msg + "\n")

        except Exception as e:
            dt = time.time() - start
            msg = f"[FAIL] {idx:03d}/{len(images):03d} {img_file.name}  ({dt:.1f}s)  {e}"
            print(msg)
            with log_file.open("a", encoding="utf-8") as f:
                f.write(msg + "\n")
            if debug_dir:
                debug_dir.mkdir(parents=True, exist_ok=True)
                (debug_dir / f"{img_file.stem}__error.txt").write_text(str(e), encoding="utf-8")
            out_file.write_text("", encoding="utf-8")

    done_msg = f"\nDone in {(time.time() - t0) / 60:.1f} minutes.\n"
    print(done_msg)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(done_msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="page_images", help="Folder of page images")
    ap.add_argument("--out_dir", default="typed_english_text", help="Where to write .txt outputs")
    ap.add_argument("--model_dir", default=r".\OCR", help="Local folder containing the GLM-OCR weights")
    ap.add_argument("--no_resume", action="store_true", help="Reprocess even if output exists")
    ap.add_argument("--no_debug", action="store_true", help="Disable writing debug artifacts")
    ap.add_argument("--no_tile", action="store_true", help="Disable 2-slice tiling")
    ap.add_argument("--max_new_tokens", type=int, default=1200, help="Max tokens to generate per slice")
    ap.add_argument("--force_cpu", action="store_true", help="Force CPU (slow) even if CUDA is available")
    ap.add_argument("--dtype", default="fp16", choices=["auto", "fp16", "bf16", "fp32"], help="Compute dtype")
    ap.add_argument("--no_local_only", action="store_true", help="Allow downloading from HF if files missing")
    args = ap.parse_args()

    run_folder(
        input_dir=args.in_dir,
        out_dir=args.out_dir,
        model_dir=args.model_dir,
        resume=not args.no_resume,
        debug=not args.no_debug,
        tile=not args.no_tile,
        max_new_tokens=args.max_new_tokens,
        force_cpu=args.force_cpu,
        torch_dtype=args.dtype,
        local_only=not args.no_local_only,
    )


if __name__ == "__main__":
    main()
