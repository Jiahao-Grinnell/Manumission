import re
import argparse
from pathlib import Path

# Matches Arabic-script characters across common Unicode blocks
ARABIC_RE = re.compile(
    r"[\u0600-\u06FF"      # Arabic
    r"\u0750-\u077F"       # Arabic Supplement
    r"\u08A0-\u08FF"       # Arabic Extended-A
    r"\uFB50-\uFDFF"       # Arabic Presentation Forms-A
    r"\uFE70-\uFEFF"       # Arabic Presentation Forms-B
    r"\U0001EE00-\U0001EEFF"  # Arabic Mathematical Alphabetic Symbols
    r"]"
)

def process_folder(folder: Path, min_chars: int = 270, dry_run: bool = False) -> None:
    if not folder.exists() or not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")

    txt_files = sorted(folder.glob("*.txt"))
    print(f"Found {len(txt_files)} .txt files in {folder}")

    removed = 0
    cleaned = 0
    unchanged = 0

    for fp in txt_files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            print(f"[SKIP] {fp.name}: failed to read ({e})")
            continue

        if len(text) < min_chars:
            print(f"[DELETE] {fp.name}: {len(text)} chars < {min_chars}")
            removed += 1
            if not dry_run:
                try:
                    fp.unlink()
                except Exception as e:
                    print(f"  -> delete failed: {e}")
            continue

        new_text = ARABIC_RE.sub("", text)
        if new_text != text:
            cleaned += 1
            print(f"[CLEAN]  {fp.name}: removed Arabic-script chars")
            if not dry_run:
                try:
                    fp.write_text(new_text, encoding="utf-8")
                except Exception as e:
                    print(f"  -> write failed: {e}")
        else:
            unchanged += 1
            print(f"[OK]     {fp.name}: no Arabic-script chars found")

    print("\nSummary:")
    print(f"  Deleted (<{min_chars} chars): {removed}")
    print(f"  Cleaned (Arabic removed):     {cleaned}")
    print(f"  Unchanged:                    {unchanged}")
    if dry_run:
        print("  (dry-run: no files were modified)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="Folder containing .txt files")
    ap.add_argument("--min-chars", type=int, default=270, help="Delete files with fewer characters than this")
    ap.add_argument("--dry-run", action="store_true", help="Show what would happen without modifying files")
    args = ap.parse_args()

    process_folder(Path(args.folder), min_chars=args.min_chars, dry_run=args.dry_run)
