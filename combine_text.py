from pathlib import Path

SEPARATOR = "------------------------"

def combine_text_files(
    folder: str,
    output_file: str = "combined.txt",
    extensions=(".txt",),
    recursive: bool = False
):
    folder_path = Path(folder)
    output_path = folder_path / output_file

    if not folder_path.exists() or not folder_path.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    # Collect files (sorted for consistent order)
    if recursive:
        files = sorted(
            p for p in folder_path.rglob("*")
            if p.is_file() and p.suffix.lower() in extensions
        )
    else:
        files = sorted(
            p for p in folder_path.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

    # Avoid accidentally re-reading the output file if it's in the same folder
    files = [f for f in files if f.resolve() != output_path.resolve()]

    with output_path.open("w", encoding="utf-8") as out:
        for i, file_path in enumerate(files, start=1):
            try:
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                text = f"[ERROR reading {file_path.name}: {e}]"

            out.write(f"Page: {file_path.name}\n")
            out.write(SEPARATOR + "\n")
            out.write(text.rstrip() + "\n\n")  # keep spacing clean
            out.write(SEPARATOR + "\n\n")

    print(f"✅ Combined {len(files)} files into: {output_path}")


if __name__ == "__main__":
    # Example usage:
    # combine_text_files("C:/my_folder", output_file="all_texts.txt", recursive=False)

    combine_text_files(
        folder="ocr_text_out_text",
        output_file="Combined name place summary.txt",
        extensions=(".txt",),   # add more if needed: (".txt", ".md")
        recursive=False         # set True to include subfolders
    )
