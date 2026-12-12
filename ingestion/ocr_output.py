import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def save_json(data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        temporary_path = Path(directory) / output_path.name
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)
        temporary_path.replace(output_path)


def export_document_text(pages, output_path):
    with TemporaryDirectory(dir=output_path.parent) as directory:
        temporary_path = Path(directory) / output_path.name
        with temporary_path.open("w", encoding="utf-8") as file:
            for page in pages:
                review = " [needs review]" if page["quality"]["needs_review"] else ""
                file.write(f"=== Page {page['page']}{review} ===\n\n")
                seen = set()
                native_lines = {" ".join(line.split()) for line in page["native_text"].splitlines()}
                for label, text in (
                    ("Native PDF text", page["native_text"]),
                    ("PaddleOCR", (page["paddleocr"] or {}).get("text", "")),
                    ("Tesseract", (page["tesseract"] or {}).get("text", "")),
                ):
                    normalized = " ".join(text.split())
                    if normalized and normalized not in seen:
                        seen.add(normalized)
                        if label != "Native PDF text":
                            text = "\n".join(
                                line for line in text.splitlines()
                                if not line.strip() or " ".join(line.split()) not in native_lines
                            )
                        if text.strip():
                            file.write(f"{label}\n{text.strip()}\n\n")
                if not seen:
                    file.write("[No text extracted]\n\n")

                formulas = page.get("reviewed_formulas", [])
                if formulas:
                    file.write("Reviewed formulas (LaTeX)\n")
                    for formula in formulas:
                        file.write(f"- {formula['label']} [{formula['status']}]\n  {formula['latex']}\n")
                        if formula.get("note"):
                            file.write(f"  {formula['note']}\n")
                    file.write("\n")

                page_review = page.get("page_review", {})
                for key, heading in (
                    ("verified_text", "Scan-checked text"),
                    ("remaining_issues", "Remaining scan issues"),
                    ("math_corrections", "Math corrections"),
                ):
                    items = page_review.get(key, [])
                    if items:
                        file.write(f"{heading}\n")
                        for item in items:
                            file.write(f"- {item}\n")
                        file.write("\n")
        temporary_path.replace(output_path)



def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError, RecursionError):
        return None


@contextmanager
def document_lock(path):
    # Keep the lock file in place. The OS releases the byte lock on process exit.
    with path.open("a+b") as file:
        if file.tell() == 0:
            file.write(b"0")
            file.flush()
        file.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another process is writing this document's OCR output") from error
        else:
            import fcntl
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another process is writing this document's OCR output") from error
        yield
