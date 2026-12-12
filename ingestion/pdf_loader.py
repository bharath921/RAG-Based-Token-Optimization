
from pathlib import Path


def find_pdfs(folder):
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    if not folder.is_dir():
        raise NotADirectoryError(folder)

    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


def load_pdf_paths(path):
    path = Path(path)

    if path.is_file():
        if path.suffix.lower() != ".pdf":
            raise ValueError("The selected file is not a PDF.")
        return [path]

    return find_pdfs(path)
