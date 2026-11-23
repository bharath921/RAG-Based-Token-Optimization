from pathlib import Path
import pymupdf

pdf_path = Path(
    "datasets/pdfs/scanned/Adobe Scan 02-Apr-2024.pdf"
)

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

with pymupdf.open(pdf_path) as doc:
    page = doc[17]

    pix = page.get_pixmap(dpi=300)

    pix.save(output_dir / "page_18_original.png")

print("Page 18 image saved successfully")