from pathlib import Path
import pymupdf

pdf_path = Path(
    "datasets/pdfs/scanned/Adobe Scan 02-Apr-2024.pdf"
)

output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

if not pdf_path.exists():
    raise FileNotFoundError(f"PDF not found: {pdf_path}")

dpi_values = [72, 150, 300, 450]

with pymupdf.open(pdf_path) as doc:

    page = doc[17]

    for dpi in dpi_values:

        pix = page.get_pixmap(dpi=dpi)

        output_path = output_dir / f"page_18_original_{dpi}dpi.png"

        pix.save(str(output_path))

        print(f"Saved successfully: {output_path}")

print("All DPI images generated successfully!")