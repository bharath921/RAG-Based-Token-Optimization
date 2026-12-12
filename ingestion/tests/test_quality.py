from pathlib import Path
import pymupdf

from ingestion.document_quality import analyze_page


def inspect_pdf(pdf_path):
    with pymupdf.open(pdf_path) as doc:
        print(f"\nPDF: {pdf_path.name}")
        print(f"Total pages: {len(doc)}")

        for page_number, page in enumerate(doc, start=1):
            result = analyze_page(page)
            word_count = result["native_word_count"]
            coverage = result["image_coverage"]
            status = result["page_type"]

            print(
                f"Page {page_number}: "
                f"Words={word_count}, "
                f"Coverage={coverage:.2f}, "
                f"Status={status}"
            )

            if page_number == 18:
                print("\nEXTRACTED TEXT FROM PAGE 18:")
                print(result["native_text"][:500])


if __name__ == "__main__":
    pdf_path = Path("datasets/pdfs/scanned/Adobe Scan 02-Apr-2024.pdf")

    inspect_pdf(pdf_path)

    print("\nTEST FILE IS RUNNING")
