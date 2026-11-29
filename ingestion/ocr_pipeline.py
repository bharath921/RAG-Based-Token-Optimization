
import json
from pathlib import Path
from io import BytesIO

import pymupdf
import pytesseract
from PIL import Image

from ingestion.document_quality import analyze_page


pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def process_page(page):
    analysis = analyze_page(page)

    result = {
        "original_text": analysis["text_analysis"]["normalized_text"],
        "ocr_text": None,
        "ocr_status": analysis["ocr_status"],
        "needs_review": analysis["ocr_status"] == "needs_inspection",
        "ocr_error": None
    }

    print("Word count:", analysis["text_analysis"]["word_count"])
    print("Image count:", analysis["image_analysis"]["image_count"])
    print("Image coverage:", analysis["coverage_ratio"])
    print("OCR status:", analysis["ocr_status"])

    if analysis["ocr_status"] in ("ocr_candidate", "needs_inspection"):
        print("Running OCR processing...")

        try:
            pix = page.get_pixmap(dpi=300)
            image_bytes = pix.tobytes("png")

            with Image.open(BytesIO(image_bytes)) as image:
                ocr_text = pytesseract.image_to_string(
                    image,
                    config="--psm 3",
                    timeout=30
                )

            result["ocr_text"] = ocr_text

            if not ocr_text.strip():
                result["needs_review"] = True

        except Exception as error:
            result["needs_review"] = True
            result["ocr_error"] = str(error)
            print("OCR failed:", error)

    else:
        print("OCR not required.")

    return result


def save_results(results, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("Results saved to:", output_path)


def process_document(pdf_path, output_path):
    results = []

    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            print("\nProcessing page:", page_number)

            page_result = process_page(page)
            page_result["page_number"] = page_number

            results.append(page_result)

            save_results(results, output_path)

    return results


if __name__ == "__main__":
    pdf_path = "datasets/pdfs/scanned/DLD_1.pdf"
    output_path = "scanned_results.json"

    if not Path(pdf_path).is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    results = process_document(pdf_path, output_path)

    print("\nTotal pages processed:", len(results))
    print(
        "Pages requiring review:",
        sum(result["needs_review"] for result in results)
    )
