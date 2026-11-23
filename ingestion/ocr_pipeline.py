
import pymupdf
import pytesseract
from PIL import Image
from io import BytesIO
from ingestion.document_quality import analyze_page

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def process_page(page):
    analysis = analyze_page(page)

    result = {
        "original_text": analysis["text_analysis"]["normalized_text"],
        "ocr_text": None,
        "ocr_status": analysis["ocr_status"],
        "needs_review": analysis["ocr_status"] == "needs_inspection"
    }

    print("Word count:", analysis["text_analysis"]["word_count"])
    print("Image count:", analysis["image_analysis"]["image_count"])
    print("Image coverage:", analysis["coverage_ratio"])
    print("OCR status:", analysis["ocr_status"])
    print("Existing PDF text:", result["original_text"][:500])

    if analysis["ocr_status"] in ("ocr_candidate", "needs_inspection"):
        print("Running OCR processing...")

        pix = page.get_pixmap(dpi=300)
        image_bytes = pix.tobytes("png")
        image = Image.open(BytesIO(image_bytes))

        ocr_text = pytesseract.image_to_string(
            image,
            config="--psm 3"
        )

        result["ocr_text"] = ocr_text

        print("Extracted OCR text:")
        print(ocr_text[:300])

    else:
        print("Page does not require OCR processing.")

    return result


if __name__ == "__main__":
    pdf_path = "datasets/pdfs/scanned/Adobe Scan 02-Apr-2024.pdf"

    with pymupdf.open(pdf_path) as doc:
        page = doc[17]
        page_result = process_page(page)

        print("\n--- FINAL RESULT ---")
        print("OCR status:", page_result["ocr_status"])
        print("Needs review:", page_result["needs_review"])
        print("OCR text stored:", page_result["ocr_text"] is not None)
