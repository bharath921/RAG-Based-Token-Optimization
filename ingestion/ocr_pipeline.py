
import pymupdf
import pytesseract
from PIL import Image
from io import BytesIO
from ingestion.document_quality import analyze_page
import json


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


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
    print("Existing PDF text:", result["original_text"][:500])

    if analysis["ocr_status"] in ("ocr_candidate", "needs_inspection"):
        print("Running OCR processing...")

        try:
            pix = page.get_pixmap(dpi=300)
            image_bytes = pix.tobytes("png")
            image = Image.open(BytesIO(image_bytes))

            ocr_text = pytesseract.image_to_string(
                image,
                config="--psm 3",
                timeout=30
            )

            result["ocr_text"] = ocr_text

            print("Extracted OCR text:")
            print(ocr_text[:300])

            if not ocr_text.strip():
                result["needs_review"] = True
                print("OCR returned empty text. Review required.")

        except RuntimeError as error:
            result["needs_review"] = True
            result["ocr_error"] = str(error)
            print("OCR failed:", error)

        except Exception as error:
            result["needs_review"] = True
            result["ocr_error"] = str(error)
            print("Unexpected OCR error:", error)

    else:
        print("Page does not require OCR processing.")

    return result

def process_document(pdf_path):
    results = []

    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            print("Processing page:", page_number)

            page_result = process_page(page)
            page_result["page_number"] = page_number

            results.append(page_result)

    return results

def save_results(results, output_path):
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("Results saved to:", output_path)

if __name__ == "__main__":
    test_pdf = "test_small.pdf"

    with pymupdf.open() as doc:
        for number in range(2):
            page = doc.new_page()
            page.insert_text(
                (50, 50),
                f"This is a test document. Page number {number + 1}."
            )

        doc.save(test_pdf)

    results = process_document(test_pdf)
    save_results(results, "test_results.json")

    print("\nTotal pages processed:", len(results))

    for result in results:
        print("Page:", result["page_number"])
        print("OCR status:", result["ocr_status"])
        print("Needs review:", result["needs_review"])