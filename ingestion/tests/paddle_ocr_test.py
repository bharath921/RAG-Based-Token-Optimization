
import pymupdf
import numpy as np
import cv2
from paddleocr import PaddleOCR
import json
def check_ocr_quality(text, score):
    if score < 0.80:
        return "low_confidence"

    if "=" in text and any(char.isdigit() for char in text):
        return "math_needs_review"

    return "needs_validation"
pdf_path = "datasets/pdfs/scanned/DLD_1.pdf"



print("STEP 1: Script started", flush=True)

ocr = PaddleOCR(
    lang="en",
    device="cpu",
    enable_mkldnn=False,
    cpu_threads=2,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

print("STEP 2: PaddleOCR initialized", flush=True)

with pymupdf.open(pdf_path) as doc:
    page = doc[5]

    pix = page.get_pixmap(
        dpi=200,
        colorspace=pymupdf.csRGB,
        alpha=False
    )

    image = np.frombuffer(
        pix.samples,
        dtype=np.uint8
    ).reshape(pix.height, pix.width, 3).copy()

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    print("STEP 3: Starting prediction", flush=True)

    results = ocr.predict(image)

    print("STEP 4: Prediction completed", flush=True)
    print("Number of results:", len(results))

    page_results = []

    for result in results:
        texts = result["rec_texts"]
        scores = result["rec_scores"]

        for text, score in zip(texts, scores):
            score = float(score)

            status = check_ocr_quality(text, score)

            page_results.append({
                "text": text,
                "confidence": score,
                "status": status,
                "needs_review": True
            })

    with open("paddle_page6_results.json", "w", encoding="utf-8") as file:
        json.dump(page_results, file, indent=4, ensure_ascii=False)

    print("PaddleOCR results saved successfully.")
