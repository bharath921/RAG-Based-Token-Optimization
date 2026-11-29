
import pymupdf
import pytesseract
import cv2
import numpy as np

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

pdf_path = "datasets/pdfs/scanned/DLD_1.pdf"

with pymupdf.open(pdf_path) as doc:
    page = doc[5]

    pix = page.get_pixmap(dpi=300, colorspace=pymupdf.csRGB, alpha=False)

    image = np.frombuffer(
        pix.samples,
        dtype=np.uint8
    ).reshape(pix.height, pix.width, 3)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    enhanced = cv2.convertScaleAbs(gray, alpha=1.5, beta=0)

    _, thresholded = cv2.threshold(
        gray, 160, 255, cv2.THRESH_BINARY
    )

    for name, test_image in [
        ("Original", image),
        ("Grayscale", gray),
        ("Enhanced", enhanced),
        ("Thresholded", thresholded)
    ]:
        try:
            text = pytesseract.image_to_string(
                test_image,
                config="--psm 3",
                timeout=60
            )

            print(f"\n--- {name} OCR ---")
            print(text[:1000])

        except RuntimeError as error:
            print(name, "OCR error:", error)
