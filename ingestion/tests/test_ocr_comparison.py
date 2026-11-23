from pathlib import Path
import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

image_path = Path("outputs/page_18_gray.png")

image = cv2.imread(str(image_path))

if image is None:
    print("Failed to load image")

else:
    print("Image loaded successfully")

    ocr_text = pytesseract.image_to_string(image)

    print("\nOCR EXTRACTED TEXT:")
    print(ocr_text[:500])