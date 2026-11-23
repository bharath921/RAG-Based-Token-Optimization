
from pathlib import Path
import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

dpi_values = [72, 150, 300, 450]

for dpi in dpi_values:
    image_path = Path("outputs") / f"page_18_original_{dpi}dpi.png"

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Failed to load: {image_path}")
        continue

    height, width = image.shape[:2]

    config = "--psm 3"

    text = pytesseract.image_to_string(image, config=config)

    data = pytesseract.image_to_data(
        image,
        config=config,
        output_type=pytesseract.Output.DICT
    )

    confidences = [
        float(conf)
        for conf in data["conf"]
        if float(conf) >= 0
    ]

    avg_confidence = (
        sum(confidences) / len(confidences)
        if confidences else None
    )

    print(f"\nDPI: {dpi}")
    print(f"Image dimensions: {width} x {height}")
    print(f"OCR characters: {len(text)}")

    if avg_confidence is not None:
        print(f"Average confidence: {avg_confidence:.2f}")
    else:
        print("Average confidence: N/A")

    print("Extracted text preview:")
    print(text[:300])
    print("-" * 50)
