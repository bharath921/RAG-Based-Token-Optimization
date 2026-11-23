from pathlib import Path
import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

image_path = Path("outputs/page_18_original.png")
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

psm_modes = [3, 6, 11]

for psm in psm_modes:
    config = f"--psm {psm}"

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

    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences else None
    )

    text = pytesseract.image_to_string(
        image,
        config=config
    )

    print(f"\n{'=' * 40}")
    print(f"PSM MODE: {psm}")
    print(f"CHARACTERS: {len(text)}")

    if average_confidence is not None:
        print(f"AVERAGE CONFIDENCE: {average_confidence:.2f}")
    else:
        print("AVERAGE CONFIDENCE: N/A")

    print("EXTRACTED TEXT:")
    print(text[:500])