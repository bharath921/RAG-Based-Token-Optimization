from pathlib import Path
import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

images = [
    "page_18_original.png",
    "page_18_gray.png",
    "page_18_adaptive.png"
]

for filename in images:
    image_path = Path("outputs") / filename
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Failed to load: {filename}")
        continue

    data = pytesseract.image_to_data(
        image,
        output_type=pytesseract.Output.DICT
    )

    confidences = []

    for confidence in data["conf"]:
        confidence = float(confidence)

        if confidence >= 0:
            confidences.append(confidence)

    if confidences:
        average_confidence = sum(confidences) / len(confidences)
    else:
        average_confidence = None

    text = pytesseract.image_to_string(image)

    print(f"\n{'=' * 40}")
    print(f"IMAGE: {filename}")
    print(f"CHARACTERS: {len(text)}")

    if average_confidence is not None:
        print(f"AVERAGE CONFIDENCE: {average_confidence:.2f}")
    else:
        print("AVERAGE CONFIDENCE: N/A")

    print("EXTRACTED TEXT:")
    print(text[:500])