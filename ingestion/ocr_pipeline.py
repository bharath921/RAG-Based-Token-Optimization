import os
from pathlib import Path

import numpy as np
import pytesseract

from ingestion.ocr_render import render_pixmap


def configure_tesseract():
    executable = os.environ.get("TESSERACT_CMD")
    if executable:
        pytesseract.pytesseract.tesseract_cmd = executable
    else:
        windows_install = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
        pytesseract.pytesseract.tesseract_cmd = str(windows_install) if windows_install.is_file() else "tesseract"
    return pytesseract.pytesseract.tesseract_cmd


def render_page(page, dpi=200, max_pixels=6_000_000):
    pix = render_pixmap(page, dpi, max_pixels)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)


def extract_tesseract(page, *, dpi=200, max_pixels=6_000_000, psm=3, timeout=60):
    configure_tesseract()
    pix = render_pixmap(page, dpi, max_pixels)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return recognize_image(image, pix.xres, psm, timeout)


def recognize_image(image, dpi, psm, timeout):
    height, width = image.shape[:2]
    data = pytesseract.image_to_data(
        image,
        config=f"--psm {psm}",
        output_type=pytesseract.Output.DICT,
        timeout=timeout,
    )

    scores = []
    lines = []
    words = []
    current_line = []
    current_key = None

    for index, word in enumerate(data["text"]):
        word = str(word).strip()

        if not word:
            continue

        key = (
            data["block_num"][index],
            data["par_num"][index],
            data["line_num"][index]
        )

        if current_key is not None and key != current_key:
            lines.append(" ".join(current_line))
            current_line = []

        current_key = key
        current_line.append(word)

        score = float(data["conf"][index])

        if score >= 0:
            scores.append(score)
        left, top = data["left"][index], data["top"][index]
        words.append({
            "text": word, "confidence": score if score >= 0 else None,
            "bbox": [
                round(left / width, 5), round(top / height, 5),
                round((left + data["width"][index]) / width, 5),
                round((top + data["height"][index]) / height, 5),
            ],
        })

    if current_line:
        lines.append(" ".join(current_line))

    text = "\n".join(lines)

    average_confidence = (
        sum(scores) / len(scores)
        if scores else None
    )

    return {
        "engine": "tesseract",
        "text": text,
        "word_count": len(words),
        "words": words,
        "bbox_frame": "normalized_rendered_pdf",
        "render_dpi": dpi,
        "average_confidence": average_confidence
    }
