import pymupdf
import numpy as np
from paddleocr import PaddleOCR

pdf_path = "datasets/pdfs/scanned/DLD_1.pdf"

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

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

    results = ocr.predict(image)

    for result in results:
        texts = result.get("rec_texts", [])

        for text in texts:
            print(text)