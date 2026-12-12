import argparse
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from paddleocr import PaddleOCR

from ingestion.ocr_output import read_json, save_json
from ingestion.ocr_render import render_pixmap


def recognize_page(ocr, page, dpi, max_pixels):
    pix = render_pixmap(page, dpi, max_pixels)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lines = []
    rotation = 0
    for result in ocr.predict(image):
        preprocessed = result.get("doc_preprocessor_res", {})
        rotation = int(preprocessed.get("angle", 0))
        height, width = preprocessed.get("output_img", image).shape[:2]
        boxes = result.get("rec_boxes", ())
        for index, (text, score) in enumerate(zip(result["rec_texts"], result["rec_scores"])):
            line = {"text": str(text), "confidence": float(score)}
            if index < len(boxes):
                line["bbox"] = [
                    round(float(coordinate) / dimension, 5)
                    for coordinate, dimension in zip(boxes[index], (width, height, width, height))
                ]
            lines.append(line)

    scores = [line["confidence"] for line in lines]
    return {
        "page": page.number + 1, "engine": "paddleocr", "rotation_degrees": rotation,
        "text": "\n".join(line["text"] for line in lines),
        "average_confidence": sum(scores) / len(scores) if scores else None,
        "lines": lines, "bbox_frame": "normalized_orientation_corrected_render",
        "render_dpi": pix.xres,
    }


def run_paddle(pdf_path, pages, output_path, *, checkpoint_dir=None, dpi=200, max_pixels=6_000_000, cpu_threads=4):
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv6_small_det",
        text_recognition_model_name="PP-OCRv6_small_rec",
        device="cpu", enable_mkldnn=True, cpu_threads=cpu_threads,
        use_doc_orientation_classify=True, use_doc_unwarping=False, use_textline_orientation=False,
    )
    all_results = []
    with pymupdf.open(pdf_path) as doc:
        for number in pages:
            if not 1 <= number <= len(doc):
                raise ValueError(f"Invalid page: {number}")
            try:
                result = recognize_page(ocr, doc[number - 1], dpi, max_pixels)
            except Exception as error:
                if checkpoint_dir is None:
                    raise
                save_json(
                    {"error": f"{type(error).__name__}: {error}"},
                    checkpoint_dir / f"paddle-{number}-error.json",
                )
                print(f"PaddleOCR failed page {number}: {error}", flush=True)
                continue
            if checkpoint_dir is not None:
                save_json(result, checkpoint_dir / f"paddle-{number}.json")
            else:
                all_results.append(result)
            print(f"PaddleOCR completed page {number}", flush=True)
    if checkpoint_dir is None:
        save_json(all_results, Path(output_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_path", type=Path)
    parser.add_argument("output_path", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pages", nargs="+", type=int)
    source.add_argument("--page-list", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--max-pixels", type=int, default=6_000_000)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    pages = args.pages if args.pages is not None else read_json(args.page_list)
    if not isinstance(pages, list) or not pages or any(type(p) is not int for p in pages):
        parser.error("Expected a nonempty list of integer page numbers")
    run_paddle(
        args.pdf_path, pages, args.output_path, checkpoint_dir=args.checkpoint_dir,
        dpi=args.dpi, max_pixels=args.max_pixels, cpu_threads=args.cpu_threads,
    )
