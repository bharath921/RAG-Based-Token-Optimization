import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
import shutil
import subprocess
import math
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

import pymupdf
import numpy as np

from ingestion.ocr_render import render_pixmap

from ingestion.document_quality import analyze_page
from ingestion.ocr_pipeline import extract_tesseract, configure_tesseract, recognize_image
from ingestion.ocr_output import (
    document_lock, export_document_text, file_digest, read_json, save_json,
)
from ingestion.ocr_quality import assess_page
from ingestion.ocr_settings import OCRSettings


ROOT = Path(__file__).resolve().parent.parent

PADDLE_PYTHON = (
    ROOT / "paddle_test_env" / "Scripts" / "python.exe"
)

def classify_page(page):
    result = analyze_page(page, preserve_layout=True)
    result["image_coverage_estimate"] = result.pop("image_coverage")
    return result


def get_tesseract_result(page, settings):
    return extract_tesseract(
        page, dpi=settings.dpi, max_pixels=settings.max_pixels,
        psm=settings.tesseract_psm, timeout=settings.tesseract_timeout,
    )


def run_paddle(pdf_path, pages, checkpoint_dir, settings):
    request = checkpoint_dir / "paddle_request.json"
    save_json(pages, request)
    subprocess.run(
        [
            os.environ.get("PADDLE_PYTHON", str(PADDLE_PYTHON)),
            "-u", "-m", "ingestion.paddle_batch_runner",
            str(pdf_path), str(checkpoint_dir / "paddle_batch.json"),
            "--page-list", str(request),
            "--checkpoint-dir", str(checkpoint_dir),
            "--dpi", str(settings.dpi),
            "--max-pixels", str(settings.max_pixels),
            "--cpu-threads", str(settings.cpu_threads),
        ],
        cwd=ROOT,
        check=True,
        timeout=settings.paddle_timeout or None,
    )


def get_output_paths(pdf_path):
    output_dir = ROOT / "outputs" / "ocr"
    output_dir.mkdir(parents=True, exist_ok=True)

    document_id = hashlib.sha256(
        str(pdf_path.resolve()).encode("utf-8")
    ).hexdigest()[:12]

    document_dir = (
        output_dir / f"{pdf_path.stem}_{document_id}"
    )

    document_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    paddle_path = (
        document_dir / "paddle_results.json"
    )

    final_path = (
        document_dir / "ocr_final_results.json"
    )

    return paddle_path, final_path


def load_formula_review(review_path, pdf_path, *, source_digest=None):
    with Path(review_path).open(encoding="utf-8") as file:
        review = json.load(file)

    if not isinstance(review, dict):
        raise ValueError("Formula review must be a JSON object")

    page = review.get("page")
    formulas = review.get("formulas")
    if type(page) is not int or page < 1:
        raise ValueError("Formula review requires a positive, one-based page number")
    if not isinstance(formulas, list) or not formulas:
        raise ValueError("Formula review requires at least one formula")
    for formula in formulas:
        if (
            not isinstance(formula, dict)
            or not all(
                isinstance(formula.get(key), str) and formula[key].strip()
                for key in ("label", "latex")
            )
            or formula.get("status") not in ("verified", "needs_review")
            or (
                formula["status"] == "needs_review"
                and not (isinstance(formula.get("note"), str) and formula["note"].strip())
            )
        ):
            raise ValueError("Invalid formula entry in review")

    page_review = review.get("page_review")
    if page_review is not None:
        if not isinstance(page_review, dict):
            raise ValueError("Page review must be a JSON object")
        fields = ["verified_text", "remaining_issues"]
        if "math_corrections" in page_review:
            fields.append("math_corrections")
        for key in fields:
            items = page_review.get(key)
            if not isinstance(items, list) or not all(
                isinstance(item, str) and item.strip() for item in items
            ):
                raise ValueError(f"Page review requires {key} to be a list of text items")

    if (source_digest or file_digest(pdf_path)) != review.get("pdf_sha256"):
        raise ValueError("Formula review belongs to a different PDF")
    return page, formulas, page_review


SCHEMA_VERSION = 2


def resource_signature(path):
    path = Path(path)
    try:
        stat = path.stat()
        return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]
    except OSError:
        return [str(path), None, None]


def run_configuration(settings):
    config = {
        "settings": asdict(settings),
        "implementation": {
            path.name: file_digest(path)
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "python_packages": {name: version(name) for name in ("PyMuPDF", "numpy", "pytesseract")},
    }
    if settings.engine != "paddle":
        executable = configure_tesseract()
        binary = Path(shutil.which(executable) or executable)
        tessdata = Path(os.environ.get("TESSDATA_PREFIX") or (binary.parent / "tessdata"))
        config["tesseract"] = {
            "executable": resource_signature(binary),
            "language_data": [resource_signature(path) for path in sorted(tessdata.glob("*.traineddata"))],
        }
    if settings.engine != "tesseract":
        interpreter = os.environ.get("PADDLE_PYTHON", str(PADDLE_PYTHON))
        binary = Path(shutil.which(interpreter) or interpreter)
        environment = binary.parent.parent
        site_packages = list(environment.glob("Lib/site-packages"))
        site_packages.extend(environment.glob("lib/python*/site-packages"))
        model_cache = Path(os.environ.get("PADDLE_PDX_CACHE_HOME") or (Path.home() / ".paddlex"))
        config["paddleocr"] = {
            "interpreter": resource_signature(binary),
            "packages": sorted(
                path.name for directory in site_packages for path in directory.glob("*.dist-info")
                if path.name.lower().startswith(("paddle", "numpy", "opencv", "pymupdf"))
            ),
            "models": [
                resource_signature(model_cache / "official_models" / model / filename)
                for model in ("PP-OCRv6_small_det", "PP-OCRv6_small_rec", "PP-LCNet_x1_0_doc_ori")
                for filename in ("inference.json", "inference.pdiparams", "inference.yml")
            ],
        }
    return config


def checkpoint_result(path, page, engine):
    entry = read_json(path)
    if (
        isinstance(entry, dict) and entry.get("page") == page and entry.get("engine") == engine
        and isinstance(entry.get("text"), str) and "average_confidence" in entry
        and (
            entry["average_confidence"] is None
            or (type(entry["average_confidence"]) in (int, float) and math.isfinite(entry["average_confidence"]))
        )
        and not entry.get("error")
    ):
        return entry
    return None


def valid_completed_output(manifest, run_id, outputs, pages):
    if not isinstance(manifest, dict) or manifest.get("state") != "completed" or manifest.get("run_id") != run_id:
        return None
    hashes = manifest.get("outputs")
    if not isinstance(hashes, dict):
        return None
    try:
        if any(file_digest(path) != hashes.get(path.name) for path in outputs):
            return None
    except OSError:
        return None
    results = read_json(outputs[0])
    if isinstance(results, list) and all(isinstance(item, dict) for item in results):
        if [item.get("page") for item in results] == pages:
            return results
    return None


def extraction_key(source_digest, configuration):
    # Fast mode changes scheduling, not the per-engine OCR or rendering options.
    settings = dict(configuration["settings"])
    if settings["engine"] == "fast":
        settings["engine"] = "both"
    for name in ("tesseract_min_confidence", "paddle_min_confidence", "min_similarity"):
        settings.pop(name)
    fingerprint = {
        "schema_version": SCHEMA_VERSION, "source_sha256": source_digest,
        "configuration": {**configuration, "settings": settings},
    }
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode("utf-8")).hexdigest()


def fast_tesseract(doc, numbers, directory, settings):
    """Render on the main thread and bound the number of in-flight RGB images."""
    workers = int(os.environ.get("OCR_TESSERACT_WORKERS", "2"))
    if not 1 <= workers <= 4:
        raise ValueError("OCR_TESSERACT_WORKERS must be 1 to 4")
    configure_tesseract()
    pending = {}
    results = {}

    def collect():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            number = pending.pop(future)
            try:
                result = {"page": number, **future.result()}
            except Exception as error:
                results[number] = tesseract_failure(error)
            else:
                save_json(result, directory / f"tesseract-{number}.json")
                results[number] = result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number in numbers:
            path = directory / f"tesseract-{number}.json"
            cached = checkpoint_result(path, number, "tesseract")
            if cached is not None:
                results[number] = cached
                continue
            if len(pending) >= workers:
                collect()
            try:
                pix = render_pixmap(doc[number - 1], settings.dpi, settings.max_pixels)
                image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                dpi = pix.xres
                del pix
            except Exception as error:
                results[number] = tesseract_failure(error)
                continue
            future = pool.submit(recognize_image, image, dpi, settings.tesseract_psm, settings.tesseract_timeout)
            pending[future] = number
        while pending:
            collect()
    return results


def tesseract_failure(error):
    return {
        "engine": "tesseract", "text": "", "word_count": 0,
        "average_confidence": None, "error": f"{type(error).__name__}: {error}",
    }


def needs_second_pass(check, result, settings):
    return (
        check["page_type"] == "suspect_text_layer"
        or result.get("error") is not None
        or len(result["text"].strip()) < 20
        or result["average_confidence"] is None
        or result["average_confidence"] < settings.tesseract_min_confidence
    )


def process_document(pdf_path, max_pages=None, *, formula_review=None, settings=None, resume=True):
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive")

    pdf_path = Path(pdf_path).resolve(strict=True)
    if not pdf_path.is_file():
        raise ValueError(f"PDF input must be a file: {pdf_path}")

    settings = settings or OCRSettings.from_environment()
    source_digest = file_digest(pdf_path)
    reviews = {}
    if formula_review is not None:
        paths = [formula_review] if isinstance(formula_review, (str, os.PathLike)) else formula_review
        for path in paths:
            page, formulas, page_review = load_formula_review(path, pdf_path, source_digest=source_digest)
            if page in reviews:
                raise ValueError(f"Multiple formula reviews for page {page}")
            reviews[page] = (formulas, page_review)

    paddle_path, final_path = get_output_paths(pdf_path)
    output_dir = final_path.parent
    with document_lock(output_dir / ".lock"), pymupdf.open(pdf_path) as doc:
        if not doc.is_pdf:
            raise ValueError(f"Not a PDF: {pdf_path}")
        if doc.needs_pass:
            raise ValueError(f"PDF is password-protected: {pdf_path}")

        total_pages = len(doc)
        pages = list(range(1, min(total_pages, max_pages or total_pages) + 1))
        if reviews.keys() - set(pages):
            raise ValueError("Formula review page is outside the selected page range")

        configuration = run_configuration(settings)
        fingerprint = {"schema_version": SCHEMA_VERSION, "source_sha256": source_digest, "configuration": configuration}
        extraction_id = extraction_key(source_digest, configuration)
        run_id = hashlib.sha256(
            json.dumps([extraction_id, configuration["settings"], pages, reviews], sort_keys=True).encode("utf-8")
        ).hexdigest()
        document_id = hashlib.sha256(str(pdf_path).encode("utf-8")).hexdigest()[:12]
        manifest_path = output_dir / "manifest.json"
        text_path = output_dir / "extracted_text.txt"
        outputs = (final_path, text_path, paddle_path)
        if resume:
            completed = valid_completed_output(read_json(manifest_path), run_id, outputs, pages)
            if completed is not None:
                print(f"Reused completed OCR report for {pdf_path.name} ({len(pages)} pages)")
                return completed

        checkpoint_dir = output_dir / "checkpoints" / extraction_id
        # Allow room for a temporary directory and the page filename on Windows.
        if os.name == "nt" and len(str(checkpoint_dir)) >= 220:
            checkpoint_dir = output_dir.parent / "_retry" / document_id / "checkpoints" / extraction_id
        if not resume or (checkpoint_dir / "invalid.json").exists():
            # Replace just this checkpoint namespace, keeping other source/config runs.
            if checkpoint_dir.exists():
                checkpoint_dir.rename(Path(mkdtemp(prefix="discarded-", dir=checkpoint_dir.parent)) / "checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            **fingerprint, "run_id": run_id, "document_id": document_id, "pdf": str(pdf_path),
            "total_pages": total_pages, "selected_pages": pages, "state": "processing",
        }
        manifest["checkpoint_dir"] = str(checkpoint_dir)
        save_json(manifest, manifest_path)

        checks = {}
        for number in pages:
            checkpoint = checkpoint_dir / f"analysis-{number}.json"
            check = read_json(checkpoint)
            if not isinstance(check, dict) or not {
                "page_type", "needs_ocr", "native_text", "native_word_count", "image_coverage_estimate",
                "native_blocks", "reading_order_risk",
            }.issubset(check) or not isinstance(check["native_text"], str) or type(check["needs_ocr"]) is not bool:
                try:
                    check = classify_page(doc[number - 1])
                except Exception as error:
                    check = {
                        "page_type": "analysis_failed", "needs_ocr": True, "native_text": "",
                        "native_word_count": 0, "native_blocks": [], "image_coverage_estimate": None,
                        "reading_order_risk": False, "analysis_error": f"{type(error).__name__}: {error}",
                    }
                else:
                    save_json(check, checkpoint)
            checks[number] = check

        ocr_pages = [number for number in pages if checks[number]["needs_ocr"]]
        print(f"{pdf_path.name}: {len(pages)}/{total_pages} pages, {len(ocr_pages)} routed to OCR")
        fast_results = {}
        if settings.engine == "fast" and ocr_pages:
            fast_results = fast_tesseract(doc, ocr_pages, checkpoint_dir, settings)
        requested = set()
        paddle_results = {}
        paddle_error = None
        if ocr_pages and settings.engine != "tesseract":
            paddle_results = {
                number: checkpoint_result(checkpoint_dir / f"paddle-{number}.json", number, "paddleocr")
                for number in ocr_pages
            }
            pending = [number for number in ocr_pages if paddle_results[number] is None]
            if settings.engine == "fast":
                pending = [n for n in pending if needs_second_pass(checks[n], fast_results[n], settings)]
            if settings.engine == "fast":
                print(f"Fast mode: {len(pending)} pages require new PaddleOCR results")
            requested = set(pending)
            if pending:
                try:
                    run_paddle(pdf_path, pending, checkpoint_dir, settings)
                except (OSError, subprocess.SubprocessError) as error:
                    paddle_error = str(error)
                    print(f"PaddleOCR interrupted or failed: {paddle_error}")
                for number in pending:
                    paddle_results[number] = checkpoint_result(
                        checkpoint_dir / f"paddle-{number}.json", number, "paddleocr"
                    )

        results = []
        for number, check in checks.items():
            paddle = paddle_results.get(number)
            tesseract = None
            if check["needs_ocr"]:
                if number in requested and paddle is None:
                    error = read_json(checkpoint_dir / f"paddle-{number}-error.json")
                    paddle = {
                        "engine": "paddleocr", "text": "", "average_confidence": None,
                        "error": paddle_error or (error.get("error") if isinstance(error, dict) else None)
                        or "PaddleOCR did not return a page result",
                    }
                if settings.engine == "fast":
                    tesseract = fast_results[number]
                elif settings.engine != "paddle":
                    checkpoint = checkpoint_dir / f"tesseract-{number}.json"
                    tesseract = checkpoint_result(checkpoint, number, "tesseract")
                    if tesseract is None:
                        try:
                            tesseract = {"page": number, **get_tesseract_result(doc[number - 1], settings)}
                        except Exception as error:
                            tesseract = tesseract_failure(error)
                        else:
                            save_json(tesseract, checkpoint)
            result = {
                "schema_version": SCHEMA_VERSION, "document_id": document_id, "run_id": run_id,
                "pdf": str(pdf_path), "page": number, **check, "tesseract": tesseract, "paddleocr": paddle,
            }
            if settings.engine == "fast" and check["needs_ocr"] and paddle is None:
                result["paddle_skipped"] = "Tesseract passed fast-mode thresholds"
            assess_page(result, settings)
            if number in reviews:
                formulas, page_review = reviews[number]
                result["reviewed_formulas"] = formulas
                if page_review is not None:
                    result["page_review"] = page_review
            results.append(result)
            print(f"Page {number}/{total_pages}: {check['page_type']} -> {result['quality']['status']}")

        if file_digest(pdf_path) != source_digest:
            # Invalidate successful-looking checkpoints if the input changed during extraction.
            save_json({"source_changed": True}, checkpoint_dir / "invalid.json")
            raise RuntimeError("PDF changed during OCR; run it again")
        save_json([entry for entry in paddle_results.values() if entry is not None], paddle_path)
        save_json(results, final_path)
        export_document_text(results, text_path)
        manifest["state"] = "incomplete" if any(item["errors"] for item in results) else "completed"
        manifest["processed_pages"] = len(results)
        manifest["outputs"] = {path.name: file_digest(path) for path in outputs}
        save_json(manifest, manifest_path)
        print(f"{manifest['state'].capitalize()}: {text_path}")
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        default="datasets/pdfs/scanned/DLD_1.pdf"
    )

    parser.add_argument(
        "--pages",
        type=int,
        default=None
    )
    parser.add_argument(
        "--formula-review",
        type=Path,
        action="append",
        help="Attach a scan-checked formula review for this PDF (repeat for multiple pages)",
    )

    parser.add_argument("--engine", choices=("both", "paddle", "tesseract", "fast"))
    parser.add_argument("--no-resume", action="store_true", help="Reprocess this document from scratch")
    args = parser.parse_args()

    if args.pages is not None and args.pages < 1:
        parser.error(
            "--pages must be at least 1"
        )

    pdf_path = Path(args.pdf)

    if not pdf_path.is_absolute():
        pdf_path = ROOT / pdf_path

    try:
        process_document(
            pdf_path, args.pages, formula_review=args.formula_review,
            settings=OCRSettings.for_cli(args.engine), resume=not args.no_resume,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
