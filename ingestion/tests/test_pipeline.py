import json
import subprocess
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from ingestion import compare_ocr, ingestion_pipeline
from ingestion.document_quality import analyze_page
from ingestion.ocr_render import render_pixmap
from ingestion.ocr_settings import OCRSettings


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.outputs = self.root / "out"
        self.outputs.mkdir()
        self.final = self.outputs / "ocr_final_results.json"
        self.paddle = self.outputs / "paddle_results.json"
        self.manifest = self.outputs / "manifest.json"
        paths = patch.object(compare_ocr, "get_output_paths", return_value=(self.paddle, self.final))
        paths.start()
        self.addCleanup(paths.stop)
        self.settings = OCRSettings()
        self.pdf = self.root / "fixture.pdf"

    def make_pdf(self, kinds, path=None, phrase="Searchable body text"):
        path = path or self.pdf
        with pymupdf.open() as document:
            image = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 12, 12), False)
            image.clear_with(180)
            for kind in kinds:
                page = document.new_page(width=300, height=300)
                if kind in ("digital", "hybrid"):
                    page.insert_text((24, 30), "\n".join([phrase] * 8))
                if kind == "short":
                    page.insert_text((24, 30), "Only three words")
                if kind == "scan":
                    page.insert_image(page.rect, pixmap=image)
                if kind == "hybrid":
                    page.insert_image((20, 170, 70, 220), pixmap=image)
                if kind == "vector":
                    page.draw_rect((20, 50, 130, 140))
            document.save(path)
        return path

    def paddle_checkpoint(self, checkpoint_dir, page, text="Paddle recognized"):
        compare_ocr.save_json(
            {"page": page, "engine": "paddleocr", "text": text, "average_confidence": .91},
            checkpoint_dir / f"paddle-{page}.json",
        )

    def paddle_success(self, pdf, pages, checkpoints, settings):
        for page in pages:
            self.paddle_checkpoint(checkpoints, page)

    def tesseract_success(self, page, settings):
        return {"engine": "tesseract", "text": "Tesseract alternative", "average_confidence": 82}

    def read(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_all_page_types_and_output(self):
        self.make_pdf(["digital", "scan", "hybrid", "blank", "short", "vector"])
        with patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success) as paddle, \
             patch.object(compare_ocr, "get_tesseract_result", side_effect=self.tesseract_success):
            rows = compare_ocr.process_document(self.pdf, settings=self.settings)
        self.assertEqual(paddle.call_args.args[1], [2, 3, 6])
        self.assertEqual([row["page_type"] for row in rows], [
            "digital", "scanned_candidate", "digital_with_image", "blank_or_vector", "digital_short", "vector_candidate",
        ])
        self.assertEqual([row["quality"]["status"] for row in rows], [
            "approved", "ocr_unverified", "ocr_unverified", "no_text", "native_pending_review", "ocr_unverified",
        ])
        self.assertEqual(rows[2]["selected_text_source"], "native")
        self.assertEqual(rows[1]["selected_text_source"], "paddleocr")
        self.assertEqual(rows[1]["final_text"], "")
        self.assertEqual(self.read(self.final), rows)
        manifest = self.read(self.manifest)
        self.assertEqual(manifest["state"], "completed")
        self.assertEqual(manifest["document_id"], rows[0]["document_id"])
        self.assertEqual(manifest["schema_version"], rows[0]["schema_version"])
        self.assertTrue(all(row["run_id"] == manifest["run_id"] for row in rows))
        text = (self.outputs / "extracted_text.txt").read_text(encoding="utf-8")
        for number in range(1, 7):
            self.assertIn(f"=== Page {number}", text)
        self.assertIn("[No text extracted]", text)

    def test_interrupted_worker_resumes_selected_pages(self):
        self.make_pdf(["scan", "scan", "scan"])

        def interrupted(pdf, pages, checkpoints, settings):
            self.paddle_checkpoint(checkpoints, 1)
            (checkpoints / "paddle-2.json").write_text("{", encoding="utf-8")
            raise KeyboardInterrupt

        with patch.object(compare_ocr, "run_paddle", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                compare_ocr.process_document(self.pdf, settings=self.settings)
        self.assertEqual(self.read(self.manifest)["state"], "processing")
        with patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success) as paddle, \
             patch.object(compare_ocr, "get_tesseract_result", side_effect=self.tesseract_success):
            compare_ocr.process_document(self.pdf, settings=self.settings)
        self.assertEqual(paddle.call_args.args[1], [2, 3])
        self.assertEqual(self.read(self.manifest)["state"], "completed")

    def test_engine_failures_preserve_valid_other_engine_results(self):
        self.make_pdf(["scan", "scan"])

        def partial(pdf, pages, checkpoints, settings):
            self.paddle_checkpoint(checkpoints, 1)
            raise subprocess.CalledProcessError(1, ["paddle"])

        def tesseract(page, settings):
            if page.number == 0:
                return self.tesseract_success(page, settings)
            raise FileNotFoundError("Tesseract is not available")

        with patch.object(compare_ocr, "run_paddle", side_effect=partial), \
             patch.object(compare_ocr, "get_tesseract_result", side_effect=tesseract):
            result = compare_ocr.process_document(self.pdf, settings=self.settings)
        self.assertEqual(result[1]["quality"]["status"], "ocr_failed")
        self.assertEqual(set(result[1]["errors"]), {"tesseract", "paddleocr"})
        self.assertEqual(self.read(self.manifest)["state"], "incomplete")
        retried = []
        def record_tesseract(page, settings):
            retried.append(page.number)
            return self.tesseract_success(page, settings)

        with patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success) as paddle, \
             patch.object(compare_ocr, "get_tesseract_result", side_effect=record_tesseract):
            compare_ocr.process_document(self.pdf, settings=self.settings)
        self.assertEqual(paddle.call_args.args[1], [2])
        self.assertEqual(retried, [1])
        self.assertEqual(self.read(self.manifest)["state"], "completed")

    def test_skip_completed_and_rebuild_corrupt_report(self):
        self.make_pdf(["scan"])
        with patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success), \
             patch.object(compare_ocr, "get_tesseract_result", side_effect=self.tesseract_success):
            original = compare_ocr.process_document(self.pdf, settings=self.settings)
        with patch.object(compare_ocr, "run_paddle") as paddle, \
             patch.object(compare_ocr, "get_tesseract_result") as tess, \
             patch.object(compare_ocr, "classify_page") as classify:
            self.assertEqual(compare_ocr.process_document(self.pdf, settings=self.settings), original)
            self.final.write_text("damaged", encoding="utf-8")
            self.assertEqual(compare_ocr.process_document(self.pdf, settings=self.settings), original)
            paddle.assert_not_called()
            tess.assert_not_called()
            classify.assert_not_called()

    def test_source_and_render_settings_invalidate_cache(self):
        self.make_pdf(["scan", "digital"])
        with patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success) as paddle, \
             patch.object(compare_ocr, "get_tesseract_result", side_effect=self.tesseract_success):
            compare_ocr.process_document(self.pdf, settings=self.settings)
            self.make_pdf(["scan", "digital"], phrase="Changed source")
            updated = compare_ocr.process_document(self.pdf, settings=self.settings)
            compare_ocr.process_document(self.pdf, settings=replace(self.settings, dpi=160))
        self.assertEqual(paddle.call_count, 3)
        self.assertIn("Changed source", updated[1]["selected_text"])

    def test_page_limit_and_quality_config_reuse_checkpoints(self):
        self.make_pdf(["scan", "scan"])
        with patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success) as paddle, \
             patch.object(compare_ocr, "get_tesseract_result", side_effect=self.tesseract_success):
            compare_ocr.process_document(self.pdf, max_pages=1, settings=self.settings)
            compare_ocr.process_document(self.pdf, settings=self.settings)
            compare_ocr.process_document(self.pdf, settings=replace(self.settings, min_similarity=0))
            compare_ocr.process_document(self.pdf, settings=self.settings, resume=False)
        self.assertEqual([call.args[1] for call in paddle.call_args_list], [[1], [2], [1, 2]])

    def test_review_addition_reuses_extraction(self):
        self.make_pdf(["scan"])
        review = self.root / "review.json"
        compare_ocr.save_json({
            "page": 1, "pdf_sha256": compare_ocr.file_digest(self.pdf),
            "formulas": [{"status": "verified", "label": "Result", "latex": "x=1"}],
            "page_review": {"verified_text": ["Example"], "remaining_issues": [], "math_corrections": ["Check assignment"]},
        }, review)
        with patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success) as paddle, \
             patch.object(compare_ocr, "get_tesseract_result", side_effect=self.tesseract_success):
            normal = compare_ocr.process_document(self.pdf, settings=self.settings)
            checked = compare_ocr.process_document(self.pdf, formula_review=review, settings=self.settings)
        self.assertEqual(paddle.call_count, 1)
        self.assertNotIn("page_review", normal[0])
        self.assertEqual(checked[0]["reviewed_formulas"][0]["latex"], "x=1")

    def test_one_engine_and_no_text_result(self):
        self.make_pdf(["scan"])
        with patch.object(compare_ocr, "run_paddle") as paddle, \
             patch.object(compare_ocr, "get_tesseract_result", return_value={
                "engine": "tesseract", "text": "", "average_confidence": None,
             }):
            rows = compare_ocr.process_document(self.pdf, settings=OCRSettings(engine="tesseract"))
        paddle.assert_not_called()
        self.assertIsNone(rows[0]["paddleocr"])
        self.assertEqual(rows[0]["quality"]["status"], "no_text")
        self.assertEqual(rows[0]["processing_state"], "completed")
        self.assertIn("no_text_extracted", rows[0]["quality"]["issues"])

    def test_missing_corrupt_and_encrypted_inputs(self):
        with self.assertRaises(FileNotFoundError):
            compare_ocr.process_document(self.pdf, settings=self.settings)
        self.pdf.write_bytes(b"not a PDF")
        with self.assertRaises((ValueError, RuntimeError)):
            compare_ocr.process_document(self.pdf, settings=self.settings)
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(self.pdf, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")
        with self.assertRaisesRegex(ValueError, "password-protected"):
            compare_ocr.process_document(self.pdf, settings=self.settings)

    def test_batch_continues_after_a_damaged_pdf(self):
        self.make_pdf(["digital"])
        (self.root / "a-damaged.pdf").write_bytes(b"broken")
        with patch.object(ingestion_pipeline, "ROOT", self.root):
            summary = ingestion_pipeline.run_ingestion(self.root, settings=self.settings)
        self.assertEqual([entry["status"] for entry in summary], ["failed", "completed"])
        self.assertEqual(self.read(self.root / "outputs" / "ingestion_summary.json"), summary)


    def test_fast_mode_routes_weak_text_and_shares_dual_checkpoints(self):
        self.make_pdf(["scan"] * 4)
        settings = replace(self.settings, engine="fast")
        outputs = [
            {"engine": "tesseract", "text": "Long enough for the first pass", "average_confidence": 80},
            {"engine": "tesseract", "text": "Too short", "average_confidence": 95},
            {"engine": "tesseract", "text": "Long but not very reliable", "average_confidence": 22},
            {"engine": "tesseract", "text": "", "average_confidence": None},
        ]
        with patch.dict("os.environ", {"OCR_TESSERACT_WORKERS": "1"}), \
             patch.object(compare_ocr, "recognize_image", side_effect=outputs), \
             patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success) as paddle:
            rows = compare_ocr.process_document(self.pdf, settings=settings)
            self.assertEqual(paddle.call_args.args[1], [2, 3, 4])
            self.assertIn("paddle_skipped", rows[0])
            self.assertFalse(rows[0]["errors"])
            self.assertTrue(rows[0]["quality"]["needs_review"])
            self.assertEqual(rows[3]["selected_text_source"], "paddleocr")
            compare_ocr.process_document(self.pdf, settings=self.settings)
            self.assertEqual(paddle.call_args.args[1], [1])
            rows = compare_ocr.process_document(self.pdf, settings=settings)
            self.assertEqual(paddle.call_count, 2)
            self.assertTrue(all(row["paddleocr"] for row in rows))

    def test_fast_mode_worker_error_keeps_page_and_retries(self):
        self.make_pdf(["scan", "scan"])
        settings = replace(self.settings, engine="fast")
        with patch.object(compare_ocr, "run_paddle", side_effect=self.paddle_success), \
             patch.object(compare_ocr, "recognize_image", side_effect=RuntimeError("OCR failure")):
            rows = compare_ocr.process_document(self.pdf, settings=settings)
        self.assertEqual([row["page"] for row in rows], [1, 2])
        self.assertTrue(all("tesseract" in row["errors"] for row in rows))
        with patch.object(compare_ocr, "run_paddle") as paddle, \
             patch.object(compare_ocr, "recognize_image", return_value=self.tesseract_success(None, settings)):
            rows = compare_ocr.process_document(self.pdf, settings=settings)
            paddle.assert_not_called()
            self.assertTrue(all(not row["errors"] for row in rows))

    def test_fast_keeps_native_and_reports_when_paddle_is_unavailable(self):
        self.make_pdf(["hybrid"])
        with patch.object(compare_ocr, "recognize_image", return_value={
                "engine": "tesseract", "text": "", "average_confidence": None,
             }), patch.object(compare_ocr, "run_paddle", side_effect=FileNotFoundError("missing")):
            row, = compare_ocr.process_document(self.pdf, settings=replace(self.settings, engine="fast"))
        self.assertIn("paddleocr", row["errors"])
        self.assertEqual(row["selected_text_source"], "native")
        self.assertNotIn("paddle_skipped", row)

    def test_fast_worker_limit(self):
        self.make_pdf(["scan"])
        with patch.dict("os.environ", {"OCR_TESSERACT_WORKERS": "0"}), self.assertRaises(ValueError):
            compare_ocr.process_document(self.pdf, settings=replace(self.settings, engine="fast"))


class LayoutTests(unittest.TestCase):
    def test_large_page_render_respects_pixel_budget(self):
        with pymupdf.open() as document:
            page = document.new_page(width=2400, height=1200)
            pixmap = render_pixmap(page, dpi=300, max_pixels=100_000)
        self.assertLessEqual(pixmap.width * pixmap.height, 100_000)
        self.assertLess(pixmap.xres, 300)

    def test_same_filename_in_two_folders_has_distinct_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(compare_ocr, "ROOT", root):
                first = compare_ocr.get_output_paths(root / "one" / "same.pdf")
                second = compare_ocr.get_output_paths(root / "two" / "same.pdf")
            self.assertNotEqual(first, second)

    def test_rotated_overlapping_images_are_not_counted_twice(self):
        with pymupdf.open() as document:
            page = document.new_page(width=100, height=200)
            image = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 10, 10), False)
            image.clear_with(200)
            for _ in range(2):
                page.insert_image((0, 0, 100, 100), pixmap=image)
            page.set_rotation(90)
            self.assertEqual(analyze_page(page)["image_coverage"], .5)


if __name__ == "__main__":
    unittest.main()
