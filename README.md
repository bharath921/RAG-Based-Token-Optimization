# RAG-Based Token Optimization

**Current stage: PDF ingestion and OCR.** This project turns digital, scanned, and mixed PDFs into page-by-page text and JSON reports. It preserves the original PDF text alongside OCR alternatives and flags pages that need a human check. The pipeline stops before chunking, embeddings, retrieval, or generation.

[Setup](#windows-setup) · [Run OCR](#run-ocr) · [Read the output](#read-the-output) · [Formula reviews](#attach-formula-reviews) · [Batch results](#batch-results)

## Windows setup

Run these PowerShell commands from the repository root. The local CPU setup used Python 3.11. Install [requirements.txt](requirements.txt) in the main environment and [requirements-paddle.txt](requirements-paddle.txt) in the worker environment. The two files pin different PyMuPDF versions to match the local setup. Skip environment creation if they already exist.

### Main pipeline

Install the Tesseract executable with English language data. The pipeline checks the standard Windows installation and then the system PATH. If Tesseract is installed elsewhere, set `$env:TESSERACT_CMD` to the full path to `tesseract.exe`.

```powershell
py -3.11 -m venv venv
& .\venv\Scripts\python.exe -m pip install -r requirements.txt
```

The dataset uses Git LFS. If a PDF in a fresh checkout contains only a short text pointer, install Git LFS and run `git lfs pull`. You can also pass a path to your own PDF or directory.

### PaddleOCR worker

Skip this step for `--engine tesseract`. The commands below use the PaddlePaddle and PaddleOCR versions from the local CPU run.

```powershell
py -3.11 -m venv paddle_test_env
& .\paddle_test_env\Scripts\python.exe -m pip install -r requirements-paddle.txt
& .\paddle_test_env\Scripts\python.exe -c "import cv2, paddle, paddleocr, pymupdf"
```

The worker requirements include `opencv-contrib-python`, which provides `cv2`. Avoid installing a second OpenCV package in that environment. Set `$env:PADDLE_PYTHON` to use a different interpreter. The first PaddleOCR run may download the document orientation model and the PP-OCRv6 small text detection and recognition models.

## Run OCR

Start with one PDF. This example uses Tesseract alone and prints the path to the text export.

```powershell
& .\venv\Scripts\python.exe -m ingestion.compare_ocr --pdf "datasets/pdfs/scanned/english assignment.pdf" --engine tesseract
```

To process all PDFs in a folder and its subfolders, use the batch command.

```powershell
& .\venv\Scripts\python.exe -m ingestion.ingestion_pipeline --source datasets/pdfs --engine fast
```

The batch command also accepts a single PDF. Use `--limit-files 2 --pages 3` to process up to three pages in each of the first two files. Without limits it processes every page.

| Mode | What runs on pages routed to OCR |
| --- | --- |
| `fast` | Up to two Tesseract jobs in parallel by default. PaddleOCR runs selectively. |
| `both` (default) | Tesseract and PaddleOCR, for a side-by-side comparison. |
| `tesseract` | Tesseract only. No PaddleOCR environment required. |
| `paddle` | PaddleOCR only. No Tesseract executable required. |

The [page classifier](ingestion/document_quality.py) checks each page separately. A searchable page with an embedded image can still go through OCR. Pages without native text may also need OCR for vector drawings or annotations.

**Fast mode** reuses compatible PaddleOCR results. It requests a new result when the PDF text layer looks unreliable, Tesseract fails, the trimmed text has fewer than 20 characters, or confidence is missing or below the configured threshold. Intentional skips are marked `paddle_skipped`. High confidence can still hide mistakes, especially in handwriting.

### Resume an interrupted run

Repeat the same command. The pipeline verifies the source and saved outputs, reuses valid page checkpoints, and retries missing work. Fast mode and both-engine mode share compatible extraction checkpoints. Use `--engine both` to request missing PaddleOCR comparisons.

- A changed source, implementation, rendering configuration, executable, package, or model can invalidate cached work. A first-time model download can cause this on the next run.
- Page limits, confidence thresholds, and attached reviews can change the report while reusing compatible extraction results.
- `--no-resume` starts a fresh extraction and moves the old checkpoint set aside.
- Each run replaces the current report for that PDF. A limited run can replace a full report. Each batch also replaces the previous batch summary.

## Read the output

Open **`extracted_text.txt`** to copy text. Each page has a numbered section, including pages where no text was found. The export labels uncertain pages and removes duplicate blocks and OCR lines that match complete native lines. The JSON retains the original candidates.

| File | Contents |
| --- | --- |
| `outputs/ingestion_summary.json` | The latest batch, with document state, page totals, review counts, and errors |
| `outputs/ocr/<name>_<id>/extracted_text.txt` | Copy-ready page sections, OCR alternatives, and any attached review notes |
| `ocr_final_results.json` in the same folder | One record per selected page, with text, confidence, coordinates, quality flags, and errors |
| `paddle_results.json` | Successful PaddleOCR results |
| `manifest.json` | Source fingerprint, run ID, selected pages, configuration, processing state, and output hashes |

The document ID comes from the source path, so PDFs with the same name can coexist. On Windows, long checkpoint paths use `outputs/ocr/_retry/<document_id>/checkpoints`. Reports stay in their usual document folders.

### Find pages that need attention

A completed document may still need review. An incomplete document may still contain usable text from a working engine. Check `manifest.json` for processing state and each page's `quality` and `errors` for transcription issues.

```powershell
$batch = Get-Content .\outputs\ingestion_summary.json -Raw -Encoding utf8 | ConvertFrom-Json
$batch | Where-Object { $_.status -ne 'completed' -or $_.pages_needing_review -gt 0 } |
    Select-Object pdf, status, pages_processed, pages_needing_review, pages_with_errors
```

| Page status | Meaning |
| --- | --- |
| `approved` | Native text passed the automatic checks. `final_text` is populated. |
| `native_pending_review` | Native text needs inspection. |
| `ocr_unverified` | OCR returned text that needs inspection. |
| `ocr_failed` | An extraction error left no usable text. |
| `no_text` | No text was found. Check whether the page is blank. |

`selected_text` is the preferred candidate for inspection. The usual order is native text, PaddleOCR, then Tesseract. A suspect text layer moves native text to the end. Only approved pages populate `final_text`. OCR confidence and agreement do not establish accuracy.

Coordinates use normalized `[left, top, right, bottom]` boxes. Native blocks and Tesseract words use the rendered PDF frame. PaddleOCR lines use the orientation-corrected frame and include `rotation_degrees`. The comparison samples the first 4,000 normalized characters from each engine. Check reading order manually for columns, tables, and diagrams.

## Attach formula reviews

The [four review files](ingestion/reviews) belong to one specific scan. Each file must match the PDF's SHA-256 and reference a page included in the run. Pass each review explicitly when generating the report.

```powershell
& .\venv\Scripts\python.exe -m ingestion.compare_ocr `
    --pdf "datasets/pdfs/scanned/Adobe Scan 12-Jul-2024.pdf" --engine fast `
    --formula-review ingestion/reviews/adobe-scan-12-jul-2024-page-1.json `
    --formula-review ingestion/reviews/adobe-scan-12-jul-2024-page-2.json `
    --formula-review ingestion/reviews/adobe-scan-12-jul-2024-page-3.json `
    --formula-review ingestion/reviews/adobe-scan-12-jul-2024-page-4.json
```

The scan has **42 verified formulas, 8 remaining scan issues, and 7 math corrections**. A verified formula matches the visible writing. Corrections to the underlying math appear separately. Reviews add annotations to the report and leave the original OCR results intact. A later batch run does not automatically reattach these files.

## Batch results

The local run covered **68 PDFs and 2,974 pages** in **30 hours 10 minutes** of elapsed time, including interruptions and recovery. It began in both-engine mode. Recovery used native text and Tesseract for an 851-page book and prioritized empty pages and the reviewed scan for PaddleOCR retries. This was a mixed run, so the elapsed time does not predict a fresh fast-mode run.

| Outcome | Count |
| --- | ---: |
| PDFs with reports | 68 |
| PDFs completed without engine errors | 38 |
| PDFs with partial engine failures | 30 |
| Pages routed to OCR | 1,991 |
| Pages with text | 2,956 |
| Pages with no text | 18 |
| Pages automatically approved | 558 |
| Pages flagged for review | 2,416 |

All 723 pages with PaddleOCR errors retained text from Tesseract or the PDF. Of the 18 pages without text, 17 rendered entirely white at 150 DPI. The remaining scan showed faint marks consistent with writing showing through from the previous page.

On a separate six-page Tesseract comparison, two workers took **7.8 seconds** versus **13.7 seconds** with the original settings. Text, confidence, and word positions matched on all six pages. Runtime varies with hardware, page density, and model startup.

<details>
<summary>Earlier single-document measurements with cached models</summary>

| Input | Mode | Pages | First run | Resume |
| --- | --- | ---: | ---: | ---: |
| `4R0_DATAANALYST.pdf` | Native text | 1 | 0.15 s | 0.077 s |
| `english assignment.pdf` | Both engines | 5 | 153.62 s | 0.198 s |
| `english assignment.pdf` | PaddleOCR only | 5 | 178.70 s | 0.346 s |
| `Adobe Scan 12-Jul-2024.pdf` | Both engines and four reviews | 4 | 322.39 s | 0.144 s |

The classification-only pass took 67.55 seconds for all 2,974 pages. Of the pages routed to OCR, 617 had searchable text and embedded images. The main Python process peaked at 137.6 MiB in the initial sample benchmark. The PaddleOCR worker peaked at 835.9 MiB in the four-page run. These figures measure individual processes.

</details>

## Configuration

Set environment variables in PowerShell before running the command. For example, use `$env:OCR_TESSERACT_WORKERS = '1'` to reduce concurrent memory use. The fast CLI sets `OMP_THREAD_LIMIT` to 1 when unset.

| Variable | Default | Purpose |
| --- | ---: | --- |
| `OCR_ENGINE` | `both` | Mode when `--engine` is omitted |
| `OCR_TESSERACT_WORKERS` | 2 | Fast-mode parallel jobs, 1–4 |
| `OCR_DPI` | 200 | Target render resolution, 72–600 DPI |
| `OCR_MAX_PIXELS` | 6000000 | Cap on page pixels. Large pages render at a lower effective DPI. |
| `OCR_CPU_THREADS` | 4 | PaddleOCR CPU threads |
| `OCR_TESSERACT_PSM` | 3 | Page segmentation mode, 3, 6, or 11 |
| `OCR_TESSERACT_TIMEOUT` | 60 | Seconds per Tesseract page |
| `OCR_PADDLE_TIMEOUT` | 0 | Seconds per PaddleOCR worker, with 0 for no timeout |
| `OCR_TESSERACT_MIN_CONFIDENCE` | 50 | Tesseract threshold on a 0–100 scale |
| `OCR_PADDLE_MIN_CONFIDENCE` | 0.55 | PaddleOCR threshold on a 0–1 scale |
| `OCR_MIN_SIMILARITY` | 0.50 | Flag disagreement below this similarity |

## Tests

Run the [isolated regression suite](ingestion/tests/test_pipeline.py) from the repository root. It uses temporary PDFs and simulated OCR results. Other scripts under `ingestion/tests` include exploratory runs that use local data or models.

```powershell
& .\venv\Scripts\python.exe -m unittest discover -s ingestion/tests -p test_pipeline.py -v
```
