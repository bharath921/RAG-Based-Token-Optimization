# Token Reduzer

The PDF ingestion stage extracts native text, identifies pages that need OCR, and compares Tesseract and PaddleOCR results for those pages.

## Run ingestion

Install the Python dependencies with `python -m pip install -r requirements.txt`. Install the Tesseract executable and add it to PATH, or set `TESSERACT_CMD` to its full path. The default Windows installation path is detected automatically.

Run from the project root.

```powershell
python -m ingestion.ingestion_pipeline --source datasets/pdfs
python -m ingestion.compare_ocr --pdf "datasets/pdfs/scanned/english assignment.pdf"
```

The ingestion command accepts one PDF or a directory of PDFs. It scans directories recursively and processes every page by default. Use `--limit-files` or `--pages` to restrict a test run.

PaddleOCR runs in the existing `paddle_test_env/Scripts/python.exe` environment by default. It corrects page orientation before running the PP-OCRv6 small detection and recognition models with oneDNN on the CPU. PaddleOCR downloads missing models on first use. Set `PADDLE_PYTHON` to use another Python interpreter with the base requirements, a PaddleOCR 3 release that supports PP-OCRv6, PaddlePaddle, and OpenCV installed. In both-engine mode, Tesseract can still run when PaddleOCR is unavailable, and affected pages are flagged for review.

The batch summary is written to `outputs/ingestion_summary.json`. Each PDF has a separate directory under `outputs/ocr/` with `ocr_final_results.json` and a copy-ready `extracted_text.txt`. The text file has a section for every processed page, including pages with no readable text. It includes the native PDF text and distinct OCR candidates, plus any attached scan-checked formulas and notes. Pages with images use OCR even when they also contain searchable text. Pages with only vector drawings or annotations also get an OCR pass when they have no native text.

Pages needing review are labeled in the text file. Their JSON report continues to leave `final_text` empty and keeps the available candidates for inspection.

## Attach a formula review

For a PDF with equations checked against the scan, pass its review file to the comparison command.

```powershell
python -m ingestion.compare_ocr --pdf "datasets/pdfs/scanned/Adobe Scan 12-Jul-2024.pdf" --formula-review ingestion/reviews/adobe-scan-12-jul-2024-page-4.json
```

The review must match the PDF's SHA-256 hash and specify a page included in the run. It adds `reviewed_formulas` to that page's report, with LaTeX and a status for each formula. The OCR candidates and page-level review flags are still available alongside it. Attaching a review uses the existing transcription and requires no additional model inference.

Repeat `--formula-review` once per reviewed page to attach several reviews in the same run. The `ingestion/reviews` folder includes one review file per page of this four-page scan.

A review can also include a `page_review` object with `verified_text` and `remaining_issues` lists for scan-checked text, unclear marks, and clipped material. A verified formula matches the visible writing. The optional `math_corrections` list records corrections to the handwritten math separately from the scan transcription.


## Run and resume on Windows

From the project root, use the main virtual environment directly.

```powershell
& .\venv\Scripts\python.exe -m unittest discover -s ingestion/tests -p test_pipeline.py -v
& .\venv\Scripts\python.exe -m ingestion.compare_ocr --pdf "datasets/pdfs/scanned/english assignment.pdf"
& .\venv\Scripts\python.exe -m ingestion.ingestion_pipeline --source datasets/pdfs
```

After an interruption, run the same command again. Each successful page analysis or OCR engine result gets its own atomic checkpoint. The manifest records `processing`, `incomplete`, or `completed`. A matching completed report is read directly when its output hashes match. Otherwise the pipeline rebuilds the report from valid checkpoints and retries missing or failed work. The batch summary records progress after each document, including pending, failed, incomplete, and interrupted runs.

Resume keys include the source PDF's SHA-256, the implementation, relevant settings, and local OCR executable, package, and model signatures. Page limits and attached reviews affect the report identity while sharing extraction checkpoints for the same source and OCR configuration. Confidence thresholds also allow checkpoint reuse. A first-time model download changes the local model signature and may start a new checkpoint namespace on the following run. `--no-resume` forces fresh extraction and retains prior checkpoints in a discarded run folder. Legacy outputs without a matching manifest are processed once with the current schema.

### CPU and OCR settings

For faster runs on this CPU, use the following command from the project root.

```powershell
& .\venv\Scripts\python.exe -m ingestion.ingestion_pipeline --source datasets/pdfs --engine fast
```

Fast mode renders pages on the main thread and runs up to two Tesseract jobs at once. It keeps existing PaddleOCR results. It requests a new PaddleOCR result if the PDF text layer looks unreliable, Tesseract fails, the text has fewer than 20 characters after trimming, or confidence is missing or below `OCR_TESSERACT_MIN_CONFIDENCE`. An intentional skip is recorded as `paddle_skipped`. A confident transcription can still be wrong, particularly on handwriting, so the usual review flags remain in place. Use `--engine both` to request all missing PaddleOCR comparisons. Fast and both share compatible per-page checkpoints. The output report records which mode produced it.

The fast CLI sets `OMP_THREAD_LIMIT` to 1 if unset. Reduce `OCR_TESSERACT_WORKERS` to 1 if memory is tight. On Windows, long checkpoint paths use `outputs/ocr/_retry/<document_id>/checkpoints` to leave room for temporary filenames. The PDF report and text export stay in the document directory.

Use `--engine both` for comparison or choose `--engine paddle` or `--engine tesseract` for a single engine. Each command uses one engine configuration per run. PaddleOCR initializes its models once per PDF with pending PaddleOCR pages. DPI and the pixel cap apply to both engines. Large pages are rendered at a smaller effective DPI, which is recorded in each OCR result.

| PowerShell environment variable | Default | Purpose |
|---|---:|---|
| `OCR_ENGINE` | `both` | Select engines when no CLI override is present |
| `OCR_TESSERACT_WORKERS` | 2 | Concurrent Tesseract jobs in fast mode, from 1 to 4 |
| `OCR_DPI` | 200 | Target rendering DPI |
| `OCR_MAX_PIXELS` | 6000000 | Page render pixel cap |
| `OCR_CPU_THREADS` | 4 | PaddleOCR CPU threads |
| `OCR_TESSERACT_PSM` | 3 | Tesseract layout mode, one of 3, 6, or 11 |
| `OCR_TESSERACT_TIMEOUT` | 60 | Tesseract timeout per page in seconds |
| `OCR_PADDLE_TIMEOUT` | 0 | PaddleOCR worker timeout in seconds, where 0 allows the worker to run until completion |
| `OCR_TESSERACT_MIN_CONFIDENCE` | 50 | Tesseract review threshold on its 0–100 scale |
| `OCR_PADDLE_MIN_CONFIDENCE` | 0.55 | PaddleOCR review threshold on its 0–1 scale |
| `OCR_MIN_SIMILARITY` | 0.50 | Engine disagreement threshold |

### Output interface

Each document folder uses a source-path hash to separate PDFs with the same filename. Write operations use temporary files and atomic replacement. Read `manifest.json` first to identify the current output generation.

- `manifest.json` contains the schema version, document and run IDs, source fingerprint, selected pages, processing state, configuration, and output hashes once published.
- `ocr_final_results.json` is an ordered array with one record per selected page. The common keys include `schema_version`, `run_id`, `document_id`, `pdf`, `page` (one-based), `page_type`, `needs_ocr`, `native_text`, `native_blocks`, `tesseract`, `paddleocr`, `similarity`, `selected_text`, `selected_text_source`, `final_text`, `quality`, `errors`, and `processing_state`. Engine records include the raw text and confidence data. Engines skipped by routing or configuration have a null result.
- `paddle_results.json` contains the successful PaddleOCR page results. `extracted_text.txt` has copy-ready page sections and retained alternatives. It omits exact duplicate blocks and OCR lines that already appear as complete native lines. Raw engine and native results remain in JSON.
- Boxes are normalized `[left, top, right, bottom]`. Native blocks and Tesseract words use the rendered-PDF frame. PaddleOCR line boxes use the orientation-corrected frame, with `rotation_degrees` recorded for mapping. Engine order is retained.

```
quality.status       Meaning
approved             Native text passed the current automatic policy; final_text is available.
native_pending_review   Native text is available and the page needs inspection.
ocr_unverified       OCR returned text for inspection; final_text is empty.
ocr_failed           An extraction error occurred and no usable text was returned.
no_text              The page appears blank or a completed OCR pass returned no text.
```

`selected_text` is the preferred candidate for inspection and can be provisional. It normally prefers the native layer when present, then PaddleOCR, then Tesseract. A native layer with replacement characters prioritizes OCR. Read `final_text` from completed reports for automatically permitted text. Review the other candidates alongside their page and source before accepting them. The page review and formula corrections can accompany those candidates.

To inspect a document from PowerShell, set `$report` to the path printed by the command.

```powershell
$pages = Get-Content -LiteralPath $report -Raw -Encoding utf8 | ConvertFrom-Json
$pages | Select-Object page, page_type, selected_text_source, processing_state
$pages | Where-Object { $_.quality.needs_review } | Select-Object page, quality, errors
```

### Audit and remaining limits

- The old worker rewrote the growing PaddleOCR result list every page and kept its intermediate data in a temporary run directory. Page checkpoints now survive an interrupted run and avoid rewriting prior page payloads.
- The previous report used a blank `final_text` for several different outcomes. The new fields distinguish selection, review eligibility, and processing errors.
- Text rendering now shares one pixel-limited implementation. OCR comparisons use up to the first 4,000 normalized characters to bound dense-page comparison cost.
- Image coverage measures the union of clipped image bounding boxes. It can overestimate ink and cannot identify whether an embedded text layer is useful. Small images, image-heavy pages, and pages containing drawings with no native text can be routed to OCR. Embedded text layers, native/vector mixtures, dense tables, and separate columns can still need manual inspection.
- Coordinates, low confidence, suspicious characters, reading-order jumps, and engine disagreement are review aids. Handwriting, complex layouts, formulas, and diagrams can still be misread or fragmented. A scan-checked transcription and the mathematical correctness of the source are tracked separately.
- The historical scripts under `ingestion/tests` are exploratory. The documented test command selects the isolated regression suite.


### Measured validation

A classification-only pass opened all 68 PDFs, including 39 in the scanned directory, and classified 2,974 pages in 67.55 s. It routed 1,991 pages to OCR, including 617 searchable pages with embedded images. The following are single-run measurements with local cached models. The resume column is a second call for the same completed run, including source and output hash checks.

| Real input | OCR mode | Pages | First run | Resume |
|---|---|---:|---:|---:|
| `4R0_DATAANALYST.pdf` | Both configured; native text routed directly | 1 | 0.15 s | 0.077 s |
| `english assignment.pdf` | PaddleOCR and Tesseract | 5 | 153.62 s | 0.198 s |
| `english assignment.pdf` | PaddleOCR only | 5 | 178.70 s | 0.346 s |

Both scanned runs finished and preserved text for all five pages. Timing varies across runs, and this sample does not establish a single-engine speedup. The main Python process peaked at 137.6 MiB in this benchmark. That measurement excludes external OCR processes.

The four-page `Adobe Scan 12-Jul-2024.pdf` also completed with both engines and all four attached reviews in 322.39 s. The completed reviewed report reopened in 0.144 s without either OCR engine. Its PaddleOCR worker peaked at 835.9 MiB of Windows working set, measured inside that process. The reviewed report contains 42 verified formula entries, eight remaining scan issues, and seven mathematical corrections. This is a process measurement for one scan. Total machine memory includes the main Python process, other OCR executables, and system activity.

The completed output schema is usable for the next project stage. Automatically permitted text is exposed in `final_text`; OCR candidates stay traceable and require the recorded review before being treated as verified. CPU model startup, recognition on dense scans, and pages with incidental images remain the main runtime costs. The benchmark covers representative files, while full-corpus OCR remains a separate batch run.
