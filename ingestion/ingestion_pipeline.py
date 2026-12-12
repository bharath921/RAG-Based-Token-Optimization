import argparse
from pathlib import Path

from ingestion.pdf_loader import load_pdf_paths
from ingestion.compare_ocr import ROOT, process_document, save_json
from ingestion.ocr_settings import OCRSettings


def run_ingestion(source, max_files=None, max_pages=None, *, settings=None, resume=True):
    if max_files is not None and max_files < 1:
        raise ValueError("max_files must be positive")
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive")

    pdf_paths = load_pdf_paths(source)

    if max_files is not None:
        pdf_paths = pdf_paths[:max_files]

    print("PDF files selected:", len(pdf_paths))

    settings = settings or OCRSettings.from_environment()
    summary_path = ROOT / "outputs" / "ingestion_summary.json"
    summary = [{"pdf": str(path.resolve()), "status": "pending"} for path in pdf_paths]
    save_json(summary, summary_path)
    for index, (pdf_path, entry) in enumerate(zip(pdf_paths, summary), start=1):
        print(f"\nDocument {index}/{len(pdf_paths)}: {pdf_path.name}")
        entry["status"] = "processing"
        save_json(summary, summary_path)
        try:
            results = process_document(
                pdf_path, max_pages=max_pages, settings=settings, resume=resume,
            )
            entry.update(
                status="incomplete" if any(item["errors"] for item in results) else "completed",
                pages_processed=len(results),
                pages_needing_review=sum(item["quality"]["needs_review"] for item in results),
                ocr_pages=sum(item["needs_ocr"] for item in results),
                pages_with_errors=sum(bool(item["errors"]) for item in results),
            )
        except KeyboardInterrupt:
            entry["status"] = "interrupted"
            save_json(summary, summary_path)
            raise
        except Exception as error:
            print("Document failed:", error)
            entry.update(status="failed", error=str(error))
        save_json(summary, summary_path)

    print("\nIngestion run finished.")
    print("Documents processed:", len(summary))

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        default="datasets/pdfs"
    )

    parser.add_argument(
        "--limit-files",
        type=int,
        default=None
    )

    parser.add_argument(
        "--pages",
        type=int,
        default=None
    )

    parser.add_argument("--engine", choices=("both", "paddle", "tesseract", "fast"))
    parser.add_argument("--no-resume", action="store_true", help="Reprocess selected documents from scratch")
    args = parser.parse_args()

    if args.limit_files is not None and args.limit_files < 1:
        parser.error("--limit-files must be positive")

    if args.pages is not None and args.pages < 1:
        parser.error("--pages must be positive")

    source = Path(args.source)

    if not source.is_absolute():
        source = ROOT / source

    try:
        run_ingestion(
            source, max_files=args.limit_files, max_pages=args.pages,
            settings=OCRSettings.for_cli(args.engine), resume=not args.no_resume,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
