from difflib import SequenceMatcher
from unicodedata import category


def compare_texts(first, second):
    first = " ".join(first.casefold().split())
    second = " ".join(second.casefold().split())
    if not first or not second:
        return None
    # Bound comparison cost on dense pages. This is a diagnostic sample.
    return SequenceMatcher(None, first[:4000], second[:4000], autojunk=False).ratio()


def assess_page(page, settings):
    native = page["native_text"]
    tesseract = page["tesseract"]
    paddle = page["paddleocr"]
    t_text = tesseract["text"] if tesseract else ""
    p_text = paddle["text"] if paddle else ""
    similarity = compare_texts(t_text, p_text)
    issues = []
    errors = {}
    if page.get("analysis_error"):
        errors["analysis"] = page["analysis_error"]
        issues.append("page_analysis_error")
    for engine, result, threshold in (
        ("tesseract", tesseract, settings.tesseract_min_confidence),
        ("paddleocr", paddle, settings.paddle_min_confidence),
    ):
        if result is None:
            continue
        if result.get("error"):
            errors[engine] = result["error"]
            issues.append(f"{engine}_error")
        elif not result["text"].strip():
            issues.append(f"{engine}_empty")
        elif result["average_confidence"] is None or result["average_confidence"] < threshold:
            issues.append(f"low_{engine}_confidence")

    if similarity is not None and similarity < settings.min_similarity:
        issues.append("ocr_disagreement")
    if any(
        "�" in content or any(category(c) in {"Cc", "Co"} and not c.isspace() for c in content)
        for content in (native, t_text, p_text)
    ):
        issues.append("suspicious_characters")
    if page.get("reading_order_risk"):
        issues.append("reading_order_needs_review")
    if page["page_type"] in ("vector_candidate", "image_heavy"):
        issues.append("visual_content_needs_review")
    if page["needs_ocr"] and any(
        ("=" in text and any(c.isdigit() for c in text))
        or any(c in text for c in "∫∂√∑")
        for text in (native, t_text, p_text)
    ):
        issues.append("math_needs_validation")
    if page["page_type"] in ("digital_short", "short_text_with_image"):
        issues.append("short_native_text")

    if not any(text.strip() for text in (native, p_text, t_text)):
        status = "ocr_failed" if errors else "no_text"
        issues.append("no_text_extracted" if page["needs_ocr"] else "apparently_blank")
    elif page["needs_ocr"]:
        status = "ocr_unverified" if p_text.strip() or t_text.strip() else "native_pending_review"
        if not (p_text.strip() or t_text.strip()):
            issues.append("no_ocr_text")
    elif issues:
        status = "native_pending_review"
    else:
        status = "approved"

    # Keep native text authoritative for hybrid pages with both native and OCR candidates.
    alternatives = [(native, "native"), (p_text, "paddleocr"), (t_text, "tesseract")]
    if page["page_type"] == "suspect_text_layer":
        alternatives = alternatives[1:] + alternatives[:1]
    selected_text, selected_source = next(
        ((text, source) for text, source in alternatives if text.strip()), ("", None)
    )
    page.update(
        similarity=similarity,
        quality={"status": status, "needs_review": status != "approved", "issues": issues},
        errors=errors,
        processing_state="incomplete" if errors else "completed",
        selected_text=selected_text,
        selected_text_source=selected_source,
        final_text=selected_text if status == "approved" else "",
    )
