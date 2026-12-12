import pymupdf


def normalize_text(text):
    return " ".join(text.split())


def calculate_image_coverage(page):
    page_area = page.rect.width * page.rect.height

    if page_area <= 0:
        return 0.0

    rectangles = []

    for info in page.get_image_info():
        rect = pymupdf.Rect(info["bbox"]) * page.rotation_matrix
        rect &= page.rect

        if not rect.is_empty:
            rectangles.append(rect)

    if not rectangles:
        return 0.0

    # Calculate the union of image rectangles so
    # overlapping images are not counted twice.
    x_positions = sorted(
        {value for rect in rectangles for value in (rect.x0, rect.x1)}
    )

    covered_area = 0.0

    for left, right in zip(x_positions, x_positions[1:]):
        intervals = []

        for rect in rectangles:
            if rect.x0 < right and rect.x1 > left:
                intervals.append((rect.y0, rect.y1))

        intervals.sort()
        covered_height = 0.0
        current_start = None
        current_end = None

        for start, end in intervals:
            if current_start is None:
                current_start, current_end = start, end
            elif start <= current_end:
                current_end = max(current_end, end)
            else:
                covered_height += current_end - current_start
                current_start, current_end = start, end

        if current_start is not None:
            covered_height += current_end - current_start

        covered_area += (right - left) * covered_height

    return min(covered_area / page_area, 1.0)


def analyze_page(page, *, preserve_layout=False):
    text_page = page.get_textpage()
    native_text = text_page.extractText().strip()
    if not preserve_layout:
        native_text = normalize_text(native_text)
    word_count = len(native_text.split())
    coverage = calculate_image_coverage(page)
    blocks = [block for block in text_page.extractBLOCKS() if block[6] == 0]
    native_blocks = []
    if preserve_layout and not page.rect.is_empty:
        for x0, y0, x1, y1, text, *_ in blocks:
            rect = (pymupdf.Rect(x0, y0, x1, y1) * page.rotation_matrix) & page.rect
            if not rect.is_empty and text.strip():
                native_blocks.append({
                    "text": text.strip(),
                    "bbox": [
                        round(rect.x0 / page.rect.width, 5), round(rect.y0 / page.rect.height, 5),
                        round(rect.x1 / page.rect.width, 5), round(rect.y1 / page.rect.height, 5),
                    ],
                })
    # Large upward jumps suggest separate columns or nonvisual PDF content order.
    reading_order_risk = any(
        current[1] + page.cropbox.height * 0.12 < previous[1]
        for previous, current in zip(blocks, blocks[1:])
    )
    annotated = bool(page.first_annot or page.first_widget)

    if word_count == 0 and coverage > 0:
        page_type = "scanned_candidate"
        needs_ocr = True

    elif word_count == 0:
        needs_ocr = bool(annotated or page.get_cdrawings())
        page_type = "vector_candidate" if needs_ocr else "blank_or_vector"

    elif coverage >= 0.75:
        page_type = "image_heavy"
        needs_ocr = True

    elif coverage >= 0.35:
        page_type = "hybrid_candidate"
        needs_ocr = True

    elif word_count < 20 and coverage > 0:
        page_type = "short_text_with_image"
        needs_ocr = True

    elif coverage > 0:
        page_type = "digital_with_image"
        needs_ocr = True

    elif annotated or "�" in native_text:
        page_type = "annotated_candidate" if annotated else "suspect_text_layer"
        needs_ocr = True

    elif word_count < 20:
        page_type = "digital_short"
        needs_ocr = False

    else:
        page_type = "digital"
        needs_ocr = False

    return {
        "page_type": page_type,
        "needs_ocr": needs_ocr,
        "native_text": native_text,
        "native_word_count": word_count,
        "native_blocks": native_blocks,
        "reading_order_risk": reading_order_risk,
        "image_coverage": round(coverage, 4)
    }


def analyze_document(pdf_path):
    results = []

    with pymupdf.open(pdf_path) as doc:
        if not doc.is_pdf:
            raise ValueError(f"Not a PDF: {pdf_path}")
        if doc.needs_pass:
            raise ValueError(f"PDF is password-protected: {pdf_path}")

        for index, page in enumerate(doc):
            result = analyze_page(page)
            result["page"] = index + 1
            results.append(result)

    return results
