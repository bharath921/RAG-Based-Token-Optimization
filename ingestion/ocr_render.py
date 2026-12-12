from math import sqrt

import pymupdf


def render_pixmap(page, dpi=200, max_pixels=6_000_000):
    scale = dpi / 72
    width = page.rect.width * scale
    height = page.rect.height * scale
    pixels = (width + 2) * (height + 2)
    if pixels > max_pixels:
        scale *= min(sqrt(max_pixels / pixels), (max_pixels - 4) / max(width, height))
        while (page.rect.width * scale + 2) * (page.rect.height * scale + 2) > max_pixels:
            scale *= 0.99
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False,
    )
    effective_dpi = max(1, round(scale * 72))
    pixmap.set_dpi(effective_dpi, effective_dpi)
    return pixmap
