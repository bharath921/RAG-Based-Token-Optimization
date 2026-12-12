import os
from dataclasses import dataclass


@dataclass(frozen=True)
class OCRSettings:
    engine: str = "both"
    dpi: int = 200
    max_pixels: int = 6_000_000
    cpu_threads: int = 4
    tesseract_psm: int = 3
    tesseract_timeout: int = 60
    paddle_timeout: int = 0
    tesseract_min_confidence: float = 50
    paddle_min_confidence: float = 0.55
    min_similarity: float = 0.50

    def __post_init__(self):
        if self.engine not in ("both", "paddle", "tesseract", "fast"):
            raise ValueError("OCR engine must be both, paddle, tesseract, or fast")
        if not 72 <= self.dpi <= 600 or not 10_000 <= self.max_pixels <= 30_000_000:
            raise ValueError("OCR DPI must be 72–600 and pixel limit 10,000–30,000,000")
        if self.cpu_threads < 1 or self.tesseract_psm not in (3, 6, 11):
            raise ValueError("CPU threads must be positive and Tesseract PSM must be 3, 6, or 11")
        if self.tesseract_timeout < 1 or self.paddle_timeout < 0:
            raise ValueError("Tesseract timeout must be positive and Paddle timeout nonnegative")
        if not (
            0 <= self.tesseract_min_confidence <= 100
            and 0 <= self.paddle_min_confidence <= 1
            and 0 <= self.min_similarity <= 1
        ):
            raise ValueError("OCR confidence or similarity threshold is out of range")

    @classmethod
    def from_environment(cls, engine=None):
        defaults = cls()
        values = {}
        for name, default in vars(defaults).items():
            value = os.environ.get(f"OCR_{name.upper()}")
            if value is not None:
                try:
                    values[name] = type(default)(value)
                except ValueError as error:
                    raise ValueError(f"Invalid OCR_{name.upper()}: {value}") from error
        if engine is not None:
            values["engine"] = engine
        return cls(**values)

    @classmethod
    def for_cli(cls, engine=None):
        settings = cls.from_environment(engine)
        if settings.engine == "fast":
            # Avoid multiplying Tesseract's OpenMP threads by the page workers.
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        return settings
