"""Multilingual poster OCR detection & region-level text protection mask package."""

from poster_engine.ocr.mask import build_text_protection_masks, render_ocr_visualization
from poster_engine.ocr.paddle_ocr import OCRResult, PosterOCREngine

__all__ = [
    "OCRResult",
    "PosterOCREngine",
    "build_text_protection_masks",
    "render_ocr_visualization",
]
