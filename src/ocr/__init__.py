"""
OCR module using Tesseract.

Provides wrapper functions for digit extraction.
"""

from .ocr_utils import ocr_digits, ocr_data

__all__ = ['ocr_digits', 'ocr_data']