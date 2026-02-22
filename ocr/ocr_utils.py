"""
Tesseract OCR wrapper functions.
"""

import pytesseract
from pytesseract import Output


def ocr_digits(image, oem=3, psm=6, whitelist="0123456789"):
    """
    Extract digit-only text from image.
    
    Args:
        oem: OCR Engine Mode (3 = LSTM only)
        psm: Page Segmentation Mode (6 = uniform block)
        whitelist: Characters to recognize
    """
    config = f"--oem {oem} --psm {psm} -c tessedit_char_whitelist={whitelist}"
    return pytesseract.image_to_string(image, config=config).strip()


def ocr_data(image, oem=3, psm=6, whitelist="0123456789"):
    """
    Extract detailed OCR data including bounding boxes and confidence scores.
    
    Returns dictionary with keys: text, conf, left, top, width, height, etc.
    """
    config = f"--oem {oem} --psm {psm} -c tessedit_char_whitelist={whitelist}"
    return pytesseract.image_to_data(image, config=config, output_type=Output.DICT)