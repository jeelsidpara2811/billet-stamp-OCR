"""
Image preprocessing utilities for OCR.
"""

import os
import cv2
import numpy as np
from .deskew import deskew


def read_image(image_path):
    """Load image from disk."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return img


def save_image(image, save_path):
    """Save image, creating parent directories if needed."""
    save_path = str(save_path)
    parent = os.path.dirname(save_path)
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    cv2.imwrite(save_path, image)


def _mask_qr_on_face(bgr):
    """
    Detect and paint over QR codes to prevent OCR from reading them.
    """
    det = cv2.QRCodeDetector()
    data, pts, _ = det.detectAndDecode(bgr)
    
    if pts is not None and len(pts) == 1:
        pts = pts[0].astype(int)
        x1 = max(0, min(pts[:, 0]))
        y1 = max(0, min(pts[:, 1]))
        x2 = min(bgr.shape[1] - 1, max(pts[:, 0]))
        y2 = min(bgr.shape[0] - 1, max(pts[:, 1]))
        
        # Add padding and paint white rectangle
        pad = 12
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(bgr.shape[1] - 1, x2 + pad), min(bgr.shape[0] - 1, y2 + pad)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (255, 255, 255), thickness=-1)
    
    return bgr


def _warp_billet_face(bgr):
    """
    Find billet front face and apply perspective transform to frontal view.
    
    Uses edge detection and contour finding to locate the largest quadrilateral,
    then warps it to a rectangle.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), 1)
    
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not cnts:
        return bgr
    
    # Find largest quadrilateral
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    best = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            best = approx
            break
    
    if best is None:
        return bgr
    
    pts = best.reshape(4, 2).astype(np.float32)
    
    # Order points: top-left, top-right, bottom-right, bottom-left
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    
    # Calculate output dimensions
    w = int(max(
        np.linalg.norm(ordered[2] - ordered[3]),
        np.linalg.norm(ordered[1] - ordered[0])
    ))
    h = int(max(
        np.linalg.norm(ordered[1] - ordered[2]),
        np.linalg.norm(ordered[0] - ordered[3])
    ))
    
    w = max(w, 400)
    h = max(h, 400)
    
    dst = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)
    
    M = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(bgr, M, (w, h))


def preprocess_for_ocr(image, scale_up=True):
    """
    Complete preprocessing pipeline for OCR.
    
    Steps: warp → mask QR → deskew → grayscale → upscale → denoise → 
           enhance contrast → binarize → morphological cleanup → invert
    
    Returns binary image with black text on white background.
    """
    # Perspective correction and noise removal
    img = _warp_billet_face(image)
    img = _mask_qr_on_face(img)
    img = deskew(img)
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Upscale if needed for better OCR accuracy
    h, w = gray.shape[:2]
    if scale_up and max(h, w) < 1100:
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    
    # Denoise while preserving edges
    den = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh = clahe.apply(den)
    
    # Binarize (white text on black temporarily)
    binv = cv2.adaptiveThreshold(
        enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    
    # Morphological cleanup
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binv = cv2.morphologyEx(binv, cv2.MORPH_CLOSE, k, iterations=1)
    binv = cv2.morphologyEx(binv, cv2.MORPH_OPEN, k, iterations=1)
    
    # Invert to black text on white
    return cv2.bitwise_not(binv)