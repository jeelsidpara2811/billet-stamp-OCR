"""
Image deskewing using Hough line detection.
"""

import cv2
import numpy as np


def deskew(image):
    """
    Rotate skewed image to horizontal using dominant line angle detection.
    
    Returns original image if skew angle cannot be reliably detected.
    """
    if image is None:
        return image
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    if edges is None or edges.size == 0:
        return image
    
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)
    
    if lines is None:
        return image
    
    # Collect line angles and normalize to [-90, 90]
    angles = []
    for line in lines[:80]:
        theta = line[0, 1]
        deg = (theta * 180.0 / np.pi)
        if deg > 90:
            deg -= 180
        angles.append(deg)
    
    if not angles:
        return image
    
    angle = np.median(angles)
    
    # Skip rotation if angle is negligible
    if abs(angle) < 0.5:
        return image
    
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)