# Billet Stamp OCR – Exploration Report

---

##  Problem Statement & Assumptions

### Goal  
To build a **robust OCR system** for **hard-stamped billet IDs** under **uncontrolled industrial lighting conditions**.

### What must be true for the approach to work
- The **charge ID** is clearly visible and available for preprocessing.  
- At least **partial visibility of digits** allows for manual debugging.  
- **Illumination and contrast** can be stabilized through preprocessing.

### Where it could fail
- Extremely dark or overexposed images (high contrast variation).  
- **Overlapping or partially missing digits.**  
- **Inaccurate stamping** or severe deformation on the billet surface.

---

##  Exploratory Data Analysis (EDA) – 243 Images

### Rotation  
Most stamps required **30–60° clockwise rotation** to align horizontally,  
which significantly improved recognition accuracy for engines like Tesseract.

### Contrast  
High variance in brightness due to reflective metal surfaces.  
Applied **CLAHE (Contrast Limited Adaptive Histogram Equalization)** to locally  
enhance faint embossing and improve overall text visibility.

### ROI (Region of Interest)  
The **stamp consistently appears in the lower-right quadrant**.  
The **QR code** is ignored during OCR but can serve as a geometric anchor if needed.

### Failure Modes  
- **Blurred images** from vibration or focus issues.  
- **Glare and specular reflections** masking embossed digits.  
- **Uneven lighting** causing partial digit disappearance.

---

##  Baselines and Improvements

### Baseline Approaches
- Using **raw grayscale preprocessing**, optimized for Tesseract OCR.  
- Applying **CLAHE** to recover faint embossed digits.  
- Creating **adaptive thresholding** to handle lighting variability.

### Improvements
- **ROI cropping** to reduce background noise and speed up inference.  
- **Testing pretrained OCR models** such as **EasyOCR**, **PaddleOCR**, and **MMOCR**  
  for better generalization and reduced computational effort.

---

##  Evaluation Plan and Results

### Plan
- Reduced dataset to **10 representative images** for rapid iteration and testing.  
- Performed **manual labeling** for each image to obtain ground-truth IDs.  
- Evaluated performance using **string similarity metrics**  
  (Levenshtein distance, character accuracy) rather than pixel-level comparisons.

### Results
| Digit Type | Correct Detections | Percentage |
|-------------|--------------------|-------------|
| 6-digit numbers | 29 / 243 | **11.9%** |
| 4-digit numbers | 45 / 243 | **18.5%** |

**Interpretation:**  
OCR accuracy was strongly influenced by rotation and illumination.  
Proper preprocessing and ROI selection significantly improved readability.

---

##  What Didn’t Work (and Why)

1. **Global Otsu threshold** – failed under uneven lighting; digits vanished in glare or shadows.  
2. **CLAHE alone** – boosted contrast but also amplified surface noise and scratches.  
3. **Template matching** – couldn’t handle depth or lighting variations in embossed digits.  
4. **Naïve Hough deskew** – detected billet edges instead of text, causing wrong rotations.  
5. **Tesseract tuning** – unstable across diverse image conditions and rotations.

---

##  Next Steps

- Try **pretrained OCR models (EasyOCR, MMOCR, PaddleOCR)** to reduce computation effort and improve robustness.  
- **Collect >500 labeled images** including rotation angles for a data-driven orientation model.  
- Integrate a **real-time preprocessing pipeline** using **OpenCV (C++/CUDA)** for deployment readiness.  
- Train a **custom digit detector (YOLOv8/MMOCR text detector)** for precise ROI extraction.  

---
 
