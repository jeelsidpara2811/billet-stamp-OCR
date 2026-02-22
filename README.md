# Billet Stamp OCR

Automated extraction of stamped identification numbers from metal billet images using classical OCR techniques.

## Overview

This project extracts two stamped numbers from metal billet images:
- **Charge ID**: 6-digit number (e.g., `287404`)
- **Secondary Charge**: 4-digit number (e.g., `4039`)

The pipeline uses Tesseract OCR with custom preprocessing to handle challenging conditions like perspective distortion, low contrast, and scattered digits.

## Features

- **Perspective correction** using contour detection and warping
- **QR code masking** to prevent false digit detection
- **Image deskewing** using Hough line detection
- **Adaptive preprocessing** with CLAHE and morphological operations
- **Multi-PSM OCR** for robust digit detection
- **Smart grouping** to reconstruct numbers from scattered digits

## Project Structure

```
billet_stamp-main/
├── images/              # Input images
├── output/
│   ├── results.csv      # Extracted numbers (charge_id, secondary_charge)
│   └── debug/           # Preprocessed images & debug logs
├── src/
│   ├── config.py        # Path configuration
│   ├── run_pipeline.py  # Main pipeline script
│   ├── preprocessing/   # Image preprocessing modules
│   ├── ocr/             # OCR wrapper functions
│   └── *.ipynb          # Jupyter notebooks for exploration
├── requirements.txt
└── README.md
```

## Inputs

### Example of an imput image of images folder  

![OCR Input](demo_of_i_&_o/20250630_155031_053_01_01_03.png)

## Outputs 

After performing OCR

charge_id : 489730
secondary_charge : 4033

### CSV file with columns:

```csv
image_name,charge_id,secondary_charge
20250630_155031_053_01_01_03.png,489780,4033
```
## Technical Details

### Preprocessing Pipeline
1. Perspective correction (warping)
2. QR code masking
3. Deskewing
4. Grayscale conversion & upscaling
5. Bilateral filtering (denoising)
6. CLAHE (contrast enhancement)
7. Adaptive thresholding (binarization)
8. Morphological operations (cleanup)

### OCR Strategy
- Multiple PSM modes (6, 7, 10, 11, 12, 13)
- Digit-only whitelist
- Spatial grouping of scattered tokens
- Smart selection based on length & position

## Requirements

```
numpy
opencv-python
pytesseract
matplotlib
pandas
scikit-learn
tqdm
```

## Installation

### Prerequisites

- Python 3.8 or higher
- Tesseract OCR

### 1. Install Tesseract OCR

**Windows:**
```powershell
# Download installer from: https://github.com/UB-Mannheim/tesseract/wiki
# Install to default location: C:\Program Files\Tesseract-OCR
# Add to PATH or set pytesseract path in code
```

**Linux:**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

### 2. Clone Repository

```bash
git clone https://github.com/jeelsidpara2811/billet-stamp-OCR
cd billet_stamp-main
```

### 3. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Process All Images

Place your billet images in the `images/` folder, then run:

```bash
cd src
python run_pipeline.py
```

Results will be saved to:
- `output/results.csv` - Extracted numbers
- `output/debug/` - Preprocessed images and debug logs

### Explore in Jupyter

```bash
cd src
jupyter notebook
```

Open notebooks:
- `01_explore_image.ipynb` - Dataset exploration
- `02_baseline_classical.ipynb` - OCR testing
 
## Troubleshooting

**Issue: "Tesseract not found"**
```python
# Add to src/ocr/ocr_utils.py (top of file):
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
```

**Issue: Low extraction accuracy**
- Check `output/debug/pre_*.png` to verify preprocessing quality
- Check `output/debug/*_debug.txt` to see detected number groups
- Adjust preprocessing parameters in `preprocessing/image_utils.py`



