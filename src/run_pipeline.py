"""
Main OCR pipeline for extracting charge IDs from stamped metal billets.

Extracts:
- charge_id: 6-digit number
- secondary_charge: 4-digit number
"""

import re
import statistics
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from preprocessing.image_utils import read_image, preprocess_for_ocr, save_image
from ocr.ocr_utils import ocr_data
from config import IMAGES_DIR, OUTPUT_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def _numeric_tokens_from_data(data):
    """Extract numeric tokens with bounding boxes from OCR output."""
    tokens = []
    n = len(data.get("text", []))
    
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt or not re.fullmatch(r"\d+", txt):
            continue
        
        try:
            conf = int(float(str(data["conf"][i])))
        except Exception:
            conf = -1
        
        tokens.append({
            "text": txt,
            "conf": conf,
            "left": int(data.get("left", [0])[i]),
            "top": int(data.get("top", [0])[i]),
            "width": int(data.get("width", [0])[i]),
            "height": int(data.get("height", [0])[i]),
        })
    
    return tokens


def _group_tokens_into_numbers(tokens):
    """
    Group scattered digit tokens into complete numbers.
    
    Strategy:
    1. Sort tokens by position
    2. Cluster into rows by vertical proximity
    3. Within rows, join tokens with small horizontal gaps
    
    Returns list of number groups with text, confidence, position info.
    """
    if not tokens:
        return []
    
    tokens.sort(key=lambda t: (t["top"], t["left"]))
    h_med = statistics.median([max(1, t["height"]) for t in tokens])
    
    # Cluster into rows
    rows = []
    row = []
    last_y = None
    
    for t in tokens:
        cy = t["top"] + t["height"] / 2
        if last_y is None or abs(cy - last_y) <= 0.6 * h_med:
            row.append(t)
            last_y = cy if last_y is None else (0.7 * last_y + 0.3 * cy)
        else:
            rows.append(sorted(row, key=lambda x: x["left"]))
            row = [t]
            last_y = cy
    
    if row:
        rows.append(sorted(row, key=lambda x: x["left"]))
    
    # Group tokens within each row by horizontal gap
    number_groups = []
    gap_thr = max(int(0.5 * h_med), 8)
    
    for idx, r in enumerate(rows):
        if not r:
            continue
        
        curr = [r[0]]
        
        for t in r[1:]:
            prev = curr[-1]
            gap = t["left"] - (prev["left"] + prev["width"])
            
            if gap <= gap_thr:
                curr.append(t)
            else:
                # Save current group
                txt = "".join(x["text"] for x in curr)
                if len(txt) >= 3:
                    number_groups.append({
                        "text": txt,
                        "avg_conf": sum(x.get("conf", 0) for x in curr) / len(curr),
                        "row_idx": idx,
                        "y_center": sum(x["top"] + x["height"] / 2 for x in curr) / len(curr),
                        "x_min": min(x["left"] for x in curr),
                        "x_max": max(x["left"] + x["width"] for x in curr),
                    })
                curr = [t]
        
        # Save last group
        if curr:
            txt = "".join(x["text"] for x in curr)
            if len(txt) >= 3:
                number_groups.append({
                    "text": txt,
                    "avg_conf": sum(x.get("conf", 0) for x in curr) / len(curr),
                    "row_idx": idx,
                    "y_center": sum(x["top"] + x["height"] / 2 for x in curr) / len(curr),
                    "x_min": min(x["left"] for x in curr),
                    "x_max": max(x["left"] + x["width"] for x in curr),
                })
    
    return number_groups


def _pick_charge_and_secondary(number_groups, raw_texts):
    """
    Select best 6-digit charge_id and 4-digit secondary_charge.
    
    Prefers exact-length matches, allows same row if horizontally separated.
    Falls back to substring extraction and raw text parsing.
    """
    six = []
    four = []
    
    if number_groups:
        six = [g for g in number_groups if len(g["text"]) == 6]
        four = [g for g in number_groups if len(g["text"]) == 4]
        
        if six and four:
            six.sort(key=lambda g: (g["row_idx"], -g["avg_conf"]))
            four.sort(key=lambda g: (g["row_idx"], -g["avg_conf"]))
            
            s = six[0]
            
            # Prefer 4-digit from different row or horizontally separated
            other_four = [
                f for f in four
                if f["row_idx"] != s["row_idx"]
                or (f["x_min"] > s["x_max"] + 20 or f["x_max"] < s["x_min"] - 20)
            ]
            
            if other_four:
                other_four.sort(key=lambda f: (abs(f["row_idx"] - s["row_idx"]), -f["avg_conf"]))
                return s["text"], other_four[0]["text"]
            
            return s["text"], four[0]["text"]
    
    # Fallback: extract from longer strings
    if not six:
        for g in sorted(number_groups, key=lambda x: -x["avg_conf"]):
            match = re.search(r"\d{6}", g["text"])
            if match:
                six = [{"text": match.group(), "avg_conf": g["avg_conf"],
                       "row_idx": g["row_idx"], "x_min": g["x_min"], "x_max": g["x_max"]}]
                break
    
    if not four:
        for g in sorted(number_groups, key=lambda x: -x["avg_conf"]):
            match = re.search(r"\d{4}", g["text"])
            if match and not (six and match.group() in six[0]["text"]):
                four = [{"text": match.group(), "avg_conf": g["avg_conf"],
                        "row_idx": g["row_idx"], "x_min": g["x_min"], "x_max": g["x_max"]}]
                break
    
    if six and four:
        return six[0]["text"], four[0]["text"]
    if six:
        return six[0]["text"], None
    if four:
        return None, four[0]["text"]
    
    # Final fallback: parse raw text
    for rt in raw_texts:
        joined = "".join(ch for ch in rt if ch.isdigit())
        s_match = re.search(r"\d{6}", joined)
        f_match = re.search(r"\d{4}", joined)
        if s_match or f_match:
            sval = s_match.group() if s_match else None
            fval = f_match.group() if (f_match and (not sval or f_match.group() not in sval)) else None
            return sval, fval
    
    return None, None


class OCRPipeline:
    """Pipeline for processing billet stamp images and extracting numbers."""
    
    def __init__(self, images_dir):
        self.images_dir = Path(images_dir)
        self.output_dir = Path(OUTPUT_DIR)
        (self.output_dir / "debug").mkdir(parents=True, exist_ok=True)
        
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
    
    def process_single(self, img_path: Path):
        """
        Process single image: preprocess → OCR → group → select.
        
        Returns (charge_id, secondary_charge) tuple.
        """
        logging.info(f"Processing {img_path.name}")
        
        img = read_image(img_path)
        pre = preprocess_for_ocr(img)
        save_image(pre, self.output_dir / "debug" / f"pre_{img_path.name}")
        
        raw_texts = []
        tokens = []
        
        # Try multiple PSM modes to maximize detection
        for psm in (6, 7, 10, 11, 12, 13):
            try:
                data = ocr_data(pre, psm=psm, whitelist="0123456789")
                raw = " ".join([t for t in data.get("text", []) if t and t.strip()])
                raw_texts.append(raw)
                tokens.extend(_numeric_tokens_from_data(data))
            except Exception as e:
                logging.debug(f"psm={psm} failed: {e}")
        
        number_groups = _group_tokens_into_numbers(tokens)
        charge_id, secondary = _pick_charge_and_secondary(number_groups, raw_texts)
        
        # Save debug info
        dbg = self.output_dir / "debug" / f"{img_path.stem}_debug.txt"
        with open(dbg, "w", encoding="utf-8") as f:
            f.write("raw_texts:\n")
            for rt in raw_texts:
                f.write(rt + "\n\n")
            
            f.write("number_groups (text,len,avg_conf,row,x_range):\n")
            for g in number_groups:
                f.write(f"{g['text']} (len={len(g['text'])}, conf={g['avg_conf']:.1f}, "
                       f"row={g['row_idx']}, x={g['x_min']}-{g['x_max']})\n")
            
            f.write(f"\nselected: charge_id={charge_id}, secondary_charge={secondary}\n")
        
        return charge_id, secondary
    
    def run(self):
        """Process all images and return DataFrame with results."""
        files = sorted(
            list(self.images_dir.glob("*.png")) + list(self.images_dir.glob("*.jpg"))
        )
        
        rows = []
        for p in tqdm(files, desc="Processing images"):
            cid, sc = self.process_single(p)
            rows.append({"image_name": p.name, "charge_id": cid, "secondary_charge": sc})
        
        return pd.DataFrame(rows)


if __name__ == "__main__":
    pipeline = OCRPipeline(IMAGES_DIR)
    df = pipeline.run()
    
    out = Path(OUTPUT_DIR) / "results.csv"
    df.to_csv(out, index=False)
    
    print(f"\nResults saved to {out}")
    print("\nPreview:")
    print(df.to_string())
    
    print(f"\nStatistics:")
    print(f"Total: {len(df)}")
    print(f"Charge IDs: {df['charge_id'].notna().sum()} ({df['charge_id'].notna().sum()/len(df)*100:.1f}%)")
    print(f"Secondary: {df['secondary_charge'].notna().sum()} ({df['secondary_charge'].notna().sum()/len(df)*100:.1f}%)")