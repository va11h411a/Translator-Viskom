import cv2
import json
import os
import pytesseract

# -------------------------------------------------------------------------
# SETUP: TESSERACT PATH
# -------------------------------------------------------------------------
# Try to find tesseract.exe in common locations
potential_paths = [
    r'C:\Program Files\Tesseract-OCR\tesseract.exe',
    r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
    os.getenv('TESSERACT_CMD') # User can set env var
]

tess_found = False
for p in potential_paths:
    if p and os.path.exists(p):
        pytesseract.pytesseract.tesseract_cmd = p
        tess_found = True
        print(f"Using Tesseract at: {p}")
        break

if not tess_found:
    print("Warning: Tesseract exe not found in common paths. Relying on PATH or manual config.")

# -------------------------------------------------------------------------
# LOAD CROP & PREPROCESS
# -------------------------------------------------------------------------
crop_path = "shared/crop.jpg"
if not os.path.exists(crop_path):
    print(f"No crop found at {crop_path}. Exiting.")
    with open("shared/ocr.json", "w", encoding="utf-8") as f:
        json.dump([], f)
    exit(0)

big_crop = cv2.imread(crop_path)
if big_crop is None:
    print("Failed to load crop image.")
    exit(0)

# Preprocessing (Strategy: Resize -> Gray -> Blur -> Threshold)
# Resize 2x for better small text recognition
big_crop = cv2.resize(big_crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
gray = cv2.cvtColor(big_crop, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
th = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    5
)

# -------------------------------------------------------------------------
# OCR EXECUTION (TESSERACT)
# -------------------------------------------------------------------------
lines = []
try:
    # --psm 6: Assume a single uniform block of text.
    # --oem 3: Default OCR Engine Mode.
    final_text = pytesseract.image_to_string(th, config='--psm 6 --oem 3 lang=eng')
    final_text = final_text.strip()
    
    # Simple cleanup
    final_text = " ".join(final_text.split())

    if final_text:
        lines.append({
            "box": [0,0,0,0], # Dummy box (Tesseract block mode doesn't give per-word boxes easily here)
            "text": final_text
        })
        
except Exception as e:
    print(f"Tesseract Error: {e}")

# -------------------------------------------------------------------------
# SAVE RESULT
# -------------------------------------------------------------------------
with open("shared/ocr.json", "w", encoding="utf-8") as f:
    json.dump(lines, f, indent=2)

print(f"OCR finished. Found: {len(lines)} block(s)")
