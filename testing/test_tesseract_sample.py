import cv2
import pytesseract
import os

# Setup Tesseract Path
possible_paths = [
    r'C:\Program Files\Tesseract-OCR\tesseract.exe',
    r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
    os.getenv('TESSERACT_CMD')
]
for p in possible_paths:
    if p and os.path.exists(p):
        pytesseract.pytesseract.tesseract_cmd = p
        print(f"Using Tesseract: {p}")
        break

# Image Path
img_path = "sample/sample_fr.png" 
if not os.path.exists(img_path):
    # Try finding it in current dir or adjust if needed
    if os.path.exists(f"../{img_path}"):
        img_path = f"../{img_path}"
    else:
        print(f"Error: {img_path} not found.")
        # Create a dummy image for testing if missing, or just exit?
        # Better to just exit and let user know.
        exit(1)

print(f"Loading {img_path}...")
img = cv2.imread(img_path)

if img is None:
    print("Failed to load image.")
    exit(1)

# Preprocessing (Same as ocr_only.py)
print("Preprocessing...")
img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
th = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    5
)

# Run OCR
print("Running Tesseract OCR...")
try:
    text = pytesseract.image_to_string(th, config='--psm 6 --oem 3 lang=eng')
    print("-" * 30)
    print("OCR RESULT:")
    print("-" * 30)
    print(text.strip())
    print("-" * 30)
except Exception as e:
    print(f"Error: {e}")
