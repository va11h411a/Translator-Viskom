import paddle
from paddleocr import PaddleOCR
import torch

print(f"Paddle version: {paddle.__version__}")
print(f"Torch version: {torch.__version__}")

try:
    print("Initializing PaddleOCR with device='gpu'...")
    ocr = PaddleOCR(use_angle_cls=True, lang="en", device='gpu')
    print("PaddleOCR initialized successfully!")
except Exception as e:
    print(f"Error initializing PaddleOCR: {e}")
