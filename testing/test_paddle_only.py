from paddleocr import PaddleOCR

try:
    print("Initializing PaddleOCR with device='gpu'...")
    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="en",
        device='gpu'
    )
    print("PaddleOCR initialized successfully!")
except Exception as e:
    print(f"Error initializing PaddleOCR: {e}")
