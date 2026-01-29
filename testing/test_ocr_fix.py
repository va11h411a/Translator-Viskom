from paddleocr import PaddleOCR
import cv2

ocr = PaddleOCR(
    use_textline_orientation=True,
    lang="en",
    device='gpu'
)

img = cv2.imread("sample\sample_fr.png")
result = ocr.predict(img, use_textline_orientation=True)

print(f"Result type: {type(result)}")
print(f"Result content: {result}")

for line in result:
    print(line)

