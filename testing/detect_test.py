from ultralytics import YOLO
import cv2

model = YOLO("yolo/runs/detect/text_detection_high_quality2/weights/best.pt")

cap = cv2.VideoCapture(0)  # 0 = webcam

if not cap.isOpened():
    raise RuntimeError("Tidak bisa membuka kamera")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO inference
    results = model(
        frame,
        conf=0.3,
        iou=0.5,
        device=0,
        verbose=False
    )

    # Draw bounding boxes
    annotated = results[0].plot()

    cv2.imshow("Text Detection (YOLO)", annotated)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()