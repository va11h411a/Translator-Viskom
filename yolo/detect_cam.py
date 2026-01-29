import cv2
import json
from ultralytics import YOLO
import os

model = YOLO("yolo/runs/detect/text_detection_high_quality2/weights/best.pt")


os.makedirs("shared", exist_ok=True)


# Load shared frame
frame_path = "shared/frame.jpg"
if not os.path.exists(frame_path):
    print(f"Error: {frame_path} not found")
    exit(1)


frame = cv2.imread(frame_path)
h, w = frame.shape[:2]
results = model(frame, conf=0.4)



# Collect all boxes
all_boxes = []
boxes_data = []
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        all_boxes.append([x1, y1, x2, y2])
        boxes_data.append([x1, y1, x2, y2])

# Save boxes (metadata still useful)
with open("shared/boxes.json", "w") as f:
    json.dump(boxes_data, f)

# Crop logic (Strategy 3 moved here)
if all_boxes:
    xs = [b[0] for b in all_boxes]
    ys = [b[1] for b in all_boxes]
    xe = [b[2] for b in all_boxes]
    ye = [b[3] for b in all_boxes]

    pad = 20
    min_x = max(0, min(xs) - pad)
    min_y = max(0, min(ys) - pad)
    max_x = min(w, max(xe) + pad)
    max_y = min(h, max(ye) + pad)

    crop_img = frame[min_y:max_y, min_x:max_x]
    
    if crop_img.size > 0:
        cv2.imwrite("shared/crop.jpg", crop_img)
        print(f"Saved shared/crop.jpg ({min_x},{min_y} to {max_x},{max_y})")
    else:
        print("Error: Crop empty")
else:
    print("No text detected. No crop saved.")

print(f"Detection done. Found {len(boxes_data)} boxes.")
