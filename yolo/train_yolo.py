from ultralytics import YOLO

def main():
    model = YOLO("yolov8m.pt")

    model.train(
    data="dataset/data.yaml",
    epochs=40,
    imgsz=640,
    batch=12,
    workers=6,
    cache=False,
    amp=True,
    device=0,
    name="text_detection_high_quality"
)


if __name__ == "__main__":
    main()
