import sys
import cv2
import json
import subprocess
import os
import time
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QLabel, QPushButton, QTextEdit, QProgressBar, QHBoxLayout)

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QImage, QPixmap, QFont
from ultralytics import YOLO

# Data/Paths
SHARED_DIR = "shared"
FRAME_PATH = f"{SHARED_DIR}/frame.jpg"
BOX_PATH = f"{SHARED_DIR}/boxes.json"
OCR_PATH = f"{SHARED_DIR}/ocr.json"
RESULT_PATH = f"{SHARED_DIR}/result.json"

# Environment Paths
ENV_YOLO = ".venv/Scripts/python.exe"
ENV_PADDLE = ".env_ocr/Scripts/python.exe"
ENV_NLLB = ".env_nllb/Scripts/python.exe"

YOLO_SCRIPT = "yolo/detect_cam.py"
OCR_SCRIPT = "ocr/ocr_only.py"
TRANS_SCRIPT = "translate/translate_only.py"
YOLO_MODEL_PATH = "yolo/runs/detect/text_detection_high_quality2/weights/best.pt"

# Custom Stylesheet
DARK_THEME = """
QMainWindow {
    background-color: #1e1e1e;
}
QLabel {
    color: #ffffff;
    font-family: 'Segoe UI', sans-serif;
}
QPushButton {
    background-color: #0d6efd;
    color: white;
    border-radius: 8px;
    padding: 10px 20px;
    font-size: 16px;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #0b5ed7;
}
QPushButton:disabled {
    background-color: #444;
    color: #888;
}
QTextEdit {
    background-color: #2d2d2d;
    color: #e0e0e0;
    border: 1px solid #444;
    border-radius: 6px;
    padding: 8px;
    font-size: 14px;
}
QProgressBar {
    border: 2px solid #444;
    border-radius: 5px;
    text-align: center;
    background-color: #2d2d2d;
    color: white;
}
QProgressBar::chunk {
    background-color: #0d6efd;
    width: 20px;
}
"""

class ProcessingThread(QThread):
    progress_update = pyqtSignal(str, int)
    finished_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def run(self):
        try:
            # Step 1: YOLO
            self.progress_update.emit("Running Object Detection...", 20)
            res = subprocess.run([ENV_YOLO, YOLO_SCRIPT], capture_output=True, text=True)
            if res.returncode != 0:
                raise Exception(f"YOLO Error: {res.stderr}")

            # Step 2: OCR
            self.progress_update.emit("Running Text Recognition...", 50)
            res = subprocess.run([ENV_PADDLE, OCR_SCRIPT], capture_output=True, text=True)
            if res.returncode != 0:
                raise Exception(f"OCR Error: {res.stderr}")

            # Step 3: Translate
            self.progress_update.emit("Translating Text...", 80)
            res = subprocess.run([ENV_NLLB, TRANS_SCRIPT], capture_output=True, text=True)
            if res.returncode != 0:
                raise Exception(f"Translate Error: {res.stderr}")
            
            # Read Result
            if os.path.exists(RESULT_PATH):
                with open(RESULT_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    # Data is now a list of dicts with 'translated' key
                    if isinstance(data, list):
                        translated_texts = [item.get("translated", "") for item in data]
                        final_text = " ".join(translated_texts)
                    else:
                         final_text = "Error: Invalid JSON format"

                self.progress_update.emit("Done!", 100)
                self.finished_signal.emit(final_text)
            else:
                raise Exception("Translation output file not found.")

        except Exception as e:
            self.error_signal.emit(str(e))

class CameraThread(QThread):
    frame_captured = pyqtSignal(QImage)
    
    def __init__(self):
        super().__init__()
        self.running = True
        self.model = None

    def run(self):
        # Load model for live visualization
        try:
            self.model = YOLO(YOLO_MODEL_PATH)
        except Exception as e:
            print(f"Warning: Could not load YOLO model for live preview: {e}")

        cap = cv2.VideoCapture(0)
        while self.running:
            ret, frame = cap.read()
            if ret:
                # Live Inference (Optional: Skip frames if slow)
                if self.model:
                    results = self.model.predict(frame, conf=0.4, verbose=False)
                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            # Draw box
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            # Draw label (Optional, just 'Text')
                            cv2.putText(frame, "Text", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Convert to RGB for Qt
                rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                self.frame_captured.emit(qt_image)
            time.sleep(0.03) # ~30 FPS
        cap.release()

    def stop(self):
        self.running = False
        self.wait()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Realtime Translator")
        self.setGeometry(100, 100, 800, 700)
        self.setStyleSheet(DARK_THEME)

        self.last_frame = None

        # Layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setSpacing(15)

        # Header
        header = QLabel("AI Translator")
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        layout.addWidget(header)

        # Camera Feed
        self.video_label = QLabel("Camera Feed Loading...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background-color: black; border-radius: 8px; border: 2px solid #555;")
        
        feed_layout = QHBoxLayout()
        feed_layout.addStretch()
        feed_layout.addWidget(self.video_label)
        feed_layout.addStretch()
        layout.addLayout(feed_layout)

        # Controls
        self.capture_btn = QPushButton("Capture & Translate (C)")
        self.capture_btn.setShortcut("c")
        self.capture_btn.clicked.connect(self.start_processing)
        layout.addWidget(self.capture_btn)

        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Result Display
        layout.addWidget(QLabel("Translation Result:"))
        self.result_area = QTextEdit()
        self.result_area.setReadOnly(True)
        self.result_area.setPlaceholderText("Translation will appear here...")
        self.result_area.setMaximumHeight(100)
        layout.addWidget(self.result_area)

        layout.addStretch()

        # Threads
        self.camera_thread = CameraThread()
        self.camera_thread.frame_captured.connect(self.update_feed)
        self.camera_thread.start()

        self.pipeline_thread = ProcessingThread()
        self.pipeline_thread.progress_update.connect(self.update_progress)
        self.pipeline_thread.finished_signal.connect(self.show_result)
        self.pipeline_thread.error_signal.connect(self.show_error)

    def update_feed(self, image):
        self.last_frame = image
        self.video_label.setPixmap(QPixmap.fromImage(image).scaled(
            self.video_label.width(), self.video_label.height(), 
            Qt.AspectRatioMode.KeepAspectRatio
        ))



    def start_processing(self):
        if self.last_frame:
            # Clean up old files
            msg_paths = [FRAME_PATH, BOX_PATH, OCR_PATH, RESULT_PATH, "shared/crop.jpg"]
            for path in msg_paths:
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass

            # Save frame
            os.makedirs(SHARED_DIR, exist_ok=True)
            self.last_frame.save(FRAME_PATH) # QImage save
            
            # UI State
            self.capture_btn.setEnabled(False)
            self.capture_btn.setText("Processing...")
            self.progress_bar.setVisible(True)
            self.progress_bar.setValue(0)
            self.result_area.clear()
            
            # Start Pipeline (Pause camera? Optional. Let's keep it running for "AR" feel or pause to show captured. 
            # User said "monitor display a generic process", imply blocking UI or overlay.)
            self.pipeline_thread.start()

    def update_progress(self, msg, val):
        self.progress_bar.setValue(val)
        self.result_area.setPlaceholderText(msg)

    def show_result(self, text):
        self.result_area.setText(text)
        self.reset_ui()

    def show_error(self, err):
        self.result_area.setText(f"Error: {err}")
        self.reset_ui()

    def reset_ui(self):
        self.capture_btn.setEnabled(True)
        self.capture_btn.setText("Capture & Translate (C)")
        self.progress_bar.setVisible(False)

    def closeEvent(self, event):
        self.camera_thread.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
