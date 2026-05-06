from ultralytics import YOLO
import os

MODEL_PATH = "models/Yolo_nano_weights.pt"
ONNX_PATH = "models/fight_detector.onnx"
IMG_SIZE = 320

assert os.path.exists(MODEL_PATH), "Model file not found!"

model = YOLO(MODEL_PATH)

model.export(
    format="onnx",
    imgsz=IMG_SIZE,
    dynamic=False,   # VERY IMPORTANT
    simplify=True
)

print("[OK] ONNX export completed")
