# ======================================
#  导出模型
# ======================================
from ultralytics import YOLO

model = YOLO("/root/autodl-tmp/ultralytics/runs/detect/runs/train/tib/yolov8n_wd_huitiao/weights/best.pt")

path = model.export(
    format="onnx",
    imgsz=640,
    opset=12,
    simplify=True,
    dynamic=False,
    half=False,
    int8=False,
    batch=1,
)