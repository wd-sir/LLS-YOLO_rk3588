from rknn.api import RKNN

ONNX_MODEL = "/root/autodl-tmp/ultralytics/runs/detect/runs/train/tib/yolov8n_wd_huitiao/weights/best_no_sequence.onnx"
DATASET = "/root/autodl-tmp/quant_dataset.txt"
OUT_RKNN = "/root/autodl-tmp/ultralytics/runs/detect/runs/train/tib/yolov8n_wd_huitiao/weights/best.rknn"
TARGET = "rk3588"

rknn = RKNN(verbose=False)

ret = rknn.config(
    mean_values=[[0, 0, 0]],
    std_values=[[255, 255, 255]],
    target_platform=TARGET,
)
if ret != 0:
    rknn.release()
    raise RuntimeError("config failed")

ret = rknn.load_onnx(model=ONNX_MODEL)
if ret != 0:
    rknn.release()
    raise RuntimeError("load_onnx failed")

ret = rknn.build(do_quantization=True, dataset=DATASET)
if ret != 0:
    rknn.release()
    raise RuntimeError("build failed")

ret = rknn.export_rknn(OUT_RKNN)
if ret != 0:
    rknn.release()
    raise RuntimeError("export_rknn failed")

rknn.release()
print("saved:", OUT_RKNN)
