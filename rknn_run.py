'''
注：此脚本在3588上运行
'''
import cv2
import numpy as np
from rknnlite.api import RKNNLite

RKNN_MODEL = "/root/best.rknn"
IMG_PATH = "/root/test.jpg"

rknn = RKNNLite(verbose=True)

print("--> Load RKNN model")
ret = rknn.load_rknn(RKNN_MODEL)
if ret != 0:
    raise RuntimeError("load_rknn failed")

print("--> Init runtime")
ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
if ret != 0:
    raise RuntimeError("init_runtime failed")

img = cv2.imread(IMG_PATH)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (640, 640))

# RKNN 常用输入格式是 NHWC: [1, 640, 640, 3]
input_data = np.expand_dims(img, axis=0)

print("--> Inference")
outputs = rknn.inference(inputs=[input_data])

print("outputs count:", len(outputs))
for i, out in enumerate(outputs):
    print(i, out.shape, out.dtype)
    print(out.reshape(-1)[:20])

rknn.release()