from rknn.api import RKNN

import onnx
import onnxruntime
print("onnx:", onnx.__version__)
print("has onnx.mapping:", hasattr(onnx, "mapping"))
print("onnxruntime:", onnxruntime.__version__)
print('RKNN OK')