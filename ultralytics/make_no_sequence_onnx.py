import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SRC = Path("/root/autodl-tmp/ultralytics/runs/detect/runs/train/tib/yolov8n_wd_huitiao/weights/best.onnx")
DST = Path("/root/autodl-tmp/ultralytics/runs/detect/runs/train/tib/yolov8n_wd_huitiao/weights/best_no_sequence.onnx")


def scalar_int(name, initializers, constants):
    if name in initializers:
        return int(np.asarray(initializers[name]).reshape(()))
    if name in constants:
        return int(np.asarray(constants[name]).reshape(()))
    raise KeyError(f"cannot resolve scalar constant: {name}")


model = onnx.load(SRC)
graph = model.graph

initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
constants = {}
for node in graph.node:
    if node.op_type != "Constant":
        continue
    for attr in node.attribute:
        if attr.name == "value":
            constants[node.output[0]] = numpy_helper.to_array(attr.t)

split_sources = {}
for node in graph.node:
    if node.op_type != "SplitToSequence":
        continue

    axis = 0
    for attr in node.attribute:
        if attr.name == "axis":
            axis = int(attr.i)

    if axis != 1:
        raise RuntimeError(f"{node.name}: only channel-axis SplitToSequence is expected, got axis={axis}")

    sequence_output = node.output[0]
    tensor_input = node.input[0]
    split_sources[sequence_output] = tensor_input

new_nodes = []
new_initializers = []
removed_split_to_sequence = 0
replaced_sequence_at = 0

for node in graph.node:
    if node.op_type == "SplitToSequence" and node.output[0] in split_sources:
        removed_split_to_sequence += 1
        continue

    if node.op_type == "SequenceAt" and node.input[0] in split_sources:
        source_tensor = split_sources[node.input[0]]
        index = scalar_int(node.input[1], initializers, constants)
        prefix = node.output[0].replace("/", "_").replace(":", "_")

        starts_name = prefix + "_slice_starts"
        ends_name = prefix + "_slice_ends"
        axes_name = prefix + "_slice_axes"
        steps_name = prefix + "_slice_steps"

        new_initializers.extend(
            [
                numpy_helper.from_array(np.array([index], dtype=np.int64), starts_name),
                numpy_helper.from_array(np.array([index + 1], dtype=np.int64), ends_name),
                numpy_helper.from_array(np.array([1], dtype=np.int64), axes_name),
                numpy_helper.from_array(np.array([1], dtype=np.int64), steps_name),
            ]
        )

        new_nodes.append(
            helper.make_node(
                "Slice",
                [source_tensor, starts_name, ends_name, axes_name, steps_name],
                list(node.output),
                name=node.name + "_as_Slice",
            )
        )
        replaced_sequence_at += 1
        continue

    new_nodes.append(copy.deepcopy(node))

del graph.node[:]
graph.node.extend(new_nodes)
graph.initializer.extend(new_initializers)

sequence_outputs = set(split_sources)
kept_value_info = [value_info for value_info in graph.value_info if value_info.name not in sequence_outputs]
del graph.value_info[:]
graph.value_info.extend(kept_value_info)

for value_info in graph.value_info:
    if "SequenceAt" not in value_info.name:
        continue
    tensor_type = value_info.type.tensor_type
    if tensor_type.elem_type == 0:
        tensor_type.elem_type = TensorProto.FLOAT
    if len(tensor_type.shape.dim) >= 2:
        tensor_type.shape.dim[1].dim_value = 1
        tensor_type.shape.dim[1].ClearField("dim_param")

onnx.checker.check_model(model)
onnx.save(model, DST)

print(f"source: {SRC}")
print(f"saved: {DST}")
print(f"removed SplitToSequence: {removed_split_to_sequence}")
print(f"replaced SequenceAt with Slice: {replaced_sequence_at}")
