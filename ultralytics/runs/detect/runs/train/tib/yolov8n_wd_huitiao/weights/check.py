import onnx
m = onnx.load("best.onnx")
print("opset:", m.opset_import[0].version)
print("inputs:")
for i in m.graph.input:
    print(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim])
print("outputs:")
for o in m.graph.output:
    print(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim])