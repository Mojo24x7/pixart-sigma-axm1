import onnx, numpy as np
from onnx import numpy_helper
ONNX = "/home/shankar/pixart-convert/dit_onnx/pixart_dit.onnx"
DIM = 1152
m = onnx.load(ONNX, load_external_data=False)
g = m.graph
fx = 0
for n in g.node:
    if n.op_type == "LayerNormalization":
        base = n.name.replace("/", "_").strip("_")
        if len(n.input) >= 2 and n.input[1] == "":
            s = numpy_helper.from_array(np.ones((DIM,), np.float32), name=base + "_scale_ones")
            g.initializer.append(s); n.input[1] = s.name; fx += 1
        if len(n.input) >= 3 and n.input[2] == "":
            b = numpy_helper.from_array(np.zeros((DIM,), np.float32), name=base + "_bias_zeros")
            g.initializer.append(b); n.input[2] = b.name
onnx.save(m, ONNX)
print("LN_FIXED nodes=%d" % fx, flush=True)
