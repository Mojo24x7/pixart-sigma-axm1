import onnx
from onnx import helper, TensorProto
IN = "/home/shankar/pixart-convert/dit_onnx/pixart_dit_ax.onnx"
OUT = "/home/shankar/pixart-convert/dit_onnx/pixart_dit_ax2.onnx"
m = onnx.load(IN, load_external_data=False)
g = m.graph
tp = [n for n in g.node if n.name == "/m/Einsum_asT"][0]
T_IN = tp.input[0]                                  # /m/Reshape_1_output_0 (1,32,32,2,2,8)
rshp = [n for n in g.node if T_IN in n.output][0]   # producer of T_IN (the reshape to 6D)
PROJ = rshp.input[0]                                # 3D proj_out output (1,1024,32)
tp_out = tp.output[0]
final = [n for n in g.node if tp_out in n.input]    # final reshape -> noise_pred
print("transpose=%s  T_IN=%s  6D_reshape=%s  PROJ=%s  final=%s" % (
    tp.name, T_IN, rshp.name, PROJ, [f.name for f in final]), flush=True)
for n in [tp, rshp] + final:
    if n in g.node:
        g.node.remove(n)
del g.output[:]
g.output.extend([helper.make_tensor_value_info(PROJ, TensorProto.FLOAT, [1, 1024, 32])])
onnx.save(m, OUT)
print("SAVED %s  new_output=%s (1,1024,32)  Einsum/Transpose remaining=%d" % (
    OUT, PROJ, sum(1 for n in g.node if n.op_type in ("Einsum",) or n.name == "/m/Einsum_asT")), flush=True)
