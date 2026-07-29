import onnx, numpy as np
from onnx import helper, numpy_helper, TensorProto
IN = "/home/shankar/pixart-convert/dit_onnx/pixart_dit_ax2.onnx"   # output = /m/proj_out/Add_output_0 (1,1024,32)
OUT = "/home/shankar/pixart-convert/dit_onnx/pixart_dit_ax3.onnx"
m = onnx.load(IN, load_external_data=False)
g = m.graph
PROJ = g.output[0].name  # /m/proj_out/Add_output_0  (1,1024,32) = [n, h*w=1024, p*q*c=32]
# 1) reshape (1,1024,32) -> (1,32,32,32) [n,h,w,(pqc)]
sh1 = numpy_helper.from_array(np.array([1, 32, 32, 32], np.int64), name="unpatch_shape1")
g.initializer.append(sh1)
r1 = helper.make_node("Reshape", [PROJ, "unpatch_shape1"], ["unpatch_r1"], name="unpatch_reshape1")
# 2) transpose (0,3,1,2) -> (1,(pqc)=32, h=32, w=32)
t1 = helper.make_node("Transpose", ["unpatch_r1"], ["unpatch_t1"], name="unpatch_transpose", perm=[0, 3, 1, 2])
# 3) DepthToSpace blocksize=2 DCR -> (1,8,64,64) [n,c,h*p,w*q]
d2s = helper.make_node("DepthToSpace", ["unpatch_t1"], ["noise_pred"], name="unpatch_d2s", blocksize=2, mode="DCR")
g.node.extend([r1, t1, d2s])
del g.output[:]
g.output.extend([helper.make_tensor_value_info("noise_pred", TensorProto.FLOAT, [1, 8, 64, 64])])
onnx.save(m, OUT)
print("SAVED %s  ops added: reshape+transpose+DepthToSpace  output=noise_pred(1,8,64,64)" % OUT, flush=True)
print("Einsum=%d Transpose6D=%d DepthToSpace=%d" % (
    sum(1 for n in g.node if n.op_type == "Einsum"),
    sum(1 for n in g.node if n.op_type == "Transpose" and len(n.attribute) and list(n.attribute[0].ints) == [0,5,1,3,2,4]),
    sum(1 for n in g.node if n.op_type == "DepthToSpace")), flush=True)
