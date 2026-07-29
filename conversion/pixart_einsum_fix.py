import onnx
from onnx import helper
IN = "/home/shankar/pixart-convert/dit_onnx/pixart_dit.onnx"
OUT = "/home/shankar/pixart-convert/dit_onnx/pixart_dit_ax.onnx"
m = onnx.load(IN, load_external_data=False)
g = m.graph
PERM = [0, 5, 1, 3, 2, 4]  # nhwpqc->nchpwq
fixed = 0
for i, n in enumerate(list(g.node)):
    if n.op_type == "Einsum":
        eq = [a.s.decode() for a in n.attribute if a.name == "equation"][0]
        assert eq == "nhwpqc->nchpwq", eq
        t = helper.make_node("Transpose", inputs=[n.input[0]], outputs=[n.output[0]],
                             name=n.name + "_asT", perm=PERM)
        g.node.remove(n); g.node.insert(i, t); fixed += 1
onnx.save(m, OUT)
print("EINSUM_TO_TRANSPOSE fixed=%d saved=%s" % (fixed, OUT), flush=True)
# verify
m2 = onnx.load(OUT, load_external_data=False)
print("Einsum remaining:", sum(1 for n in m2.graph.node if n.op_type == "Einsum"), flush=True)
