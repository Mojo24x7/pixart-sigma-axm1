import os, tarfile, numpy as np, onnx
from onnx import helper, TensorProto
D = "/home/shankar/pixart-convert/d2s_test"; os.makedirs(D, exist_ok=True)
# tiny model: input (1,32,32,32) -> DepthToSpace(blocksize=2) -> (1,8,64,64)
inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 32, 32, 32])
out = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 64, 64])
node = helper.make_node("DepthToSpace", ["x"], ["y"], blocksize=2, mode="DCR")
g = helper.make_graph([node], "d2s", [inp], [out])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
onnx.save(m, D + "/d2s.onnx")
# tiny calib
s = {"x": np.random.randn(1, 32, 32, 32).astype(np.float32)}
np.save(D + "/sample_0.npy", s, allow_pickle=True)
with tarfile.open(D + "/d2s.tar", "w") as tf:
    tf.add(D + "/sample_0.npy", arcname="sample_0.npy")
cfg = '''{"model_type":"ONNX","npu_mode":"NPU3","quant":{"input_configs":[{"tensor_name":"DEFAULT","calibration_dataset":"/data/d2s_test/d2s.tar","calibration_size":1,"calibration_format":"NumpyObject"}],"calibration_method":"MinMax","layer_configs":[{"start_tensor_names":["DEFAULT"],"end_tensor_names":["DEFAULT"],"data_type":"U16"}]},"input_processors":[{"tensor_name":"DEFAULT","tensor_format":"AutoColorSpace","tensor_layout":"NCHW"}],"compiler":{"check":0}}'''
open(D + "/d2s_cfg.json", "w").write(cfg)
print("D2S_TEST_READY", flush=True)
