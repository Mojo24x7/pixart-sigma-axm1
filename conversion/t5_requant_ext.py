import os, time
from onnxruntime.quantization import quantize_dynamic, QuantType
D = "/home/shankar/pixart-convert/t5_onnx"
os.system("rm -f %s/t5_enc_int8.onnx %s/t5_enc_int8_ext.onnx*" % (D, D))
t0 = time.time()
quantize_dynamic(D + "/t5_enc.onnx", D + "/t5_enc_int8_ext.onnx",
                 weight_type=QuantType.QInt8, use_external_data_format=True)
print("int8+ext done %.0fs" % (time.time() - t0), flush=True)
os.system("ls -la %s/t5_enc_int8_ext.onnx*" % D)
print("T5_INT8_EXT_DONE", flush=True)
