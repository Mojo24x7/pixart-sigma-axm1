import os, time, torch
from transformers import T5EncoderModel
from onnxruntime.quantization import quantize_dynamic, QuantType
M = "/home/shankar/models/PixArt-Sigma-512"
D = "/home/shankar/pixart-convert/t5_onnx"; os.makedirs(D, exist_ok=True)

class W(torch.nn.Module):
    def __init__(self, te): super().__init__(); self.te = te
    def forward(self, input_ids, attention_mask):
        return self.te(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

print("[t5] loading fp32 ...", flush=True); t0 = time.time()
te = T5EncoderModel.from_pretrained(M + "/text_encoder", torch_dtype=torch.float32).eval()
w = W(te).eval()
ids = torch.ones(1, 300, dtype=torch.long)
mask = torch.ones(1, 300, dtype=torch.long)
print("[t5] loaded %.0fs, exporting ONNX ..." % (time.time() - t0), flush=True); t0 = time.time()
torch.onnx.export(w, (ids, mask), D + "/t5_enc.onnx",
    input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
    opset_version=17, do_constant_folding=True)
print("[t5] onnx exported %.0fs" % (time.time() - t0), flush=True); t0 = time.time()
print("[t5] quantizing int8 ...", flush=True)
quantize_dynamic(D + "/t5_enc.onnx", D + "/t5_enc_int8.onnx", weight_type=QuantType.QInt8)
print("[t5] int8 done %.0fs" % (time.time() - t0), flush=True)
os.system("du -sh %s/t5_enc.onnx* %s/t5_enc_int8.onnx* 2>/dev/null" % (D, D))
print("T5_INT8_ONNX_DONE", flush=True)
