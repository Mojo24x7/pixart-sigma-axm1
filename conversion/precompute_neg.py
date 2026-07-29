import numpy as np, onnxruntime as ort
from transformers import AutoTokenizer
B = "/home/rock/pixart-ax"
NEG = "blurry, out of focus, low quality, jpeg artifacts, deformed, disfigured, extra limbs, watermark, text, signature, oversaturated, cartoon, anime, painting, drawing, illustration, 3d render, cgi, plastic skin, waxy"
so = ort.SessionOptions(); so.intra_op_num_threads = 8
t5 = ort.InferenceSession(B + "/t5/t5_enc_int8_ext.onnx", so, providers=["CPUExecutionProvider"])
tok = AutoTokenizer.from_pretrained(B + "/t5/tokenizer")
t = tok(NEG, max_length=300, padding="max_length", truncation=True, return_tensors="np")
ids = t["input_ids"].astype(np.int64); m = t["attention_mask"].astype(np.int64)
h = t5.run(None, {"input_ids": ids, "attention_mask": m})[0].astype(np.float32)
np.save(B + "/neg_emb.npy", h); np.save(B + "/neg_mask.npy", m.astype(np.int32))
print("NEG_PRECOMPUTED", h.shape, m.shape, flush=True)
