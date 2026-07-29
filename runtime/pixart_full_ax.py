import time, numpy as np, torch, onnxruntime as ort
from axengine import InferenceSession
from transformers import AutoTokenizer
from diffusers import DPMSolverMultistepScheduler
B = "/home/rock/pixart-ax"
STEPS, CFG, SEED, SCALE = 20, 4.5, 1234, 0.13025
PROMPT = "a golden retriever puppy sitting in a field of sunflowers, bright sunny day, photorealistic, sharp focus, bokeh, 85mm"
NEG = "cartoon, illustration, painting, drawing, blurry, deformed, low quality, watermark, text"

# --- int8 T5 (ORT, 8 threads) ---
so = ort.SessionOptions(); so.intra_op_num_threads = 8
t5 = ort.InferenceSession(B + "/t5/t5_enc_int8_ext.onnx", so, providers=["CPUExecutionProvider"])
tok = AutoTokenizer.from_pretrained(B + "/t5/tokenizer")
def enc(text):
    t = tok(text, max_length=300, padding="max_length", truncation=True, return_tensors="np")
    ids = t["input_ids"].astype(np.int64); m = t["attention_mask"].astype(np.int64)
    h = t5.run(None, {"input_ids": ids, "attention_mask": m})[0].astype(np.float32)
    return h, m.astype(np.int32)
t0 = time.time(); emb_c, mask_c = enc(PROMPT); emb_u, mask_u = enc(NEG)
print("[t5] encoded prompt+neg %.1fs" % (time.time() - t0), flush=True)

# --- axengine DiT + VAE ---
dit = InferenceSession(B + "/dit.axmodel"); vae = InferenceSession(B + "/vae.axmodel")
din = dit.get_inputs()
def feed(latent, emb, ts, mask):
    f = {}
    for x in din:
        nd = len(x.shape)
        v = latent if nd == 4 else emb if nd == 3 else mask if nd == 2 else ts
        f[x.name] = v.astype(np.float32) if "int" not in str(x.dtype) else v.astype(np.int32)
    return f
def eps(ln, emb, mask, t):
    return dit.run(None, feed(ln, emb, np.array([float(t)], np.float32), mask))[0][:, :4]
sch = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
    beta_schedule="linear", prediction_type="epsilon", algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint")
sch.set_timesteps(STEPS)
g = torch.Generator().manual_seed(SEED); lat = torch.randn(1, 4, 64, 64, generator=g, dtype=torch.float32)
t0 = time.time()
for i, t in enumerate(sch.timesteps):
    ln = lat.numpy().astype(np.float32)
    e_c = eps(ln, emb_c, mask_c, t); e_u = eps(ln, emb_u, mask_u, t)
    lat = sch.step(torch.from_numpy(e_u + CFG * (e_c - e_u)), t, lat, return_dict=False)[0]
img = vae.run(None, {vae.get_inputs()[0].name: (lat / SCALE).numpy().astype(np.float32)})[0]
img = (np.clip((img[0].transpose(1, 2, 0) + 1) / 2, 0, 1) * 255).round().astype(np.uint8)
from PIL import Image
Image.fromarray(img).save(B + "/pixart_full.png")
print("PIXART_FULL_DONE denoise=%.1fs" % (time.time() - t0), flush=True)
