#!/usr/bin/env python3
"""PixArt-Sigma 512 on the AXERA AX650 / AX8850 NPU — end-to-end generate.

T5-XXL int8 text encoder on the host CPU (ONNX Runtime), the PixArt DiT and the
SDXL VAE decoder on the NPU (Pulsar2 .axmodel).

    pip install axengine onnxruntime transformers diffusers torch pillow numpy
    hf download Mojo24x7/PixArt-Sigma-512-AX650 --local-dir ./pixart-ax

    python3 pixart_full_ax.py -m ./pixart-ax -p "a red apple on a wooden table" -o apple.png

Timings on a Radxa AICore AX-M1 (AX8850) with an RK3588 host:
    T5 encode ~8.5 s (once per prompt)   DiT ~1.3 s/step   VAE ~1 s
"""
import argparse, os, sys, time

ap = argparse.ArgumentParser(description="PixArt-Sigma 512 text-to-image on the AXERA AX650/AX8850 NPU")
ap.add_argument("-m", "--model-dir", default=".",
                help="directory holding dit.axmodel, vae.axmodel and t5/ (default: current directory)")
ap.add_argument("-p", "--prompt", required=True, help="what to generate")
ap.add_argument("-n", "--negative",
                default="cartoon, illustration, painting, drawing, blurry, deformed, low quality, watermark, text",
                help="negative prompt")
ap.add_argument("-o", "--out", default="out.png", help="output PNG (default: out.png)")
ap.add_argument("-s", "--steps", type=int, default=20, help="denoise steps (default: 20)")
ap.add_argument("-c", "--cfg", type=float, default=4.5, help="classifier-free guidance scale (default: 4.5)")
ap.add_argument("--seed", type=int, default=1234, help="RNG seed, -1 for random (default: 1234)")
ap.add_argument("--vae-scale", type=float, default=0.13025, help="SDXL VAE scaling factor")
ap.add_argument("--threads", type=int, default=8, help="CPU threads for the T5 encoder (default: 8)")
ap.add_argument("--neg-cache", action="store_true",
                help="use the pre-encoded empty negative prompt (neg_emb.npy) and skip one T5 pass")
args = ap.parse_args()

B = os.path.abspath(os.path.expanduser(args.model_dir))
for f in ("dit.axmodel", "vae.axmodel", os.path.join("t5", "t5_enc_int8_ext.onnx")):
    if not os.path.exists(os.path.join(B, f)):
        sys.exit(f"error: {f} not found under {B}\n"
                 f"       hf download Mojo24x7/PixArt-Sigma-512-AX650 --local-dir {args.model_dir}")

import numpy as np, torch, onnxruntime as ort
from axengine import InferenceSession
from transformers import AutoTokenizer
from diffusers import DPMSolverMultistepScheduler
from PIL import Image

# --- int8 T5-XXL on the host CPU ---
so = ort.SessionOptions(); so.intra_op_num_threads = args.threads
t5 = ort.InferenceSession(os.path.join(B, "t5", "t5_enc_int8_ext.onnx"), so,
                          providers=["CPUExecutionProvider"])
tok = AutoTokenizer.from_pretrained(os.path.join(B, "t5", "tokenizer"))

def enc(text):
    t = tok(text, max_length=300, padding="max_length", truncation=True, return_tensors="np")
    ids = t["input_ids"].astype(np.int64); m = t["attention_mask"].astype(np.int64)
    h = t5.run(None, {"input_ids": ids, "attention_mask": m})[0].astype(np.float32)
    return h, m.astype(np.int32)

t0 = time.time()
emb_c, mask_c = enc(args.prompt)
if args.neg_cache and os.path.exists(os.path.join(B, "neg_emb.npy")):
    emb_u = np.load(os.path.join(B, "neg_emb.npy")).astype(np.float32)
    mask_u = np.load(os.path.join(B, "neg_mask.npy")).astype(np.int32)
else:
    emb_u, mask_u = enc(args.negative)
print("[t5]  %.1fs" % (time.time() - t0), flush=True)

# --- DiT + VAE on the NPU ---
t0 = time.time()
dit = InferenceSession(os.path.join(B, "dit.axmodel"))
vae = InferenceSession(os.path.join(B, "vae.axmodel"))
print("[npu] models loaded %.1fs" % (time.time() - t0), flush=True)
din = dit.get_inputs()

def feed(latent, emb, ts, mask):
    f = {}
    for x in din:                        # match by rank: 4-D latent, 3-D embeddings, 2-D mask, else timestep
        nd = len(x.shape)
        v = latent if nd == 4 else emb if nd == 3 else mask if nd == 2 else ts
        f[x.name] = v.astype(np.float32) if "int" not in str(x.dtype) else v.astype(np.int32)
    return f

def eps(ln, emb, mask, t):
    return dit.run(None, feed(ln, emb, np.array([float(t)], np.float32), mask))[0][:, :4]

sch = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
                                  beta_schedule="linear", prediction_type="epsilon",
                                  algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint")
sch.set_timesteps(args.steps)

seed = int.from_bytes(os.urandom(4), "little") if args.seed < 0 else args.seed
g = torch.Generator().manual_seed(seed)
lat = torch.randn(1, 4, 64, 64, generator=g, dtype=torch.float32)

t0 = time.time()
for i, t in enumerate(sch.timesteps):
    ln = lat.numpy().astype(np.float32)
    e_c = eps(ln, emb_c, mask_c, t)          # conditional
    e_u = eps(ln, emb_u, mask_u, t)          # unconditional — two DiT calls per step for CFG
    lat = sch.step(torch.from_numpy(e_u + args.cfg * (e_c - e_u)), t, lat, return_dict=False)[0]
    print("  step %2d/%d  %5.2fs" % (i + 1, args.steps, time.time() - t0), end="\r", flush=True)
dt = time.time() - t0
print("\n[dit] %.1fs  (%.2fs/step)" % (dt, dt / args.steps), flush=True)

t0 = time.time()
img = vae.run(None, {vae.get_inputs()[0].name: (lat / args.vae_scale).numpy().astype(np.float32)})[0]
img = (np.clip((img[0].transpose(1, 2, 0) + 1) / 2, 0, 1) * 255).round().astype(np.uint8)
Image.fromarray(img).save(args.out)
print("[vae] %.1fs" % (time.time() - t0), flush=True)
print("saved %s  (seed %d, %d steps, cfg %.1f)" % (args.out, seed, args.steps, args.cfg), flush=True)
