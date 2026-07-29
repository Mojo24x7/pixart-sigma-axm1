import time, numpy as np, torch
from rknnlite.api import RKNNLite
from diffusers import DPMSolverMultistepScheduler

BASE = "/home/rock/pixart-run"
STEPS = 20
CFG = 4.5
SEED = 42
SCALE = 0.13025  # SDXL VAE scaling_factor

def load(path):
    r = RKNNLite()
    assert r.load_rknn(path) == 0, "load " + path
    assert r.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) == 0, "init " + path
    return r

print("[run] loading rknn models ...", flush=True)
t0 = time.time()
dit = load(BASE + "/pixart_dit_fp16.rknn")
vae = load(BASE + "/pixart_vae_fp16.rknn")
print("[run] loaded %.0fs" % (time.time() - t0), flush=True)

emb_c = np.load(BASE + "/embeds/emb_cond.npy").astype(np.float32)
emb_u = np.load(BASE + "/embeds/emb_uncond.npy").astype(np.float32)
mask_c = np.load(BASE + "/embeds/mask_cond.npy").astype(np.int64)
mask_u = np.load(BASE + "/embeds/mask_uncond.npy").astype(np.int64)

sch = DPMSolverMultistepScheduler(
    num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02, beta_schedule="linear",
    prediction_type="epsilon", algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint")
sch.set_timesteps(STEPS)

g = torch.Generator().manual_seed(SEED)
lat = torch.randn(1, 4, 64, 64, generator=g, dtype=torch.float32)

def dit_eps(latent_np, emb, mask, t):
    ts = np.array([float(t)], dtype=np.float32)
    out = dit.inference(inputs=[latent_np, emb, ts, mask])[0]  # (1,8,64,64)
    return out[:, :4]  # epsilon

t0 = time.time()
for i, t in enumerate(sch.timesteps):
    ln = lat.numpy().astype(np.float32)
    e_c = dit_eps(ln, emb_c, mask_c, t)
    e_u = dit_eps(ln, emb_u, mask_u, t)
    noise = e_u + CFG * (e_c - e_u)
    lat = sch.step(torch.from_numpy(noise), t, lat, return_dict=False)[0]
    print("[run] step %d/%d %.0fs" % (i + 1, STEPS, time.time() - t0), flush=True)

print("[run] VAE decode ...", flush=True)
dec_in = (lat / SCALE).numpy().astype(np.float32)
img = vae.inference(inputs=[dec_in])[0]  # (1,3,512,512)
img = np.clip((img[0].transpose(1, 2, 0) + 1) / 2, 0, 1)
img = (img * 255).round().astype(np.uint8)
np.save(BASE + "/out.npy", img)
from PIL import Image
Image.fromarray(img).save(BASE + "/pixart_out.png")
print("PIXART_RUN_DONE %s total=%.0fs" % (BASE + "/pixart_out.png", time.time() - t0), flush=True)
