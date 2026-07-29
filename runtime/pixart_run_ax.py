import time, numpy as np, torch
from axengine import InferenceSession
from diffusers import DPMSolverMultistepScheduler

BASE = "/home/rock/pixart-ax"
EMB = BASE + "/embeds"
STEPS = 20
CFG = 4.5
SEED = 42
SCALE = 0.13025

print("[ax] loading axmodels ...", flush=True)
t0 = time.time()
dit = InferenceSession(BASE + "/dit.axmodel")
vae = InferenceSession(BASE + "/vae.axmodel")
print("[ax] loaded %.0fs" % (time.time() - t0), flush=True)

def specs(sess, tag):
    xs = sess.get_inputs()
    for x in xs:
        print("  %s IN name=%s shape=%s dtype=%s" % (tag, x.name, tuple(x.shape), x.dtype), flush=True)
    return xs
din = specs(dit, "DIT")
vin = specs(vae, "VAE")

emb_c = np.load(EMB + "/emb_cond.npy").astype(np.float32)
emb_u = np.load(EMB + "/emb_uncond.npy").astype(np.float32)
mask_c = np.load(EMB + "/mask_cond.npy")
mask_u = np.load(EMB + "/mask_uncond.npy")
print("[ax] emb", emb_c.shape, "mask", mask_c.shape, mask_c.dtype, flush=True)

_np = {"float32": np.float32, "float": np.float32, "float16": np.float16,
       "int64": np.int64, "int32": np.int32, "uint16": np.uint16}
def cast(a, dt):
    return a.astype(_np.get(str(dt), np.float32))

def build_feed(inputs, latent, emb, ts, mask):
    """map by ndim/shape to the 4 DiT inputs"""
    feed = {}
    for x in inputs:
        nd = len(x.shape)
        if nd == 4:      v = latent
        elif nd == 3:    v = emb
        elif nd == 2:    v = mask
        else:            v = ts   # 1-D timestep
        feed[x.name] = cast(v, x.dtype)
    return feed

def dit_eps(latent_np, emb, mask, t):
    ts = np.array([float(t)], dtype=np.float32)
    feed = build_feed(din, latent_np, emb, ts, mask)
    out = dit.run(None, feed)[0]      # (1,8,64,64)
    return out[:, :4]

sch = DPMSolverMultistepScheduler(
    num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02, beta_schedule="linear",
    prediction_type="epsilon", algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint")
sch.set_timesteps(STEPS)

g = torch.Generator().manual_seed(SEED)
lat = torch.randn(1, 4, 64, 64, generator=g, dtype=torch.float32)

t0 = time.time()
for i, t in enumerate(sch.timesteps):
    ln = lat.numpy().astype(np.float32)
    e_c = dit_eps(ln, emb_c, mask_c, t)
    e_u = dit_eps(ln, emb_u, mask_u, t)
    noise = e_u + CFG * (e_c - e_u)
    lat = sch.step(torch.from_numpy(noise), t, lat, return_dict=False)[0]
    print("[ax] step %d/%d %.1fs" % (i + 1, STEPS, time.time() - t0), flush=True)

print("[ax] VAE decode ...", flush=True)
dec_in = (lat / SCALE).numpy().astype(np.float32)
vfeed = {vin[0].name: cast(dec_in, vin[0].dtype)}
img = vae.run(None, vfeed)[0]         # (1,3,512,512)
img = np.clip((img[0].transpose(1, 2, 0) + 1) / 2, 0, 1)
img = (img * 255).round().astype(np.uint8)
from PIL import Image
Image.fromarray(img).save(BASE + "/pixart_ax_out.png")
print("PIXART_AX_DONE %s total=%.1fs (%.1fs/img gen)" % (BASE + "/pixart_ax_out.png", time.time() - t0, time.time() - t0), flush=True)
