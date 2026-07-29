import os, tarfile, numpy as np, onnxruntime as ort, torch
from diffusers import DPMSolverMultistepScheduler
BASE = "/home/shankar/pixart-convert"
ONNX = BASE + "/dit_onnx/pixart_dit.onnx"
EMB = BASE + "/embeds"
CAL = BASE + "/pixart_calib"; os.makedirs(CAL, exist_ok=True)

so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
emb_c = np.load(EMB+"/emb_cond.npy").astype(np.float32); emb_u = np.load(EMB+"/emb_uncond.npy").astype(np.float32)
m_c = np.load(EMB+"/mask_cond.npy").astype(np.int64); m_u = np.load(EMB+"/mask_uncond.npy").astype(np.int64)
sch = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02, beta_schedule="linear",
    prediction_type="epsilon", algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint")
sch.set_timesteps(8)
lat = torch.randn(1,4,64,64, generator=torch.Generator().manual_seed(1), dtype=torch.float32)
samples = []
for t in sch.timesteps:
    ln = lat.numpy().astype(np.float32); ts = np.array([float(t)], np.float32)
    fc = {"latent": ln, "encoder_hidden_states": emb_c, "timestep": ts, "encoder_attention_mask": m_c}
    fu = {"latent": ln, "encoder_hidden_states": emb_u, "timestep": ts, "encoder_attention_mask": m_u}
    samples.append(fc); samples.append(fu)
    ec = sess.run(None, fc)[0][:, :4]; eu = sess.run(None, fu)[0][:, :4]
    n = eu + 4.5*(ec-eu)
    lat = sch.step(torch.from_numpy(n), t, lat, return_dict=False)[0]
paths = []
for k, s in enumerate(samples):
    p = os.path.join(CAL, "sample_%d.npy" % k); np.save(p, s, allow_pickle=True); paths.append(p)
tarp = os.path.join(CAL, "pixart_dit.tar")
with tarfile.open(tarp, "w") as tf:
    for k, p in enumerate(paths): tf.add(p, arcname="sample_%d.npy" % k)
print("CALIB_DONE samples=%d tar=%s inputs=%s" % (len(samples), tarp, {k: list(v.shape) for k, v in samples[0].items()}), flush=True)
