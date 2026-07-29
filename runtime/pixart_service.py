#!/usr/bin/env python3
# Warm PixArt-Sigma AX-M1 service:
#  - DiT + VAE resident on the AX-M1 (axengine, loaded once at startup)
#  - negative prompt pre-encoded once (loaded at startup, no T5 needed for it)
#  - T5 (CPU int8 ORT) LAZY: loaded on first request, kept warm, auto-unloaded after 5 min idle
#  - sd15-ui-compatible job API so the existing sd-adapter / Open WebUI pipe work unchanged
import os, time, threading, uuid, gc, numpy as np, torch
from flask import Flask, request, jsonify, send_file
from axengine import InferenceSession
import onnxruntime as ort
from transformers import AutoTokenizer
from diffusers import DPMSolverMultistepScheduler

BASE = "/home/rock/pixart-ax"
RUNS = BASE + "/runs"; os.makedirs(RUNS, exist_ok=True)
STEPS, CFG, SCALE = 25, 4.5, 0.13025
T5_IDLE = 1800  # seconds (warm-keep through a session)

# ---- resident on AX-M1 ----
print("[svc] loading DiT + VAE on AX-M1 ...", flush=True)
DIT = InferenceSession(BASE + "/dit.axmodel")
VAE = InferenceSession(BASE + "/vae.axmodel")
DIN = DIT.get_inputs(); VIN0 = VAE.get_inputs()[0].name
EMB_U = np.load(BASE + "/neg_emb.npy").astype(np.float32)
MASK_U = np.load(BASE + "/neg_mask.npy").astype(np.int32)
print("[svc] DiT+VAE resident; negative pre-encoded %s" % (EMB_U.shape,), flush=True)

TOK = AutoTokenizer.from_pretrained(BASE + "/t5/tokenizer")
_t5 = {"sess": None, "last": 0.0}
_t5lock = threading.Lock()

def get_t5():
    with _t5lock:
        if _t5["sess"] is None:
            t0 = time.time()
            print("[svc] lazy-loading T5 int8 ...", flush=True)
            so = ort.SessionOptions(); so.intra_op_num_threads = 8
            _t5["sess"] = ort.InferenceSession(BASE + "/t5/t5_enc_int8_ext.onnx", so, providers=["CPUExecutionProvider"])
            print("[svc] T5 loaded %.1fs" % (time.time() - t0), flush=True)
        _t5["last"] = time.time()
        return _t5["sess"]

def _idle_watch():
    while True:
        time.sleep(30)
        with _t5lock:
            if _t5["sess"] is not None and time.time() - _t5["last"] > T5_IDLE:
                print("[svc] T5 idle > %ds -> unloading (free RAM)" % T5_IDLE, flush=True)
                _t5["sess"] = None; gc.collect()
threading.Thread(target=_idle_watch, daemon=True).start()

def encode(text):
    t = TOK(text, max_length=300, padding="max_length", truncation=True, return_tensors="np")
    ids = t["input_ids"].astype(np.int64); m = t["attention_mask"].astype(np.int64)
    h = get_t5().run(None, {"input_ids": ids, "attention_mask": m})[0].astype(np.float32)
    return h, m.astype(np.int32)

SCH = DPMSolverMultistepScheduler(num_train_timesteps=1000, beta_start=0.0001, beta_end=0.02,
    beta_schedule="linear", prediction_type="epsilon", algorithm_type="dpmsolver++", solver_order=2, solver_type="midpoint")

def feed(lat, emb, ts, mask):
    f = {}
    for x in DIN:
        nd = len(x.shape); v = lat if nd == 4 else emb if nd == 3 else mask if nd == 2 else ts
        f[x.name] = v.astype(np.float32) if "int" not in str(x.dtype) else v.astype(np.int32)
    return f

GEN = threading.Lock()

def generate(prompt, seed, run_dir, job):
    with GEN:
        t0 = time.time()
        job["phase"] = "encoding"
        emb_c, mask_c = encode(prompt)
        SCH.set_timesteps(STEPS)
        g = torch.Generator().manual_seed(int(seed))
        lat = torch.randn(1, 4, 64, 64, generator=g, dtype=torch.float32)
        job["phase"] = "denoising"; job["total"] = STEPS
        for i, t in enumerate(SCH.timesteps):
            job["step"] = i + 1
            ln = lat.numpy().astype(np.float32); ts = np.array([float(t)], np.float32)
            ec = DIT.run(None, feed(ln, emb_c, ts, mask_c))[0][:, :4]
            eu = DIT.run(None, feed(ln, EMB_U, ts, MASK_U))[0][:, :4]
            lat = SCH.step(torch.from_numpy(eu + CFG * (ec - eu)), t, lat, return_dict=False)[0]
        job["phase"] = "vae"
        img = VAE.run(None, {VIN0: (lat / SCALE).numpy().astype(np.float32)})[0]
        img = (np.clip((img[0].transpose(1, 2, 0) + 1) / 2, 0, 1) * 255).round().astype(np.uint8)
        from PIL import Image
        p = os.path.join(run_dir, "out.png"); Image.fromarray(img).save(p)
        print("[svc] gen done %.1fs -> %s" % (time.time() - t0, p), flush=True)
        return p

app = Flask(__name__)
JOBS = {}

def _worker(jid, prompt, seed, run_dir):
    JOBS[jid]["status"] = "running"
    try:
        generate(prompt, seed, run_dir, JOBS[jid]); JOBS[jid]["status"] = "done"
    except Exception as e:
        JOBS[jid]["status"] = "error"; JOBS[jid]["error"] = str(e)
        print("[svc] gen error:", e, flush=True)

@app.route("/api/run/txt2img", methods=["POST"])
def txt2img():
    b = request.get_json(force=True)
    prompt = b.get("prompt", ""); seed = b.get("seed", -1)
    try:
        seed = int(seed)
    except Exception:
        seed = -1
    if seed < 0:
        seed = int(np.random.randint(1, 2**31))
    jid = uuid.uuid4().hex[:12]; rd = os.path.join(RUNS, jid); os.makedirs(rd, exist_ok=True)
    JOBS[jid] = {"status": "queued", "run_dir": rd}
    threading.Thread(target=_worker, args=(jid, prompt, seed, rd), daemon=True).start()
    return jsonify({"ok": True, "job_id": jid, "run_dir": rd})

@app.route("/api/jobs/status")
def status():
    j = JOBS.get(request.args.get("job_id"), {})
    return jsonify({"status": j.get("status", "unknown"), "phase": j.get("phase", ""),
                    "step": j.get("step", 0), "total": j.get("total", 0), "error": j.get("error", "")})

@app.route("/api/runs/inspect")
def inspect():
    p = request.args.get("path"); imgs = []
    if p and os.path.isdir(p):
        imgs = [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.endswith(".png")]
    return jsonify({"images": imgs})

@app.route("/api/fs/file")
def fsfile():
    return send_file(request.args.get("path"))

@app.route("/warm", methods=["GET", "POST"])
def warm():
    with _t5lock:
        loaded = _t5["sess"] is not None
        if loaded:
            _t5["last"] = time.time()
    if not loaded:
        threading.Thread(target=get_t5, daemon=True).start()
    return jsonify({"warming": (not loaded), "t5_loaded": loaded})


@app.route("/health")
def health():
    return jsonify({"ok": True, "model": "pixart-sigma-512-axm1", "t5_loaded": _t5["sess"] is not None})

if __name__ == "__main__":
    print("[svc] PixArt-AX warm service on :8801 (T5 lazy, 5min idle-unload)", flush=True)
    app.run(host="0.0.0.0", port=8801, threaded=True)
