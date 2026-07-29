import os, time, gc, torch
from diffusers import PixArtTransformer2DModel

MN = "/home/shankar/models/PixArt-Sigma-512"
OUT = "/home/shankar/pixart-convert/dit_onnx"
os.makedirs(OUT, exist_ok=True)
P = os.path.join(OUT, "pixart_dit.onnx")
SEQ = 300

print("[1] load DiT ...", flush=True)
m = PixArtTransformer2DModel.from_pretrained(MN, subfolder="transformer", torch_dtype=torch.float32).eval()

class W(torch.nn.Module):
    def __init__(s, mm):
        super().__init__(); s.m = mm
    def forward(s, hidden_states, encoder_hidden_states, timestep, encoder_attention_mask):
        return s.m(hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                   timestep=timestep, encoder_attention_mask=encoder_attention_mask, return_dict=False)[0]

w = W(m).eval()
lat = torch.randn(1, 4, 64, 64)
enc = torch.randn(1, SEQ, 4096)
ts = torch.tensor([500.0])
mask = torch.ones(1, SEQ, dtype=torch.long)
with torch.no_grad():
    print("[2] sanity", tuple(w(lat, enc, ts, mask).shape), flush=True)

print("[3] export ONNX ...", flush=True)
t0 = time.time()
torch.onnx.export(
    w, (lat, enc, ts, mask), P,
    opset_version=17,
    input_names=["latent", "encoder_hidden_states", "timestep", "encoder_attention_mask"],
    output_names=["noise_pred"],
    do_constant_folding=True, export_params=True,
)
print("[3] EXPORTED %s  %.0fs" % (P, time.time() - t0), flush=True)
del w, m; gc.collect()
os.system("du -sh %s; ls %s | wc -l" % (OUT, OUT))
print("DIT_ONNX_DONE", flush=True)
