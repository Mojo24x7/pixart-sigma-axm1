import os, numpy as np, torch
from transformers import T5EncoderModel, AutoTokenizer
M = "/home/shankar/models/PixArt-Sigma-512"
OUT = "/home/shankar/pixart-convert/embeds_test"; os.makedirs(OUT, exist_ok=True)

PROMPT = ("Close-up, gray-haired, bearded man in 60s, observing passersby, "
          "in wool coat and brown beret, glasses, cinematic.")
NEG = "blurry, deformed, cartoon, illustration, painting, drawing, low quality, watermark, text"

tok = AutoTokenizer.from_pretrained(M + "/tokenizer")
te = T5EncoderModel.from_pretrained(M + "/text_encoder", torch_dtype=torch.float32).eval()

def enc(text):
    t = tok(text, max_length=300, padding="max_length", truncation=True, return_tensors="pt")
    with torch.no_grad():
        h = te(input_ids=t.input_ids, attention_mask=t.attention_mask).last_hidden_state
    return h.numpy().astype(np.float32), t.attention_mask.numpy().astype(np.int64)

ec, mc = enc(PROMPT); eu, mu = enc(NEG)
np.save(OUT + "/emb_cond.npy", ec); np.save(OUT + "/emb_uncond.npy", eu)
np.save(OUT + "/mask_cond.npy", mc); np.save(OUT + "/mask_uncond.npy", mu)
open(OUT + "/prompt.txt", "w").write(PROMPT)
print("EMB_TEST_DONE", ec.shape, mc.shape, flush=True)
