"""Test the learned language with genuine model generation."""
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from model_store import BASE, REVISION, latest_checkpoint, metadata

p = argparse.ArgumentParser()
p.add_argument("--root", required=True)
p.add_argument("--prompt", default="O Brasil é um país")
p.add_argument("--tokens", type=int, default=80)
a = p.parse_args()
path = latest_checkpoint(a.root)
if not path:
    p.error("Nenhum checkpoint PT completo.")
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(str(path)).to(device).eval()
inputs = tok(a.prompt, return_tensors="pt", truncation=True, max_length=2048-min(max(a.tokens,1),256)).to(device)
with torch.inference_mode():
    result = model.generate(**inputs, max_new_tokens=min(max(a.tokens,1),256), do_sample=True,
                            temperature=0.8, top_p=0.9, pad_token_id=tok.eos_token_id)
print(metadata(path))
print(tok.decode(result[0], skip_special_tokens=True))
