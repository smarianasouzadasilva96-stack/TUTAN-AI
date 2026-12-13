"""Test actual continuation or instruction generation, using the serving prompt format."""
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from model_store import BASE, REVISION, latest_checkpoint, metadata
from genesis_profile import format_prompt

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--prompt", default="O Brasil é um país")
    p.add_argument("--tokens", type=int, default=80)
    p.add_argument("--greedy", action="store_true", help="Deterministic decoding for comparisons")
    a = p.parse_args()
    path = latest_checkpoint(a.root)
    if not path:
        p.error("Nenhum checkpoint PT completo.")
    info = metadata(path)
    dialogue = info.get("kind") in ("portuguese_instruction", "portuguese_preference")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(str(path)).to(device).eval()
    tokens = min(max(a.tokens, 1), 256)
    tok.truncation_side = "left"
    inputs = tok(format_prompt(a.prompt, dialogue=dialogue), return_tensors="pt", truncation=True, max_length=2048-tokens).to(device)
    options = {"max_new_tokens": tokens, "do_sample": not a.greedy, "pad_token_id": tok.eos_token_id, "repetition_penalty": 1.08}
    if not a.greedy:
        options.update(temperature=0.7, top_p=0.9)
    else:
        options.update(temperature=None, top_p=None, top_k=None)
    with torch.inference_mode():
        result = model.generate(**inputs, **options)
    answer = tok.decode(result[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    if dialogue:
        answer = answer.split("Usuário:", 1)[0]
    print("Tipo:", info.get("kind"), "| Etapas:", info.get("steps"), "| SFT:", info.get("dialogue_steps", 0))
    print("Entrada:", a.prompt)
    print("Saída:", answer.strip())

if __name__ == "__main__":
    main()
