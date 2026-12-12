"""Portuguese-only continued pretraining, starting from the original Pythia step0."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "EleutherAI/pythia-160m"
REVISION = "step0"
DATASET = "wikimedia/wikipedia"
LANG = "20231101.pt"

def blocks(tokenizer, length, seed):
    source = load_dataset(DATASET, LANG, split="train", streaming=True)
    source = source.shuffle(seed=seed, buffer_size=1000)
    buffer = []
    for row in source:
        body = row.get("text", "").strip()
        if not body:
            continue
        buffer.extend(tokenizer.encode(body, add_special_tokens=False))
        buffer.append(tokenizer.eos_token_id)
        while len(buffer) >= length:
            yield buffer[:length]
            buffer = buffer[length:]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--output", default="models/vzyn-pt")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.steps, a.seq, a.batch, a.accum, a.save_every) < 1 or not 16 <= a.seq <= 2048 or not 0 < a.lr <= 0.01:
        p.error("Parâmetros inválidos.")
    out = Path(a.output).resolve()
    state_path = out / "training_state.pt"
    if out.exists() and not a.resume:
        p.error("O destino já existe. Use um diretório novo ou --resume; nada será sobrescrito.")
    if a.resume and not state_path.exists():
        p.error("Não há checkpoint de treinamento para continuar.")
    torch.manual_seed(1234)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("GPU não disponível; CPU será muito mais lenta.")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(str(out) if a.resume else BASE, **({} if a.resume else {"revision": REVISION})).to(device)
    model.train()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    amp = device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    start = 0
    consumed = 0
    if a.resume:
        s = torch.load(state_path, map_location="cpu", weights_only=True)
        if s["seq"] != a.seq or s["batch"] != a.batch or s["accum"] != a.accum:
            p.error("Para retomar, mantenha seq, batch e accum do checkpoint.")
        opt.load_state_dict(s["optimizer"])
        scaler.load_state_dict(s["scaler"])
        start, consumed = s["step"], s["blocks"]
        if a.steps <= start:
            p.error("--steps deve ser maior que o passo salvo.")
    stream = itertools.islice(blocks(tokenizer, a.seq, 1234), consumed, None)
    out.mkdir(parents=True, exist_ok=True)

    def save(step):
        original_cache = model.config.use_cache
        model.config.use_cache = True
        model.save_pretrained(out, safe_serialization=True)
        tokenizer.save_pretrained(out)
        model.config.use_cache = original_cache
        torch.save({"optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "blocks": consumed, "seq": a.seq, "batch": a.batch, "accum": a.accum}, state_path)
        (out / "vz_metadata.json").write_text(json.dumps({
            "base": BASE, "revision": REVISION, "dataset": DATASET, "language_config": LANG,
            "steps": step, "tokens_processed": consumed*a.seq, "kind": "portuguese_pretraining",
            "architecture_changed": False, "tokenizer_changed": False
        }, indent=2), encoding="utf-8")
        print(f"Checkpoint salvo em {out} | etapa {step}", flush=True)

    for step in range(start + 1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(a.accum):
            rows = list(itertools.islice(stream, a.batch))
            if len(rows) < a.batch:
                raise RuntimeError("Corpus esgotado; reduza steps.")
            x = torch.tensor(rows, dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                loss = model(input_ids=x, labels=x, use_cache=False).loss / a.accum
            scaler.scale(loss).backward()
            loss_value += loss.detach().item()
            consumed += a.batch
        if not math.isfinite(loss_value):
            raise RuntimeError("Loss não finita. Revise a taxa de aprendizado.")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with open(out/"metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step":step,"loss":loss_value,"tokens":consumed*a.seq})+"\n")
        if step % 10 == 0 or step == 1:
            print(f"{step}/{a.steps} | loss={loss_value:.4f} | tokens={consumed*a.seq:,}", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            save(step)

if __name__ == "__main__":
    main()
