"""VZYN Genesis 160M PT-BR V3: pretraining from untrained Pythia Step 0."""
import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Adafactor
from model_store import BASE, REVISION, DATASET, LANG, DATA_REVISION, latest_checkpoint, metadata

FORMAT = 2
SEED = 1234

def split_is_val(row):
    key = str(row.get("id") or row.get("url") or row.get("title") or row.get("text", "")[:256])
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little") % 100 == 0

def blocks(tokenizer, length, mode, seed=SEED):
    source = load_dataset(DATASET, revision=DATA_REVISION, split="train", streaming=True)
    if mode == "train":
        source = source.shuffle(seed=seed, buffer_size=1000)
    buffer = []
    for row in source:
        if row.get("language") not in (None, "pt-br", "pt-BR"):
            continue
        if mode != "legacy" and split_is_val(row) != (mode == "val"):
            continue
        body = row.get("text", "").strip()
        if not body:
            continue
        buffer.extend(tokenizer.encode(body, add_special_tokens=False, verbose=False))
        buffer.append(tokenizer.eos_token_id)
        cut = len(buffer) // length * length
        for i in range(0, cut, length):
            yield buffer[i:i+length]
        buffer = buffer[cut:]

def validate(args):
    if min(args.steps, args.seq, args.batch, args.accum, args.save_every, args.eval_every, args.eval_blocks) < 1:
        raise ValueError("Os parâmetros de contagem devem ser positivos.")
    if not 16 <= args.seq <= 2048 or not 0 < args.lr <= 0.01 or args.warmup < 0:
        raise ValueError("Sequência, LR ou warmup inválido.")
    if args.resume and args.init_from:
        raise ValueError("Escolha --resume ou --init-from, nunca ambos.")

def write_json(path, data):
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)

def save_checkpoint(root, step, model, tokenizer, state, info, cache):
    dest_root = root/"checkpoints"
    dest_root.mkdir(parents=True, exist_ok=True)
    final = dest_root/f"step-{step:09d}"
    if final.exists():
        raise FileExistsError(f"Checkpoint já existe: {final}")
    # Build locally first; publish only a complete folder to Drive.
    with tempfile.TemporaryDirectory(prefix="vzyn-save-") as temp:
        local = Path(temp)/"snapshot"
        local.mkdir()
        model.config.use_cache = cache
        try:
            model.save_pretrained(local, safe_serialization=True, max_shard_size="8GB")
            tokenizer.save_pretrained(local)
        finally:
            model.config.use_cache = False
        torch.save(state, local/"training_state.pt")
        write_json(local/"vz_metadata.json", info)
        pending = dest_root/f".pending-{step:09d}-{os.getpid()}"
        shutil.copytree(local, pending)
        for f in local.iterdir():
            if f.is_file() and (not (pending/f.name).is_file() or (pending/f.name).stat().st_size != f.stat().st_size):
                raise IOError(f"Checkpoint incompleto: {f.name}")
        write_json(pending/"complete.json", {"step":step, "format":FORMAT})
        pending.rename(final)
        write_json(root/"latest.json", {"checkpoint":str(final.relative_to(root)), "step":step})
    print(f"\n✓ Checkpoint {step} salvo: {final}", flush=True)

def eval_loss(model, validation, device, amp, dtype, batch):
    model.eval()
    losses = []
    with torch.inference_mode():
        for i in range(0, len(validation), batch):
            x = torch.tensor(validation[i:i+batch], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                loss = model(input_ids=x, labels=x, use_cache=False).loss
            losses.extend([float(loss)]*len(x))
    model.train()
    result = sum(losses)/len(losses)
    return result if math.isfinite(result) else None

def main():
    global DATA_REVISION
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1000, help="Total acumulado de etapas")
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-blocks", type=int, default=16)
    p.add_argument("--output", default="models/genesis-1b" if BASE.endswith("1b") else "models/genesis-v3")
    p.add_argument("--optimizer", choices=("adamw", "adafactor"), default="adafactor" if BASE.endswith("1b") else "adamw")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-from", help="Importar pesos de uma variante PT anterior; novo otimizador e nova contagem")
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--drive-required", action="store_true")
    a = p.parse_args()
    try:
        validate(a)
    except ValueError as exc:
        p.error(str(exc))
    out = Path(a.output).resolve()
    if a.drive_required and (not os.path.ismount("/content/drive") or not Path("/content/drive/MyDrive").is_dir() or not out.is_relative_to(Path("/content/drive/MyDrive"))):
        p.error("Google Drive não montado. O treinamento foi bloqueado para não perder arquivos.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.require_gpu and device.type != "cuda":
        p.error("GPU não disponível. Ative T4 ou outra GPU no Colab.")
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    checkpoint = latest_checkpoint(out, training=True)
    if checkpoint and not a.resume:
        p.error("Já existe checkpoint completo neste destino. Use --resume.")
    if a.resume and not checkpoint:
        p.error("Nenhum checkpoint completo encontrado.")
    start = consumed = updates = 0
    state = None
    init_source = BASE
    if checkpoint:
        state = torch.load(checkpoint/"training_state.pt", map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            p.error("Checkpoint V1 detectado: preserve-o e use --init-from em uma pasta V2 nova.")
        DATA_REVISION = state["data_revision"]
        expected = {"seq": a.seq, "batch": a.batch, "accum": a.accum, "lr": a.lr,
                    "warmup": a.warmup, "data_revision": DATA_REVISION}
        if state.get("optimizer_type", "adamw") != a.optimizer or any(state.get(k) != v for k,v in expected.items()):
            p.error("Configuração diferente da salva. Mantenha seq, batch, accum, LR e warmup.")
        start, consumed, updates = state["step"], state["blocks"], state["updates"]
        if a.steps <= start:
            p.error("--steps deve superar o total salvo.")
        init_source = str(checkpoint)
    elif a.init_from:
        source = latest_checkpoint(a.init_from)
        if not source:
            p.error("A origem não é um checkpoint português válido.")
        init_source = str(source)
    if not checkpoint:
        from huggingface_hub import HfApi
        DATA_REVISION = HfApi().dataset_info(DATASET).sha
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(init_source, **({"revision":REVISION} if init_source == BASE else {})).to(device)
    initial_cache = bool(model.config.use_cache)
    model.config.use_cache = False
    model.train()
    model.gradient_checkpointing_enable()
    if a.optimizer == "adafactor":
        opt = Adafactor(model.parameters(), lr=a.lr, scale_parameter=False, relative_step=False, warmup_init=False, clip_threshold=1.0, weight_decay=0.1)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1)
    amp = device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    if state:
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng_cpu"])
        if amp and state.get("rng_gpu") is not None:
            torch.cuda.set_rng_state_all(state["rng_gpu"])
        del state
    out.mkdir(parents=True, exist_ok=True)
    print(f"Dispositivo: {device} | parâmetros reais: {sum(x.numel() for x in model.parameters()):,} | início: {start}", flush=True)
    print("Preparando validação separada (1% dos artigos por hash)...", flush=True)
    validation = list(itertools.islice(blocks(tokenizer, a.seq, "val"), a.eval_blocks))
    if not validation:
        raise RuntimeError("Não foi possível carregar a validação.")
    print(f"Preparando fluxo de treinamento; retomada reprocessa {consumed:,} blocos, sem novo treino.", flush=True)
    stream = itertools.islice(blocks(tokenizer, a.seq, "train"), consumed, None)
    last_val = eval_loss(model, validation, device, amp, dtype, a.batch)
    print(f"Validação inicial: {last_val}", flush=True)
    def log(row):
        with (out/"metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    log({"step":start,"validation_loss":last_val,"kind":"baseline","tokens":consumed*a.seq})
    t0 = time.monotonic()
    initial_tokens = consumed*a.seq
    for step in range(start+1, a.steps+1):
        lr = a.lr * min(1.0, step/max(a.warmup,1))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(a.accum):
            rows = list(itertools.islice(stream, a.batch))
            if len(rows) < a.batch:
                raise RuntimeError("Corpus esgotado. Último checkpoint completo preservado.")
            x = torch.tensor(rows, dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp, cache_enabled=not BASE.endswith("1b")):
                loss = model(input_ids=x, labels=x, use_cache=False).loss/a.accum
            scaler.scale(loss).backward()
            total += loss.detach().item()
            consumed += a.batch
        if not math.isfinite(total):
            raise RuntimeError("Loss não finita. Último checkpoint completo preservado.")
        scaler.unscale_(opt)
        if a.optimizer == "adamw":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= before:
            updates += 1
        tokens = consumed*a.seq
        elapsed = max(time.monotonic()-t0, 0.001)
        rate = (tokens-initial_tokens)/elapsed
        save_now = step % a.save_every == 0 or step == a.steps
        evaluated = step % a.eval_every == 0 or save_now
        if evaluated:
            last_val = eval_loss(model, validation, device, amp, dtype, a.batch)
        perplexity = math.exp(last_val) if last_val is not None and last_val < 80 else None
        metrics = {"step":step,"updates":updates,"loss":total,"tokens":tokens,
                   "learning_rate":lr,"tokens_per_second":round(rate,1),
                   "validation_loss":last_val if evaluated else None,
                   "perplexity":perplexity if evaluated else None}
        log(metrics)
        if step == start+1 or step % 10 == 0 or evaluated:
            v = f" | val={last_val:.4f}" if evaluated and last_val is not None else ""
            print(f"{step}/{a.steps} | loss={total:.4f}{v} | tokens={tokens:,} | {rate:.0f} tok/s", flush=True)
        if save_now:
            info = {"base":BASE,"revision":REVISION,"dataset":DATASET,"data_revision":DATA_REVISION,
                    "language_config":LANG,"steps":step,"tokens_processed":tokens,"updates":updates,
                    "kind":"portuguese_pretraining","architecture_changed":False,"tokenizer_changed":False,
                    "format":FORMAT,"optimizer_type":a.optimizer,"validation_loss":last_val,"perplexity":perplexity,
                    "init_from_previous_pt": bool(a.init_from) or bool(checkpoint and metadata(checkpoint).get("init_from_previous_pt"))}
            state = {"format":FORMAT,"step":step,"blocks":consumed,"updates":updates,
                     "seq":a.seq,"batch":a.batch,"accum":a.accum,"lr":a.lr,"warmup":a.warmup,
                     "data_revision":DATA_REVISION,"optimizer_type":a.optimizer,"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),
                     "rng_cpu":torch.get_rng_state(),"rng_gpu":torch.cuda.get_rng_state_all() if amp else None}
            save_checkpoint(out, step, model, tokenizer, state, info, initial_cache)
    print("Treinamento concluído. Seus checkpoints anteriores e o Step 0 permanecem intactos.", flush=True)

if __name__ == "__main__":
    main()
