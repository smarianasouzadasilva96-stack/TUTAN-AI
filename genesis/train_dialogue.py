"""Instruction tuning in Brazilian Portuguese. Independent copy, answer-only loss."""
import argparse, itertools, json, os, random, math, shutil
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Adafactor
from model_store import BASE, REVISION, latest_checkpoint, metadata

SOURCE = "cnmoro/GPT4-500k-Augmented-PTBR-Clean"
ROOT = Path(__file__).resolve().parent

def read_pairs(extra, count, seed=1234, extra_repeat=1):
    ds = load_dataset(SOURCE, split="train", streaming=True).shuffle(seed=seed, buffer_size=500)
    general = []
    for r in ds:
        q,a = r.get("instruction"), r.get("response")
        if isinstance(q,str) and isinstance(a,str) and q.strip() and a.strip():
            general.append((q.strip(),a.strip()))
        if len(general)>=count: break
    for file, repeat in [(ROOT/"personalidade.jsonl", 3 if BASE.endswith("1b") else 1), (ROOT/"dialogo_responsavel.jsonl", 3 if BASE.endswith("1b") else 1), (Path(extra) if extra else None, extra_repeat)]:
        if file:
            checked=[]
            for line in file.read_text(encoding="utf-8").splitlines():
                if not line.strip(): continue
                r=json.loads(line)
                q,a=r.get("instruction"),r.get("response")
                if not isinstance(q,str) or not isinstance(a,str) or not q.strip() or not a.strip():
                    raise ValueError(f"Exemplo inválido em {file.name}")
                checked.append((q.strip(),a.strip()))
            general.extend(checked*repeat)
    return general

def encode(tok, pair, length):
    q,a = pair
    head = tok.encode("Usuário: ", add_special_tokens=False)
    tail = tok.encode("\nVZYN:", add_special_tokens=False)
    question = tok.encode(q, add_special_tokens=False)
    prefix = tok.encode("Usuário: "+q+"\nVZYN:",add_special_tokens=False)
    if len(prefix) > length // 2:
        prefix = head + question[:max(0, length//2-len(head)-len(tail))] + tail
    body = tok.encode(" "+a,add_special_tokens=False) + [tok.eos_token_id]
    body = body[:length-len(prefix)]
    if len(body)<2: return None
    ids = prefix+body
    return ids,[-100]*len(prefix)+body

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True);p.add_argument("--output",required=True)
    p.add_argument("--examples",type=int,default=2000);p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--length",type=int,default=256);p.add_argument("--batch",type=int,default=2)
    p.add_argument("--extra");p.add_argument("--lr",type=float,default=5e-5)
    p.add_argument("--seed",type=int,default=1234);p.add_argument("--extra-repeat",type=int,default=3)
    a=p.parse_args()
    if min(a.examples,a.epochs,a.batch,a.extra_repeat)<1 or not 64<=a.length<=2048: p.error("Configuração inválida.")
    ck=latest_checkpoint(a.root)
    if not ck: p.error("Treine a linguagem primeiro.")
    m=metadata(ck);dest=Path(a.output)
    if dest.exists(): p.error("Destino já existe; escolha uma nova versão.")
    if not torch.cuda.is_available(): p.error("Ative GPU.")
    torch.manual_seed(a.seed);device="cuda"
    tok=AutoTokenizer.from_pretrained(BASE,revision=REVISION)
    model=AutoModelForCausalLM.from_pretrained(str(ck),torch_dtype=torch.float32).to(device)
    cache=model.config.use_cache;model.config.use_cache=False;model.gradient_checkpointing_enable();model.train()
    pairs=read_pairs(a.extra,a.examples,a.seed,a.extra_repeat)
    enc=[x for r in pairs if (x:=encode(tok,r,a.length)) is not None]
    random.Random(a.seed).shuffle(enc)
    if not enc: raise RuntimeError("Sem exemplos válidos.")
    if BASE.endswith("1b"):
        opt=Adafactor(model.parameters(),lr=a.lr,relative_step=False,scale_parameter=False,warmup_init=False,clip_threshold=1.0)
    else:
        opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    scaler=torch.amp.GradScaler("cuda")
    steps=tokens=0
    for e in range(a.epochs):
        for i in range(0,len(enc),a.batch):
            batch=enc[i:i+a.batch];w=max(len(x[0]) for x in batch)
            ids=torch.tensor([x[0]+[tok.eos_token_id]*(w-len(x[0])) for x in batch],device=device)
            labels=torch.tensor([x[1]+[-100]*(w-len(x[1])) for x in batch],device=device)
            mask=torch.tensor([[1]*len(x[0])+[0]*(w-len(x[0])) for x in batch],device=device)
            tokens+=int((labels!=-100).sum())
            opt.zero_grad(set_to_none=True)
            if BASE.endswith("1b"):
                for group in opt.param_groups: group["lr"]=a.lr*min(1.0,(steps+1)/50)
            with torch.autocast("cuda",dtype=torch.float16,cache_enabled=not BASE.endswith("1b")):
                loss=model(input_ids=ids,attention_mask=mask,labels=labels,use_cache=False).loss
            if not math.isfinite(float(loss)): raise RuntimeError("Loss inválida.")
            scaler.scale(loss).backward();scaler.unscale_(opt)
            if not BASE.endswith("1b"): torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt);scaler.update();steps+=1
            if steps%10==0 or steps==1: print(f"Diálogo {steps} | loss={float(loss):.4f} | tokens-resposta={tokens}",flush=True)
    pending=dest.with_name(dest.name+".pending")
    if pending.exists(): raise RuntimeError("Pasta pendente já existe; escolha outra versão.")
    pending.mkdir(parents=True)
    model.config.use_cache=cache;model.save_pretrained(pending,safe_serialization=True,max_shard_size="8GB");tok.save_pretrained(pending)
    m.update({"kind":"portuguese_instruction","dialogue_steps":steps,"dialogue_tokens":tokens,"dialogue_examples":len(enc),"dialogue_source":SOURCE,"language_config":"pt-BR"})
    (pending/"vz_metadata.json").write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding="utf-8")
    pending.rename(dest)
    print("Cópia conversacional salva em",dest)
if __name__=="__main__": main()
