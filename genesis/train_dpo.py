"""Optional small DPO experiment using only your own preference pairs."""
import argparse,json,random
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
from model_store import BASE,REVISION,latest_checkpoint,metadata

def logprob(model,tok,prompt,answer,device):
    pref=tok.encode("Usuário: "+prompt+"\nVZYN:",add_special_tokens=False)[:128]
    ans=(tok.encode(" "+answer,add_special_tokens=False)+[tok.eos_token_id])[:256-len(pref)]
    x=torch.tensor([pref+ans],device=device)
    labels=x[:,1:];mask=torch.arange(labels.shape[1],device=device)>=len(pref)-1
    logits=model(input_ids=x,use_cache=False).logits[:,:-1].float()
    return (F.log_softmax(logits,dim=-1).gather(-1,labels.unsqueeze(-1)).squeeze(-1)*mask).sum()
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--output",required=True)
    p.add_argument("--pairs",default=str(Path(__file__).with_name("preferencias.jsonl")));p.add_argument("--epochs",type=int,default=2)
    a=p.parse_args();dest=Path(a.output);ck=latest_checkpoint(a.root)
    if not ck or dest.exists() or not torch.cuda.is_available() or a.epochs<1:p.error("Exige checkpoint de diálogo, GPU e novo destino.")
    info=metadata(ck)
    if info.get("kind") not in ("portuguese_instruction","portuguese_preference"):p.error("Faça SFT antes do DPO.")
    rows=[json.loads(line) for line in Path(a.pairs).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:p.error("Sem pares.")
    tok=AutoTokenizer.from_pretrained(BASE,revision=REVISION);dev="cuda"
    ref=AutoModelForCausalLM.from_pretrained(str(ck)).to(dev).eval()
    model=AutoModelForCausalLM.from_pretrained(str(ck)).to(dev).train();model.gradient_checkpointing_enable();cache=model.config.use_cache;model.config.use_cache=False
    opt=torch.optim.AdamW(model.parameters(),lr=1e-5);count=0
    for _ in range(a.epochs):
        random.Random(1234+count).shuffle(rows)
        for r in rows:
            q,c,n=r["prompt"],r["chosen"],r["rejected"]
            with torch.no_grad(): baseline=logprob(ref,tok,q,c,dev)-logprob(ref,tok,q,n,dev)
            opt.zero_grad(set_to_none=True)
            preference=logprob(model,tok,q,c,dev)-logprob(model,tok,q,n,dev)
            loss=-F.logsigmoid(.1*(preference-baseline))
            if not torch.isfinite(loss):raise RuntimeError("Loss inválida.")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();count+=1
            print(f"DPO {count} | loss={float(loss):.4f}",flush=True)
    tmp=dest.with_name(dest.name+".pending");tmp.mkdir(parents=True)
    model.config.use_cache=cache;model.save_pretrained(tmp,safe_serialization=True);tok.save_pretrained(tmp)
    info.update({"kind":"portuguese_preference","dpo_steps":count})
    (tmp/"vz_metadata.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.rename(dest)
if __name__=="__main__":main()
