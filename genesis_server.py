"""Genesis Hub API; text generation, public search, and local trained visual engines."""
import importlib.util, os, re, tempfile, threading
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from genesis.model_store import BASE, REVISION, MODEL_LABEL, latest_checkpoint, metadata
from genesis.genesis_profile import format_prompt

ROOT=Path(__file__).resolve().parent
MODEL_ROOT=Path(os.environ.get("VZYN_MODEL_DIR",str(ROOT/"models")))
ROOTS = [MODEL_ROOT/"genesis-1b"] if BASE.endswith("1b") else [MODEL_ROOT/"genesis-aligned",MODEL_ROOT/"genesis-chat",MODEL_ROOT/"genesis-v3",MODEL_ROOT/"vzyn-pt"]
VISUAL={k:MODEL_ROOT/f"genesis-{k}.pt" for k in ("image","video")}
API_KEY=os.environ.get("VZYN_API_KEY","")
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
app=FastAPI(title="VZYN Genesis")
app.add_middleware(CORSMiddleware,allow_origins=["https://smarianasouzadasilva96-stack.github.io","http://127.0.0.1:8000","http://localhost:8000"],allow_methods=["GET","POST"],allow_headers=["Content-Type","X-VZYN-Key"])
lock=threading.Lock()
loaded=None
def auth(x_vzyn_key:str|None=Header(default=None)):
    if API_KEY:
        import hmac
        if not hmac.compare_digest(x_vzyn_key or "",API_KEY): raise HTTPException(401,"Chave do servidor inválida.")

def active():
    for root in ROOTS:
        ck=latest_checkpoint(root)
        if ck: return ck,metadata(ck)
    return None,None

@app.get("/api/status",dependencies=[Depends(auth)])
def status():
    ck,m=active()
    return {"device":DEVICE,"version":"3","model_name":MODEL_LABEL,"pt":{"available":bool(ck),"steps":m.get("steps",0) if m else 0,"tokens":m.get("tokens_processed",0) if m else 0,
             "dialogue":m.get("kind") in ("portuguese_instruction","portuguese_preference") if m else False,"dialogue_steps":m.get("dialogue_steps",0) if m else 0,"validation_loss":m.get("validation_loss") if m else None},
             "research":importlib.util.find_spec("ddgs") is not None,"visual":{k:v.is_file() for k,v in VISUAL.items()}}

class TextRequest(BaseModel):
    model:str="pt"
    mode:Literal["chat","code","reason","sft","dpo","redteam"]="chat"
    prompt:str=Field(min_length=1,max_length=16000)
    max_tokens:int=Field(default=128,ge=1,le=512)
    temperature:float=Field(default=.7,gt=0,le=2)
    top_p:float=Field(default=.9,gt=0,le=1)

@app.post("/api/generate",dependencies=[Depends(auth)])
def generate(req:TextRequest):
    global loaded
    if req.model!="pt": raise HTTPException(400,"A Genesis utiliza somente a variante PT-BR treinada.")
    ck,m=active()
    if not ck: raise HTTPException(409,"Treine ou importe um checkpoint PT-BR primeiro.")
    with lock:
        try:
            if loaded is None or loaded[0]!=str(ck):
                loaded=None
                if DEVICE=="cuda":torch.cuda.empty_cache()
                tok=AutoTokenizer.from_pretrained(BASE,revision=REVISION)
                net=AutoModelForCausalLM.from_pretrained(str(ck)).to(DEVICE).eval()
                loaded=(str(ck),tok,net)
            _,tok,net=loaded
            dialogue=m.get("kind") in ("portuguese_instruction","portuguese_preference")
            prompt=format_prompt(req.prompt,req.mode,dialogue)
            tok.truncation_side="left"
            inp=tok(prompt,return_tensors="pt",max_length=2048-req.max_tokens,truncation=True).to(DEVICE)
            with torch.inference_mode():
                ids=net.generate(**inp,max_new_tokens=req.max_tokens,do_sample=True,temperature=req.temperature,top_p=req.top_p,pad_token_id=tok.eos_token_id,repetition_penalty=1.08)
            text=tok.decode(ids[0,inp["input_ids"].shape[1]:],skip_special_tokens=True)
            if dialogue:text=text.split("Usuário:",1)[0]
            return {"text":text.strip(),"model":MODEL_LABEL,"dialogue":dialogue}
        except Exception as exc:raise HTTPException(500,f"Falha ao executar modelo: {type(exc).__name__}: {str(exc)[:250]}") from exc

class SearchRequest(BaseModel):
    query:str=Field(min_length=2,max_length=500)
    scope:Literal["web","youtube","instagram","tiktok","official"]="web"

@app.post("/api/search",dependencies=[Depends(auth)])
def search(req:SearchRequest):
    try:
        from ddgs import DDGS
    except ImportError:raise HTTPException(503,"Instale ddgs no servidor para ativar a pesquisa.")
    scopes={"web":"","youtube":" site:youtube.com","instagram":" site:instagram.com","tiktok":" site:tiktok.com","official":" fonte oficial"}
    try:
        rows=list(DDGS().text(req.query+scopes[req.scope],region="br-pt",max_results=8))
        return {"sources":[{"title":str(r.get("title","")),"url":str(r.get("href","")),"snippet":str(r.get("body",""))} for r in rows if str(r.get("href","")).startswith(("https://","http://"))]}
    except Exception as exc:raise HTTPException(502,f"Pesquisa pública indisponível: {type(exc).__name__}") from exc

class VisualRequest(BaseModel):
    kind:Literal["image","video"]
    prompt:str=Field(min_length=1,max_length=400)
    seed:int=Field(default=1234,ge=0,le=2147483647)

@app.post("/api/visual",dependencies=[Depends(auth)])
def visual(req:VisualRequest):
    ck=VISUAL[req.kind]
    if not ck.is_file():raise HTTPException(409,"Treine primeiro o motor visual próprio.")
    from genesis.visual import render_media
    suffix=".png" if req.kind=="image" else ".mp4"
    try:
        with lock:
            with tempfile.TemporaryDirectory() as d:
                dest=Path(d)/("vzyn"+suffix);render_media(ck,req.kind,req.prompt,dest,req.seed)
                return Response(dest.read_bytes(),media_type="image/png" if req.kind=="image" else "video/mp4")
    except Exception as exc:raise HTTPException(500,f"Falha no motor visual: {type(exc).__name__}: {str(exc)[:200]}") from exc

@app.get("/")
def index():return FileResponse(ROOT/"index.html")
