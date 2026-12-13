"""Local inference API. Only two model IDs; original weights are never written to."""
import json
import threading
from pathlib import Path
import os
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
from model_store import latest_checkpoint, metadata

BASE = "EleutherAI/pythia-160m"
REV = "step0"
ROOT = Path(__file__).resolve().parent
PT = Path(os.environ.get("VZYN_PT_MODEL", str(ROOT/"models"/"vzyn-pt"))).resolve()
app = FastAPI(title="VZYN AI Lab")
app.add_middleware(CORSMiddleware,
    allow_origins=["https://smarianasouzadasilva96-stack.github.io", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
lock = threading.Lock()
loaded = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def portuguese_metadata():
    path = latest_checkpoint(PT)
    return metadata(path) if path else None

@app.get("/api/status")
def status():
    m = portuguese_metadata()
    return {"device": device, "original": {"available":True,"revision":REV,"trained":False},
            "pt":{"available":bool(m),"steps":m["steps"] if m else 0,"tokens":m["tokens_processed"] if m else 0,
                  "validation_loss":m.get("validation_loss") if m else None,
                  "perplexity":m.get("perplexity") if m else None}}

class Request(BaseModel):
    model: str
    prompt: str = Field(min_length=1,max_length=12000)
    max_tokens: int = Field(default=80,ge=1,le=256)
    temperature: float = Field(default=0.8,gt=0,le=2)
    top_p: float = Field(default=0.9,gt=0,le=1)

@app.post("/api/generate")
def generate(req: Request):
    global loaded
    if req.model not in ("original","pt"):
        raise HTTPException(400,"Modelo inválido.")
    pt_path = latest_checkpoint(PT) if req.model == "pt" else None
    if req.model == "pt" and pt_path is None:
        raise HTTPException(409,"Treine a variante PT primeiro.")
    with lock:
        try:
            key = (req.model, str(pt_path))
            if loaded is None or loaded[0] != key:
                loaded = None
                if device == "cuda":
                    torch.cuda.empty_cache()
                tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
                model = (AutoModelForCausalLM.from_pretrained(BASE, revision=REV) if req.model == "original"
                         else AutoModelForCausalLM.from_pretrained(str(pt_path))).to(device).eval()
                loaded = (key, tok, model)
            _, tok, model = loaded
            inputs = tok(req.prompt, return_tensors="pt", truncation=True, max_length=2048-req.max_tokens).to(device)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=req.max_tokens, do_sample=True,
                    temperature=req.temperature, top_p=req.top_p, pad_token_id=tok.eos_token_id)
            return {"text":tok.decode(ids[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True),"model":req.model}
        except Exception as e:
            raise HTTPException(500, f"Erro de inferência: {type(e).__name__}: {str(e)[:300]}") from e

# Serve local UI as an alternative to the hosted UI if browser loopback is blocked.
@app.get("/")
def website():
    return FileResponse(ROOT/"index.html")
