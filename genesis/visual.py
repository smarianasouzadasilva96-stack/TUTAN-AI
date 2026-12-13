"""Small original text-conditioned diffusion network for images or short clips.
No pretrained visual weights, no image generation provider. Requires own captioned dataset.
"""
import argparse, itertools, io, json, os, random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageOps

SIZE=64
TIMESTEPS=200
FRAMES={"image":1,"video":12}

def tokens(texts, device):
    return torch.tensor([[b+1 for b in s.encode("utf-8")[:160]]+[0]*max(0,160-len(s.encode("utf-8")[:160])) for s in texts],device=device)

class Block(nn.Module):
    def __init__(self,ch,cond=128):
        super().__init__()
        self.norm=nn.GroupNorm(8,ch);self.conv=nn.Conv3d(ch,ch,3,padding=1)
        self.proj=nn.Linear(cond,ch)
        self.out=nn.Conv3d(ch,ch,3,padding=1)
    def forward(self,x,c):
        y=self.conv(F.silu(self.norm(x)))+self.proj(c)[:,:,None,None,None]
        return x+self.out(F.silu(y))

class GenesisVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.words=nn.Embedding(257,128,padding_idx=0);self.time=nn.Embedding(TIMESTEPS,128)
        self.inp=nn.Conv3d(3,32,3,padding=1);self.a=Block(32)
        self.down=nn.Conv3d(32,64,(1,4,4),stride=(1,2,2),padding=(0,1,1))
        self.b=Block(64);self.c=Block(64)
        self.up=nn.Conv3d(64,32,3,padding=1);self.d=Block(32);self.out=nn.Conv3d(32,3,3,padding=1)
    def forward(self,x,t,txt):
        cond=self.words(txt).sum(1)/(txt.ne(0).sum(1).clamp_min(1)[:,None])+self.time(t)
        skip=self.a(self.inp(x),cond)
        y=self.c(self.b(self.down(skip),cond),cond)
        y=self.up(F.interpolate(y,size=skip.shape[2:],mode="trilinear",align_corners=False))+skip
        return self.out(self.d(y,cond))

def schedule(device):
    return torch.cumprod(1-torch.linspace(0.0001,0.02,TIMESTEPS,device=device),0)

def frame_tensor(im):
    import numpy as np
    im=ImageOps.fit(im.convert("RGB"),(SIZE,SIZE))
    return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).float()/127.5-1

def read_media(path,kind):
    if kind=="image":
        with Image.open(path) as img:
            return frame_tensor(img)[:,None]
    import imageio.v3 as iio
    frames=list(itertools.islice(iio.imiter(path),120))
    if not frames: raise ValueError("Vídeo vazio")
    indexes=torch.linspace(0,len(frames)-1,FRAMES[kind]).round().long().tolist()
    return torch.stack([frame_tensor(Image.fromarray(frames[i])) for i in indexes],dim=1)

def train(args):
    manifest=Path(args.manifest)
    rows=[json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(rows)<2: raise ValueError("Inclua pelo menos dois exemplos próprios/licenciados.")
    dev="cuda" if torch.cuda.is_available() else "cpu"
    if dev!="cuda": raise RuntimeError("Use GPU para treinamento visual.")
    net=GenesisVisual().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=1e-4)
    dest=Path(args.output);start=0
    if dest.exists():
        state=torch.load(dest,map_location="cpu",weights_only=True)
        if state["kind"]!=args.kind: raise ValueError("Tipo incompatível.")
        net.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);start=state["steps"]
    if args.steps<1: raise ValueError("Etapas inválidas")
    ab=schedule(dev);rng=random.Random(1234+start);net.train()
    for step in range(start+1,start+args.steps+1):
        row=rng.choice(rows);x=read_media(manifest.parent/row["file"],args.kind)[None].to(dev)
        t=torch.randint(TIMESTEPS,(1,),device=dev);a=ab[t].view(1,1,1,1,1);noise=torch.randn_like(x)
        x_t=a.sqrt()*x+(1-a).sqrt()*noise
        opt.zero_grad(set_to_none=True);loss=F.mse_loss(net(x_t,t,tokens([row["caption"]],dev)),noise)
        if not torch.isfinite(loss): raise RuntimeError("Loss inválida")
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        if step%10==0 or step==start+1: print(f"{args.kind} {step} | loss={float(loss):.5f}",flush=True)
        if step%100==0 or step==start+args.steps:
            dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix(".pending")
            torch.save({"kind":args.kind,"steps":step,"model":net.state_dict(),"optimizer":opt.state_dict()},tmp)
            os.replace(tmp,dest)

def generate(checkpoint,kind,prompt,seed=1234):
    dev="cuda" if torch.cuda.is_available() else "cpu"
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if state["kind"]!=kind or state["steps"]<1: raise ValueError("Checkpoint visual inválido.")
    net=GenesisVisual().to(dev);net.load_state_dict(state["model"]);net.eval()
    g=torch.Generator(device=dev).manual_seed(int(seed));x=torch.randn((1,3,FRAMES[kind],SIZE,SIZE),generator=g,device=dev)
    ab=schedule(dev);txt=tokens([prompt],dev)
    ts=torch.linspace(TIMESTEPS-1,0,40,device=dev).round().long().unique_consecutive()
    with torch.inference_mode():
        for i,t in enumerate(ts):
            a=ab[t];pred=net(x,t.view(1),txt)
            x0=((x-(1-a).sqrt()*pred)/a.sqrt()).clamp(-1,1)
            if i+1==len(ts): x=x0
            else:
                ap=ab[ts[i+1]];x=ap.sqrt()*x0+(1-ap).sqrt()*pred
    return x[0].cpu().clamp(-1,1)

def render_media(checkpoint,kind,prompt,output,seed=1234):
    x=generate(checkpoint,kind,prompt,seed)
    if kind=="image":
        im=((x[:,0]+1)*127.5).round().byte().permute(1,2,0).numpy()
        Image.fromarray(im).save(output);return
    import imageio.v2 as iio
    # Generate 12 neural frames; interpolate them to 120 frames = 5 s at 24 fps.
    video=F.interpolate(x[None],size=(120,SIZE,SIZE),mode="trilinear",align_corners=True)[0]
    frames=((video+1)*127.5).round().byte().permute(1,2,3,0).numpy()
    iio.mimwrite(output,frames,fps=24,codec="libx264",pixelformat="yuv420p",macro_block_size=None)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",required=True,choices=FRAMES);p.add_argument("--manifest",required=True)
    p.add_argument("--output",required=True);p.add_argument("--steps",type=int,default=500)
    train(p.parse_args())
