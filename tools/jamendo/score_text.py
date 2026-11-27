"""Rescore with audio negatives + MuQ-MuLan text prompts. Usage: <muq python> -X utf8 score_text.py data/jamendo_meta NEG_IDS(comma)"""
import json,sys
import numpy as np,torch
from muq import MuQMuLan
d=sys.argv[1]; neg_ids=set(sys.argv[2].split(","))
z=np.load(d+"/pilot_emb.npz",allow_pickle=True); kinds,keys,V=z["kinds"],z["keys"],z["V"]
meta={str(t["id"]):t for t in json.load(open(d+"/jamendo_meta.json"))}
dev="cuda" if torch.cuda.is_available() else "cpu"
m=MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large",revision="2e01c796b71dca71b45251384c04cd7b237c9020").to(dev).eval()
P={"notes":["slow ambient piano melody with soft pads, gentle notes, dreamy and emotional",
            "soft ambient synth with a slow simple melody and warm reverb, no drums"],
   "drums":["drums, beat, percussion, rhythmic groove","lofi hip hop beat with drums"],
   "drone":["static drone, one sustained tone, no melody, no notes","dark ambient drone, constant low rumble"]}
T={}
with torch.no_grad():
    for k,txt in P.items():
        e=m(texts=txt).float().cpu().numpy(); e/=np.linalg.norm(e,axis=1,keepdims=True); T[k]=e
cent=[]
for a in ("antent","diedlonely","oneheart"):
    mk=np.array([k.split("|")[0]==a for k in keys])&(kinds=="ref"); c=V[mk].mean(0); cent.append(c/np.linalg.norm(c))
tgt=np.mean(cent,0); tgt/=np.linalg.norm(tgt)
jam=kinds=="jam"; jid=np.array([str(k) for k in keys])
negm=np.isin(jid,list(neg_ids))&jam
comp={"audio":V@tgt,
      "notes":(V@T["notes"].T).max(1),
      "drums":(V@T["drums"].T).max(1),
      "drone":(V@T["drone"].T).max(1),
      "negaud":(V@V[negm].T).max(1) if negm.any() else np.zeros(len(V))}
# exclude the negatives themselves from self-similarity: set their negaud to mean-ish
zs={}
for k,v in comp.items():
    base=v[jam]; zs[k]=(v-base.mean())/base.std()
score=zs["audio"]+zs["notes"]-zs["drums"]-zs["drone"]-0.7*zs["negaud"]
old=np.where(jam)[0][np.argsort(-comp["audio"][jam])]; oldrank={int(keys[i]):r+1 for r,i in enumerate(old)}
# sanity: do text prompts see the drums tracks / references?
ref=kinds=="ref"
print("z-scores (mean over refs | over neg tracks | over all candidates=0):")
for k in ("notes","drums","drone"): print(f"  {k:6s} refs {zs[k][ref].mean():+.2f}   neg-tracks {zs[k][negm].mean():+.2f}")
print("\nNEW TOP 20 (old audio-only rank in brackets)")
idx=[i for i in np.argsort(-score) if jam[i]]
for r,i in enumerate(idx[:20],1):
    t=meta[str(keys[i])]
    print(f"{r:2d} [{oldrank[int(keys[i])]:3d}] sc={score[i]:+.2f} aud={comp['audio'][i]:.2f} notes={zs['notes'][i]:+.1f} drm={zs['drums'][i]:+.1f} drn={zs['drone'][i]:+.1f} {keys[i]} {t['artist_name'][:16]} - {t['name'][:38]}")
print("\nOLD TOP 12 -> new rank")
for r,i in enumerate(old[:12],1):
    print(f"  old {r:2d} {keys[i]} -> new {1+idx.index(i):3d}  {meta[str(keys[i])]['name'][:40]}")
np.save(d+"/score_text.npy",np.stack([score]))
