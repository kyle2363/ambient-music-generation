"""Embed every downloadable Jamendo candidate (1 MB mid-track chunk) with MuQ-MuLan. Resumable.
Usage: <muq python> -X utf8 tools/jamendo/embed_all.py data/jamendo_meta"""
import json,os,sys,time,subprocess,urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor
D=sys.argv[1]; SR=24000; WIN=10*SR
meta=[t for t in json.load(open(D+"/jamendo_meta.json")) if t["audiodownload_allowed"] and t["audiodownload"] and 150<=t["duration"]<=1500]
ids,vecs=[],[]
for f in ("pilot_emb.npz","all_emb.npz"):
    p=os.path.join(D,f)
    if os.path.exists(p):
        z=np.load(p,allow_pickle=True)
        if f=="pilot_emb.npz":
            for k,v,kd in zip(z["keys"],z["V"],z["kinds"]):
                if kd=="jam": ids.append(int(k)); vecs.append(v)
        else: ids+=[int(i) for i in z["ids"]]; vecs+=list(z["V"])
done=set(ids); todo=[t for t in meta if t["id"] not in done]
print("have",len(done),"todo",len(todo),flush=True)
def fetch(t):
    for a in range(3):
        try:
            r=urllib.request.urlopen(urllib.request.Request(t["audiodownload"],headers={"Range":"bytes=0-0"}),timeout=60)
            cr=r.headers.get("Content-Range",""); size=int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length",0))
            s=int(size*0.4); e=min(size-1,s+1_100_000)
            data=urllib.request.urlopen(urllib.request.Request(t["audiodownload"],headers={"Range":f"bytes={s}-{e}"}),timeout=120).read()
            p=subprocess.run(["ffmpeg","-v","error","-nostdin","-i","pipe:0","-t","40","-ac","1","-ar",str(SR),"-f","f32le","pipe:1"],input=data,capture_output=True,timeout=120)
            w=np.frombuffer(p.stdout,dtype=np.float32)[SR//2:]
            if len(w)>=3*WIN: return t["id"],[w[i*WIN:(i+1)*WIN] for i in range(3)]
            if len(w)>=WIN: return t["id"],[w[i*WIN:(i+1)*WIN] for i in range(len(w)//WIN)]
            return None
        except Exception: time.sleep(1.5)
    return None
import torch
from muq import MuQMuLan
m=MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large",revision="2e01c796b71dca71b45251384c04cd7b237c9020").to("cuda").eval()
new_ids,new_v,fail=[],[],0
def save():
    allids=[int(i) for i in ids if False]  # new items only; pilot ones are read from pilot_emb.npz
    np.savez(D+"/all_emb.npz",ids=np.array(new_ids),V=np.stack(new_v) if new_v else np.zeros((0,512),np.float32))
# existing all_emb entries are carried in new_* so a resume keeps them
if os.path.exists(D+"/all_emb.npz"):
    z=np.load(D+"/all_emb.npz"); new_ids=[int(i) for i in z["ids"]]; new_v=list(z["V"])
t0=time.time(); B=240
with ThreadPoolExecutor(12) as ex:
    for s in range(0,len(todo),B):
        res=[r for r in ex.map(fetch,todo[s:s+B]) if r]; fail+=len(todo[s:s+B])-len(res)
        for i in range(0,len(res),12):
            grp=res[i:i+12]; flat=[w for _,ws in grp for w in ws]
            with torch.no_grad(): e=m(wavs=torch.from_numpy(np.stack(flat)).cuda()).float().cpu().numpy()
            j=0
            for tid,ws in grp:
                v=e[j:j+len(ws)].mean(0); j+=len(ws); new_ids.append(tid); new_v.append(v/np.linalg.norm(v))
        save(); print(f"{s+len(todo[s:s+B])}/{len(todo)} embedded={len(new_ids)} fail={fail} {round(time.time()-t0)}s",flush=True)
print("done")
