import json,os,re,random,subprocess,sys,time,urllib.request,collections
import numpy as np
from concurrent.futures import ThreadPoolExecutor
SP=sys.argv[1]; N_CAND=int(sys.argv[2]); SR=24000; WIN=10*SR
random.seed(11)

def decode(data=None,path=None,ss=None,dur=30):
    cmd=["ffmpeg","-v","error","-nostdin"]
    if ss is not None: cmd+=["-ss",str(ss)]
    cmd+=["-i",path if path else "pipe:0","-t",str(dur),"-ac","1","-ar",str(SR),"-f","f32le","pipe:1"]
    p=subprocess.run(cmd,input=data,capture_output=True,timeout=120)
    return np.frombuffer(p.stdout,dtype=np.float32)

def windows(w,k=3):
    if len(w)<WIN: return None
    if len(w)>=k*WIN: return [w[i*WIN:(i+1)*WIN] for i in range(k)]
    n=len(w)//WIN; return [w[i*WIN:(i+1)*WIN] for i in range(n)]

def duration(path):
    p=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",path],capture_output=True,text=True)
    try: return float(p.stdout.strip())
    except: return 0

# ---- references
bad=re.compile(r"slowed|sped up|rain|reverb|nightcore|loop|mix|best of|pre-save|demo|soon|teaser|this (july|friday|summer)|new music|remix|intro",re.I)
refs=collections.defaultdict(list)
for root,_,fs in os.walk("train_data"):
    for f in fs:
        if bad.search(f): continue
        for a,pat in (("antent",r"^antent - "),("diedlonely",r"^\.diedlonely - "),("oneheart",r"^øneheart - ")):
            if re.search(pat,f,re.I): refs[a].append(os.path.join(root,f))
for a in refs:
    refs[a]=sorted(set(refs[a])); random.shuffle(refs[a]); refs[a]=refs[a][:15]
    print(a,len(refs[a]),"reference tracks",flush=True)

# ---- candidates
T=[t for t in json.load(open(SP+"/jamendo_meta.json")) if t["audiodownload_allowed"] and t["audiodownload"] and 150<=t["duration"]<=1500]
random.shuffle(T); per=collections.Counter(); cands=[]
for t in T:
    if per[t["artist_id"]]<3: per[t["artist_id"]]+=1; cands.append(t)
    if len(cands)>=N_CAND: break
print("candidates",len(cands),"artists",len(per),flush=True)

def fetch_cand(t):
    for a in range(3):
        try:
            req=urllib.request.Request(t["audiodownload"],headers={"Range":"bytes=0-0"})
            r=urllib.request.urlopen(req,timeout=60); cr=r.headers.get("Content-Range","")
            size=int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length",0))
            start=int(size*0.4); end=min(size-1,start+1_100_000)
            req=urllib.request.Request(t["audiodownload"],headers={"Range":f"bytes={start}-{end}"})
            data=urllib.request.urlopen(req,timeout=120).read()
            w=decode(data=data,dur=40)[SR//2:]
            ws=windows(w)
            if ws: return ("jam",t["id"],ws)
            return None
        except Exception as e: time.sleep(1.5)
    return None
def prep_ref(item):
    a,p=item
    d=duration(p)
    if d<40: return None
    w=decode(path=p,ss=max(5,d*0.3),dur=32); ws=windows(w)
    return ("ref",a+"|"+p,ws) if ws else None
def prep_local(p):
    d=duration(p); w=decode(path=p,ss=d*0.4,dur=32); ws=windows(w)
    return ("loc",p.replace("\\","/"),ws) if ws else None

locs=[os.path.join(r,f) for r,_,fs in os.walk("data/jamendo_samples") for f in fs if f.endswith(".mp3")]
jobs=[(prep_ref,(a,p)) for a in refs for p in refs[a]]+[(prep_local,p) for p in locs]+[(fetch_cand,t) for t in cands]

import torch
from muq import MuQMuLan
dev="cuda" if torch.cuda.is_available() else "cpu"
print("device",dev,flush=True)
model=MuQMuLan.from_pretrained("OpenMuQ/MuQ-MuLan-large",revision="2e01c796b71dca71b45251384c04cd7b237c9020").to(dev).eval()
out=[]; t0=time.time(); buf=[]
def flush():
    global buf
    if not buf: return
    flat=[w for _,_,ws in buf for w in ws]
    with torch.no_grad(): e=model(wavs=torch.from_numpy(np.stack(flat)).to(dev)).float().cpu().numpy()
    i=0
    for kind,key,ws in buf:
        v=e[i:i+len(ws)].mean(0); i+=len(ws); out.append((kind,key,v/np.linalg.norm(v)))
    buf=[]
with ThreadPoolExecutor(12) as ex:
    futs=[ex.submit(fn,arg) for fn,arg in jobs]
    for k,f in enumerate(futs):
        r=f.result()
        if r: buf.append(r)
        if len(buf)>=12: flush()
        if k%100==0: print(k,"/",len(jobs),round(time.time()-t0),"s",flush=True)
flush()
kinds=np.array([o[0] for o in out]); keys=np.array([o[1] for o in out]); V=np.stack([o[2] for o in out])
np.savez(SP+"/pilot_emb.npz",kinds=kinds,keys=keys,V=V)
print("saved",V.shape,round(time.time()-t0),"s")
