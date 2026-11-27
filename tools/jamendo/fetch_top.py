"""Download the top-N scored Jamendo candidates as full tracks. Usage: python -X utf8 fetch_top.py data/jamendo_meta OUT_DIR N"""
import json,sys,os,urllib.request
import numpy as np
d,out,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); os.makedirs(out,exist_ok=True)
z=np.load(d+"/pilot_emb.npz",allow_pickle=True); kinds,keys,V=z["kinds"],z["keys"],z["V"]
meta={str(t["id"]):t for t in json.load(open(d+"/jamendo_meta.json"))}
cent=[]
for a in ("antent","diedlonely","oneheart"):
    m=np.array([k.split("|")[0]==a for k in keys])&(kinds=="ref"); c=V[m].mean(0); cent.append(c/np.linalg.norm(c))
tgt=np.mean(cent,0); tgt/=np.linalg.norm(tgt); s=V@tgt
idx=[i for i in np.argsort(-s) if kinds[i]=="jam"][:n]
with open(out+"/manifest.tsv","w",encoding="utf8") as m:
    for r,i in enumerate(idx,1):
        t=meta[str(keys[i])]; dest=f"{out}/{r:02d}_{t['id']}.mp3"
        urllib.request.urlretrieve(t["audiodownload"],dest)
        row=[r,f"{s[i]:.3f}",t["id"],t["releasedate"],t["duration"],t["artist_name"],t["name"],t["license_ccurl"].split("licenses/")[-1]]
        m.write("\t".join(map(str,row))+"\n")
        print(f"{r:02d} {s[i]:.3f} {t['releasedate'][:7]} {t['duration']//60}:{t['duration']%60:02d} {os.path.getsize(dest)/1e6:4.1f}MB {t['artist_name'][:20]} - {t['name'][:45]}",flush=True)
