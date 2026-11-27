"""Rank Jamendo candidates by MuQ-MuLan similarity to the antent/.diedlonely/oneheart centroids.
Usage: <muq venv python> -X utf8 tools/jamendo/score_pilot.py data/jamendo_meta"""
import json,sys,collections
import numpy as np
d=sys.argv[1]
z=np.load(d+"/pilot_emb.npz",allow_pickle=True); kinds,keys,V=z["kinds"],z["keys"],z["V"]
meta={str(t["id"]):t for t in json.load(open(d+"/jamendo_meta.json"))}
cent={}
for a in ("antent","diedlonely","oneheart"):
    m=np.array([k.split("|")[0]==a for k in keys])&(kinds=="ref")
    if m.sum(): c=V[m].mean(0); cent[a]=c/np.linalg.norm(c); print(a,int(m.sum()),"refs")
C=np.stack(list(cent.values())); tgt=C.mean(0); tgt/=np.linalg.norm(tgt)
print("inter-artist centroid cos:",np.round(C@C.T,2).tolist())
ref=V[kinds=="ref"]; print("ref->target sim: mean %.3f  min %.3f"%((ref@tgt).mean(),(ref@tgt).min()))
s=V@tgt; smax=(V@C.T).max(1)
jam=kinds=="jam"
print("candidate sim to target: pcts 10/50/90/99 =",np.round(np.percentile(s[jam],[10,50,90,99]),3))
idx=[i for i in np.argsort(-s) if jam[i]]
def row(i):
    t=meta.get(str(keys[i]),{})
    return f"{s[i]:.3f} {keys[i]} {t.get('releasedate','')[:7]} {t.get('duration',0)//60}:{t.get('duration',0)%60:02d} {','.join(t.get('_tags',[]))[:22]:22s} {t.get('artist_name','')[:20]:20s} {t.get('name','')[:40]}"
print("\nTOP 20"); [print(row(i)) for i in idx[:20]]
print("\nBOTTOM 5"); [print(row(i)) for i in idx[-5:]]
print("\nPER TAG mean sim:",{tg:round(float(np.mean([s[i] for i in idx if tg in meta[str(keys[i])]['_tags']])),3) for tg in ("ambient","newage","meditation","ambient+relaxing")})
yr=collections.defaultdict(list)
for i in idx: yr[meta[str(keys[i])]["releasedate"][:4]].append(s[i])
print("PER YEAR mean sim:",{y:round(float(np.mean(v)),3) for y,v in sorted(yr.items())})
print("\nALREADY-HEARD samples (sim rank among all candidates)")
allj=np.sort(s[jam])
for i in np.argsort(-s):
    if kinds[i]=="loc":
        print(f"{s[i]:.3f} pct={100*np.searchsorted(allj,s[i])/len(allj):.0f} {keys[i].split('jamendo_samples/')[-1]}")
