"""Rank all embedded Jamendo candidates by MuQ-MuLan similarity to the antent/.diedlonely/oneheart centroid.
Usage: <muq python> -X utf8 tools/jamendo/rank_all.py data/jamendo_meta [all_emb file]"""
import json,sys,collections
import numpy as np
d=sys.argv[1]; allf=sys.argv[2] if len(sys.argv)>2 else "all_emb.npz"
p=np.load(d+"/pilot_emb.npz",allow_pickle=True); kinds,keys,V0=p["kinds"],p["keys"],p["V"]
cent=[]
for a in ("antent","diedlonely","oneheart"):
    m=np.array([k.split("|")[0]==a for k in keys])&(kinds=="ref"); c=V0[m].mean(0); cent.append(c/np.linalg.norm(c))
tgt=np.mean(cent,0); tgt/=np.linalg.norm(tgt)
ids=[int(k) for k,kd in zip(keys,kinds) if kd=="jam"]; V=[v for v,kd in zip(V0,kinds) if kd=="jam"]
a=np.load(d+"/"+allf); ids+=[int(i) for i in a["ids"]]; V+=list(a["V"])
V=np.stack(V); ids=np.array(ids); _,u=np.unique(ids,return_index=True); ids,V=ids[u],V[u]
meta={int(t["id"]):t for t in json.load(open(d+"/jamendo_meta.json"))}
s=V@tgt; order=np.argsort(-s)
print("ranked",len(ids),"tracks; sim pcts 50/75/90/95/99:",np.round(np.percentile(s,[50,75,90,95,99]),3))
with open(d+"/ranked.tsv","w",encoding="utf8") as f:
    f.write("rank\tsim\tid\tartist_id\tartist\treleasedate\tduration\tlicense\ttags\ttitle\n")
    for r,i in enumerate(order,1):
        t=meta[int(ids[i])]
        f.write("\t".join(map(str,[r,f"{s[i]:.4f}",t["id"],t["artist_id"],t["artist_name"],t["releasedate"],t["duration"],t["license_ccurl"].split("licenses/")[-1],",".join(t["_tags"]),t["name"].replace("\t"," ")]))+"\n")
print("\nTOP 30")
for r,i in enumerate(order[:30],1):
    t=meta[int(ids[i])]; print(f"{r:2d} {s[i]:.3f} {t['releasedate'][:7]} {t['duration']//60}:{t['duration']%60:02d} {t['artist_name'][:20]:20s} {t['name'][:42]}")
print("\nCUTOFF TABLE  (sim>=thr; artist cap) -> tracks / artists / hours / %CC-BY-only")
for thr in (0.60,0.65,0.70,0.75):
    sel=[i for i in order if s[i]>=thr]
    for cap in (10,25,None):
        n=collections.Counter(); keep=[]
        for i in sel:
            ar=meta[int(ids[i])]["artist_id"]
            if cap is None or n[ar]<cap: n[ar]+=1; keep.append(i)
        h=sum(meta[int(ids[i])]["duration"] for i in keep)/3600
        by=sum(meta[int(ids[i])]["license_ccurl"].endswith("/by/3.0/") for i in keep)
        print(f"  thr {thr:.2f} cap {str(cap):>4s}: {len(keep):5d} tracks {len(n):4d} artists {h:6.0f} h  CC-BY-only {by}")
top=collections.Counter(meta[int(ids[i])]["artist_name"] for i in order[:300]); print("\nmost frequent artists in top 300:",top.most_common(6))
