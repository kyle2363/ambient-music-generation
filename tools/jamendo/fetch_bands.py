"""Download N random tracks (distinct artists) per similarity band from ranked.tsv. Usage: python -X utf8 fetch_bands.py data/jamendo_meta OUT N"""
import csv,json,os,random,sys,urllib.request
d,out,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); os.makedirs(out,exist_ok=True)
meta={int(t["id"]):t for t in json.load(open(d+"/jamendo_meta.json"))}
rows=list(csv.DictReader(open(d+"/ranked.tsv",encoding="utf8"),delimiter="\t"))
bands=[(0.80,1.0),(0.75,0.80),(0.70,0.75),(0.65,0.70),(0.60,0.65),(0.55,0.60)]
rng=random.Random(5); man=open(out+"/manifest.tsv","w",encoding="utf8")
for lo,hi in bands:
    pool=[r for r in rows if lo<=float(r["sim"])<hi and 150<=int(r["duration"])<=900]; rng.shuffle(pool); seen=set(); k=0
    for r in pool:
        if r["artist_id"] in seen: continue
        seen.add(r["artist_id"]); t=meta[int(r["id"])]
        dest=f"{out}/{int(lo*100)}-{int(hi*100)}_{r['id']}.mp3"
        try: urllib.request.urlretrieve(t["audiodownload"],dest)
        except Exception as e: print("skip",r["id"],e); continue
        man.write("\t".join([f"{lo:.2f}-{hi:.2f}",r["sim"],r["id"],r["artist"],r["title"],r["license"]])+"\n"); man.flush()
        print(f"[{lo:.2f}-{hi:.2f}] {r['sim']} {int(r['duration'])//60}:{int(r['duration'])%60:02d} {r['artist'][:20]:20s} {r['title'][:45]}",flush=True)
        k+=1
        if k>=n: break
