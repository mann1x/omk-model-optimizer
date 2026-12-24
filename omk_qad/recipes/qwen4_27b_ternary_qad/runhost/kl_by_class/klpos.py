import numpy as np
for s in ("replay","eval"):
    P={m:np.load(f"pos/{s}.{m}.pos.npz") for m in ("final","IQ2_XXS","IQ2_M","s2800")}
    p=P["final"]; print("==",s, list(p.keys()))
    k=[x for x in ("pos","t","position") if x in p]
    if not k: continue
    pos=p[k[0]]; print("max position", pos.max(), "rows", len(np.unique(p["row"])))
    edges=[0,2048,8192,16384,32768,65536,10**9]
    for a,b in zip(edges,edges[1:]):
        m=(pos>=a)&(pos<b)
        if m.sum()==0: continue
        cells="  ".join("%s %.4f/%.3f" % (n, P[n]["klk"][m].mean(), P[n]["top1"][m].mean()) for n in P)
        print("%6d-%-6s n %7d  %s" % (a, str(b) if b<10**9 else "inf", m.sum(), cells))
