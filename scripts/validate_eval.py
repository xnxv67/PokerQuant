import itertools, time
import numpy as np
from pokerquant.engine import eval7_compat as E

t0=time.time()
deck=[(r,s) for r in range(13) for s in range(4)]
print("table build", round(time.time()-t0,3),"s")

# order checks
def sc(s): return E.evaluate(s)
print("royal", sc(["Ah","Kh","Qh","Jh","Th"]))
print("wheel sf", sc(["Ah","2h","3h","4h","5h"]))
print("quads", sc(["Ah","Ad","Ac","As","Kh"]))
print("fh", sc(["Ah","Ad","Ac","Ks","Kd"]))
print("flush", sc(["Ah","Jh","9h","7h","2h"]))
print("straight", sc(["9h","8d","7c","6s","5h"]))
print("wheel", sc(["Ah","2d","3c","4s","5h"]))
print("trips", sc(["Ah","Ad","Ac","Ks","Qd"]))
print("two pair", sc(["Ah","Ad","Kc","Ks","Qd"]))
print("pair", sc(["Ah","Ad","Kc","Qs","Jd"]))
print("high", sc(["Ah","Kd","Qc","9s","7d"]))
assert sc(["Ah","Kh","Qh","Jh","Th"]) < sc(["Ah","2h","3h","4h","5h"]) < sc(["Ah","Ad","Ac","As","Kh"])
print("cat map ok", E.category_from_score(sc(["Ah","Kh","Qh","Jh","Th"])))

# exhaustive 5-card frequency check
combos = list(itertools.combinations(deck,5))
r = np.array([[c[0] for c in h] for h in combos], dtype=np.int64)
s = np.array([[c[1] for c in h] for h in combos], dtype=np.int64)
print("combos", r.shape)
t0=time.time()
cats=np.empty(len(combos),dtype=np.int64); scores=np.empty(len(combos),dtype=np.int64)
CH=400000
for i in range(0,len(combos),CH):
    sc_,ct = E.evaluate_batch(r[i:i+CH], s[i:i+CH], with_category=True)
    scores[i:i+CH]=sc_; cats[i:i+CH]=ct
print("eval time", round(time.time()-t0,2),"s ->", round(len(combos)/(time.time()-t0)), "hands/s")
names=E.CATEGORY_NAMES
got=np.bincount(cats, minlength=9)
expected=[1302540,1098240,123552,54912,10200,5108,3744,624,40]
for i,(g,e) in enumerate(zip(got,expected)):
    print(f"{names[i]:15s} got={g:8d} expected={e:8d} {'OK' if g==e else 'MISMATCH'}")
print("distinct scores", len(np.unique(scores)), "min", scores.min(), "max", scores.max())
