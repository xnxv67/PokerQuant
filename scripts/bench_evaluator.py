import time, numpy as np
from pokerquant.engine import eval7_compat as E
rng=np.random.default_rng(1)
for n in (10_000, 100_000, 500_000):
    idx=np.argsort(rng.random((n,52)),axis=1)[:,:7]
    r=idx//4; s=idx%4
    E.evaluate_batch(r[:1000], s[:1000])
    t0=time.time(); sc,cat=E.evaluate_batch(r,s,with_category=True); dt=time.time()-t0
    print(f"n={n:>7} {dt*1000:7.1f} ms  {n/dt/1e6:6.2f} M hands/s  min={sc.min()}")
