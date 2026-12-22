import numpy as np,pickle
from lagsim import Circuit
out=[]
for p in (3,5):
    for seed in range(6):
        c=Circuit.random(3,40,2,p,rng=np.random.default_rng(seed)); a=np.asarray(c.runAff(200000,rng=np.random.default_rng(1)))%p
        out.append((p,[(g.type.name,g.i,g.j) for g in c.gates],a.astype(np.int64)))
pickle.dump(out,open('/tmp/claude-0/s/406379194471/scratchpad/lag.pkl','wb'))
