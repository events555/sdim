import pickle,time,numpy as np
from lagsim import AffFrame
def run(n,q,ops,shots):
    s=AffFrame(q,n,shots,rng=np.random.default_rng(1)); rec=[]
    for o in ops:
        k=o[0]
        if k=='H': s.h(o[1])
        elif k=='H_INV': s.h(o[1]); s.h(o[1]); s.h(o[1])
        elif k=='CX': s.c(o[1],o[2])
        elif k=='CX_INV': s.c_a(-1,o[1],o[2])
        elif k=='M': rec.append(s.m(o[1]))
        else: s.x_a(-s.m(o[1]),o[1])
for (L,q),(n,ops) in pickle.load(open('/tmp/claude-0/s/406379194471/scratchpad/meas/surf.pkl','rb')).items():
    r=[]
    for shots in (1,1000):
        T=[]
        for _ in range(3): t=time.perf_counter(); run(n,q,ops,shots); T.append(time.perf_counter()-t)
        r.append('%d shots %.1f ms'%(shots,1e3*min(T)))
    print('lagsim d=%d q=%d'%(L,q),*r)
