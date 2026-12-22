import sys,time,collections,math,numpy as np,stim
from sdim.stim_io import from_stim
import sdim.dem as D
def rd(x): return x[0] if isinstance(x,tuple) else x
for d,p in ((5,1e-3),(11,1e-3),(21,1e-3)):
    kw=dict(after_clifford_depolarization=p,before_round_data_depolarization=p,before_measure_flip_probability=p,after_reset_flip_probability=p)
    c=rd(from_stim(str(stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=d,**kw))))
    m=D.DetectorErrorModel.from_circuit(c)
    if d==5: print([a for a in dir(m) if not a.startswith('_')][:30]); e=m.errors[0] if hasattr(m,'errors') else m.mechanisms[0]; print(type(e),[a for a in dir(e) if not a.startswith('_')])
    errs=m.errors if hasattr(m,'errors') else m.mechanisms
    rank=collections.Counter(); merged={}; cand=0; ev_all=ev_nz=ev_mix=0.; sw=fw=0.; rows=0; tg=0
    for e in errs:
        gens=[frozenset((g if not isinstance(g,dict) else g).items() if isinstance(g,dict) else g) for g in e.generators]
        gens=[frozenset(t if not isinstance(t,tuple) else t[0] if len(t)==2 else t for t in g) for g in gens]
        # reduce to independent rows over GF(2)
        basis=[]
        for g in gens:
            v=g
            for b in basis:
                if min(b) in v: v=v^b
            if v: basis.append(v)
        r=len(basis)
        if not r: continue
        rank[r]+=1; pi=e.probability; lam=-math.log1p(-pi); h=2**r; cand+=h-1; rows+=r; tg+=len(frozenset().union(*basis))
        ev_all+=lam; ev_nz+=lam*(h-1)/h; ev_mix+=lam/2 if r==1 else lam
        els=[frozenset()]
        for b in basis: els+= [x^b for x in els]
        fw+=lam/h*sum(map(len,els)); sw+=lam*sum(map(len,basis))/2
        for x in els[1:]: merged[x]=merged.get(x,0)+lam/h
    print(f'd={d} mechanisms {sum(rank.values())} by rank {dict(rank)}, elements {cand}, merged {len(merged)}; events/shot: without zero {ev_nz:.2f}, spans with zero, rank 1 without {ev_mix:.2f}; targets per event: merged {fw/ev_nz:.2f}, xor of generators {sw/ev_mix:.2f}; generator rows {rows}, distinct targets {tg}')
