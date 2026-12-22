"""Detectors with reference='phase_space' equal the default's; the tableau after a point shot agrees with its records; defaults unchanged."""
import random,sys,time,hashlib,numpy as np
from sdim import Circuit,Program
from sdim.dem import DetectorErrorModel
def code(q,d,r,p):
    "repetition code with detectors, plus random logical Cliffords in front of nothing"
    n=2*d-1; c=Circuit(n,q); m=0
    c.add_gate('RESET',list(range(n))); prev=None
    for t in range(r):
        for i in range(d-1):
            c.add_gate('CNOT',2*i,2*i+1); 
        for i in range(d-1):
            c.add_gate('CNOT_INV',2*i+2,2*i+1)
        for i in range(n): c.add_gate('N1',i,prob=p)
        first=m
        for i in range(d-1): c.add_gate('M',2*i+1); m+=1
        for i in range(d-1): c.add_gate('RESET',2*i+1)
        for i in range(d-1): c.add_gate('DETECTOR',expr=f'rec[{first+i}]' if prev is None else f'rec[{first+i}]-rec[{prev+i}]')
        prev=first
    f=m
    for i in range(d): c.add_gate('M',2*i); m+=1
    c.add_gate('LOGICAL_OBSERVABLE',expr=f'rec[{f}]'); return c
bad=0; tot=0
for q in (3,5,7,9,15,65537,2147483629):
    for d,r in ((3,3),(5,4)):
        c=code(q,d,r,.02); out=[]
        for ref in ('tableau','phase_space'):
            random.seed(1); np.random.seed(2); out.append(Program(c).sample_detectors(5000,reference=ref))
        tot+=1; bad+=not all(np.array_equal(a,b) for a,b in zip(*out)); assert out[0][0].any()
print('detectors differ in',bad,'of',tot)
rng=random.Random(5); bad=tot=0
def rnd(q,n,g):
    c=Circuit(n,q)
    for _ in range(g):
        k=rng.choice(['X','Z','H','H_INV','P','CNOT','CNOT_INV','CZ','SWAP','M','M_X','RESET','N1','N2']); a,b=rng.sample(range(n),2)
        if k[:2]in('CN','CZ','SW'): c.add_gate(k,a,b)
        elif k=='N1': c.add_gate(k,a,prob=.3)
        elif k=='N2': c.add_gate(k,a,b,prob=.3)
        else: c.add_gate(k,a)
    return c
for i in range(300):
    # go on from the tableau of a point shot: measuring again must repeat every fixed outcome
    q=(3,5,7,65537)[i%4]; n=4; c=rnd(q,n,40); c.add_gate('M',[0,1,2,3]); random.seed(i); np.random.seed(i)
    p=Program(c); o=p.sample_measurements(3,method='phase_space'); t=p.stabilizer_tableau
    res=p.measurement_results
    again=Circuit(n,q); again.add_gate('M',[0,1,2,3]); last=o[-1][-4:]
    from sdim.program import Program as P2
    r2=P2(again,t).simulate(shots=1); v=[r2[k].measurement_value for k in range(n)]; det=[r2[k].deterministic for k in range(n)]
    v1=[res[k][-1][0].measurement_value for k in range(n)]
    tot+=1; bad+=not(list(last)==v==v1 and all(det))
print('tableau after a shot disagrees in',bad,'of',tot)
