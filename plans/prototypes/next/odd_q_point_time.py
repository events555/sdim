import os,sys,subprocess,time,random
R=os.environ['SDIM_REPO']+'/'; S=os.path.dirname(os.path.abspath(__file__))+'/'
sys.path[:0]=[R,R+'benchmarks/compare',R+'benchmarks']
import importlib
circuits=importlib.import_module('compare.circuits') if True else None
import sdim
from sdim import Circuit,Program
for L,q in ((11,3),(21,3),(21,65537)):
    c=circuits.build(circuits.Spec('surface',L,q,noise='none'))
    K={'H':0,'H_INV':1,'CX':2,'CX_INV':3,'M':4,'RESET':5,'R':5}; ops=[]; names=set()
    sc=Circuit(c.num_qudits,q)
    for o in c.ops:
        names.add(o.name)
        if o.name in('DETECTOR','OBSERVABLE'): continue
        w=2 if o.name.startswith('CX') else 1
        for i in range(0,len(o.targets),w):
            t=o.targets[i:i+w]; ops.append((K[o.name],t[0],t[1] if w==2 else 0))
            sc.add_gate({'CX':'CNOT','CX_INV':'CNOT_INV','R':'RESET'}.get(o.name,o.name),*t)
    fn=f'/tmp/pt_{L}_{q}.txt'
    with open(fn,'w') as f:
        print(c.num_qudits,q,len(ops),file=f); [print(*o,file=f) for o in ops]
        D=[d for d in c.detectors()]; print(len(D),file=f); [print(len(d),*[x for t in d for x in t],file=f) for d in D]
    print(sorted(names)); print(subprocess.run([S+'odd_q_point',fn],capture_output=True,text=True).stdout.strip())
    ts=[]
    for k in range(4):
        p=Program(sc) if k in(0,1) else p; t=time.perf_counter(); p.simulate(shots=1,force_tableau=True); ts.append(time.perf_counter()-t)
    print('  sdim tableau shot ms: fresh program',['%.1f'%(1e3*x) for x in ts[:2]],'again',['%.1f'%(1e3*x) for x in ts[2:]])
