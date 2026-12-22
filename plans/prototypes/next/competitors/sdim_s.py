import pickle,time,numpy as np
from sdim import Circuit,Program
for (L,q),(n,ops) in pickle.load(open('/tmp/claude-0/s/406379194471/scratchpad/meas/surf.pkl','rb')).items():
    c=Circuit(n,q)
    for o in ops: c.add_gate({'CX':'CNOT','CX_INV':'CNOT_INV','R':'RESET'}.get(o[0],o[0]),*o[1:])
    r=[]
    for shots in (1,1000):
        T=[]
        for _ in range(4):
            p=Program(c); t=time.perf_counter(); p.sample_measurements(shots); T.append(time.perf_counter()-t)
        r.append('%d shots %.1f ms (first %.1f)'%(shots,1e3*min(T[1:]),1e3*T[0]))
    t=time.perf_counter(); Program(c).simulate(shots=1,force_tableau=True); r.append('one tableau shot %.1f ms'%(1e3*(time.perf_counter()-t)))
    print('sdim   d=%d q=%d'%(L,q),*r)
