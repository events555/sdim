import sys,time,numpy as np
from sdim import magic
from sdim.stim_io import from_stim
for f in sys.argv[1:]:
    t='\n'.join(l for l in open(f).read().splitlines() if not l.startswith('OUTPUT_QUBITS')); C=[];A=[];B=[]; N=400000
    for k in range(5):
        t0=time.perf_counter(); s=magic.compile_sampler(from_stim(t),seed=k,dtype="auto"); C.append(time.perf_counter()-t0)
        s.sample(1000); nd=s.sample(1)[0].shape[1]
        t0=time.perf_counter(); s.sample(N); A.append(time.perf_counter()-t0)
        t0=time.perf_counter(); s.sample(N,postselect=np.ones(nd,bool)); B.append(time.perf_counter()-t0)
    print('sdim  ',f.split('/')[-1],'read+compile ms %.1f (first %.1f)'%(1e3*np.median(C),1e3*C[0]),'us/shot %.3f'%(1e6*np.median(A)/N),'postselected %.3f'%(1e6*np.median(B)/N))
