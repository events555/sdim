import sys,time,json,numpy as np,clifft
for f in sys.argv[1:]:
    t='\n'.join(l for l in open(f).read().splitlines() if not l.startswith('OUTPUT_QUBITS')); C=[];A=[];B=[]
    nd=sum(l.strip().startswith('DETECTOR') for l in t.splitlines()); N=400000
    for k in range(5):
        t0=time.perf_counter(); p=clifft.compile(t+f'\n# {k}\n',normalize_syndromes=True); C.append(time.perf_counter()-t0)
        q=clifft.compile(t+f'\n# s{k}\n',normalize_syndromes=True,postselection_mask=[1]*nd)
        t0=time.perf_counter(); clifft.sample(p,N,seed=k); A.append(time.perf_counter()-t0)
        t0=time.perf_counter(); r=clifft.sample_survivors(q,N,seed=k); B.append(time.perf_counter()-t0)
    print('clifft',f.split('/')[-1],'compile ms %.1f'%(1e3*np.median(C)),'us/shot %.3f'%(1e6*np.median(A)/N),'postselected %.3f'%(1e6*np.median(B)/N))
