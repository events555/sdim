import sys,numpy as np,clifft
t='\n'.join(l for l in open(sys.argv[1]).read().splitlines() if not l.startswith('OUTPUT_QUBITS'))
p=clifft.compile(t,normalize_syndromes=True); N=6_000_000; d=np.asarray(clifft.sample(p,N,seed=11).detectors); k=(d.astype(int)<<np.arange(d.shape[1])).sum(1); print('clifft',N,np.bincount(k,minlength=8).tolist())
