import sys,numpy as np
from sdim import magic
from sdim.stim_io import from_stim
s=magic.compile_sampler(from_stim(open(sys.argv[1]).read()),seed=11,dtype="auto"); N=6_000_000; d=np.asarray(s.sample(N)[0]); k=((d!=0).astype(int)<<np.arange(d.shape[1])).sum(1); print('sdim  ',N,np.bincount(k,minlength=8).tolist())
