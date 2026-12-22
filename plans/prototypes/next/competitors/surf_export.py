import os,sys,pickle
R=os.environ['SDIM_REPO']; sys.path[:0]=[R+'/benchmarks/compare',R+'/benchmarks',R]
import importlib; circuits=importlib.import_module('compare.circuits')
out={}
for L,q in ((5,3),(11,3),(21,3),(21,65537)):
    c=circuits.build(circuits.Spec('surface',L,q,noise='none')); ops=[]
    for o in c.ops:
        if o.name in('DETECTOR','OBSERVABLE'): continue
        w=2 if o.name.startswith('CX') else 1
        for i in range(0,len(o.targets),w): ops.append((o.name,*o.targets[i:i+w]))
    out[L,q]=(c.num_qudits,ops); print(L,q,c.num_qudits,len(ops),sorted({o[0] for o in ops}))
pickle.dump(out,open('/tmp/claude-0/s/406379194471/scratchpad/meas/surf.pkl','wb'))
