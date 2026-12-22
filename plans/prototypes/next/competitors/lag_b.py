import numpy as np,pickle
from sdim import Circuit, Program
tot=dof=0
for p,gates,a in pickle.load(open('/tmp/claude-0/s/406379194471/scratchpad/lag.pkl','rb')):
    c=Circuit(3,p)
    for t,i,j in gates: c.add_gate(t,i) if j is None else c.add_gate(t,i,j)
    b=np.asarray(Program(c).sample_measurements(200000)); a=a.reshape(b.shape)
    w=p**np.arange(b.shape[1]); x=np.bincount(a@w,minlength=p**b.shape[1]); y=np.bincount(b@w,minlength=p**b.shape[1]); m=(x+y)>0
    chi=((x-y)[m]**2/(x+y)[m]).sum(); tot+=chi; dof+=m.sum()-1; print(p,b.shape[1],'records, outcomes',int(m.sum()),'one-sided',int(((x>0)!=(y>0)).sum()),'chi2/dof %.2f'%(chi/max(m.sum()-1,1)))
print('all: chi2 %.0f on %d'%(tot,dof))
