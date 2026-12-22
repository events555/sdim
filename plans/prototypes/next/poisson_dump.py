import os,sys,struct,math
sys.path.insert(0,os.environ['SDIM_REPO']+'/benchmarks/compare')
from circuits import Spec,build,to_stim_text
import stim
fam,L,p,noise,out=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4],sys.argv[5]
c=stim.Circuit(to_stim_text(build(Spec(fam,L,p=p,noise=noise))))
dem=c.detector_error_model(approximate_disjoint_errors=True).flattened()
nd=dem.num_detectors
with open(out,'w') as f:
    rows=[]
    for i in dem:
        if i.type=='error':
            t=sorted((x.val if x.is_relative_detector_id() else nd+x.val) for x in i.targets_copy() if not x.is_separator())
            if t: rows.append((i.args_copy()[0],t))
    f.write(f"{nd} {dem.num_observables} {len(rows)}\n")
    for p,t in rows: f.write(f"{p!r} {len(t)} {' '.join(map(str,t))}\n")
print(nd,dem.num_observables,len(rows),'events/shot',sum(r[0] for r in rows),'distinct p',len({r[0] for r in rows}),'max symptom',max(len(r[1]) for r in rows))
