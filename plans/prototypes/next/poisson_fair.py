import os,sys,time
tool,fam,L,p,noise=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]),sys.argv[5]
sys.path.insert(0,os.environ['SDIM_REPO']+'/benchmarks/compare'); sys.path.insert(0,os.environ['SDIM_REPO']+'/benchmarks/compare/adapters')
from circuits import Spec,build,to_stim_text
ir=build(Spec(fam,L,p=p,noise=noise))
if tool=='sdim':
    sys.path.insert(0,os.environ['SDIM_REPO'])
    from sdim_adapter import to_sdim
    from sdim import Program; from sdim.dem import DetectorErrorModel
    c=to_sdim(ir); s=DetectorErrorModel.from_circuit(c).compile_sampler(1,dtype='auto'); P=Program(c)
    F={'dem':lambda n:s.sample(n,bit_packed=True),'frame':lambda n:P.sample_detectors(n,dtype='auto',bit_packed=True)}
else:
    import xtim; from xtim_adapter import _sample_dem,_twirl,_export
    t=to_stim_text(ir); s=xtim.XdemSampler(_export(xtim.Circuit(t))); w=_twirl(t); k=[0]
    def sd():
        k[0]+=1; return k[0]
    F={'dem':lambda n:_sample_dem(s,n,sd(),1),'frame':lambda n:w.sample(n,seed=sd(),threads=1)}
for name,f in F.items():
    for n in (1024,16384,262144):
        f(n); r=[]
        for _ in range(9 if n<1e5 else 4):
            a=time.perf_counter(); o=f(n); r.append(time.perf_counter()-a); del o
        print(tool,name,n,'%.1f'%(min(r)/n*1e9),end=' | ')
print()
