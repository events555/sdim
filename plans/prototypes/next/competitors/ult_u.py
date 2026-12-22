import sys,time,numpy as np,stim
sys.path.insert(0,'/home/user/aly-nasrallah/ultsim'); sys.dont_write_bytecode=True
import ultsim as u
u.set_threads(int(sys.argv[1])); O='/tmp/claude-0/s/406379194471/scratchpad/meas/ult/'
def best(f,cap=2.5):
    f(); T=[]; e=time.perf_counter()+cap
    while len(T)<3 or (len(T)<25 and time.perf_counter()<e): t=time.perf_counter(); f(); T.append(time.perf_counter()-t)
    return 1e3*float(np.median(T))
for name in sys.argv[2:]:
    sc=stim.Circuit(open(O+name+'.stim').read()); c=u.Circuit.from_stim(sc); n=sc.num_qubits; r={}
    r['ultsim one']=best(lambda:u.simulate(c,symbolic=False))
    r['ultsim symbolic+1000']=best(lambda:u.simulate(c).sample(1000,seed=1))
    if 'surf' in name or 'rep' in name: 
        x=u.simulate(c); r['ultsim +100k']=best(lambda:[x.sample(1000,seed=k) for k in range(100)],1)
    def one(): s=stim.TableauSimulator(); s.do(sc)
    if int(sys.argv[1])==1:
        r['stim one']=best(one); r['stim 1000']=best(lambda:sc.compile_sampler().sample(1000))
        if 'surf' in name or 'rep' in name: r['stim 100k']=best(lambda:sc.compile_sampler().sample(100000),1)
    print(name,n,'|',' | '.join(f'{k} {v:.3f}' for k,v in r.items()),flush=True)
