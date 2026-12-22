import sys,time,numpy as np
from sdim import Program
from sdim.stim_io import from_stim
O='/tmp/claude-0/s/406379194471/scratchpad/meas/ult/'
def best(f,cap=2.0):
    t=time.perf_counter(); f(); a=time.perf_counter()-t; T=[]; e=time.perf_counter()+cap
    while len(T)<3 or (len(T)<25 and time.perf_counter()<e): t=time.perf_counter(); f(); T.append(time.perf_counter()-t)
    return 1e3*a,1e3*float(np.median(T))
Program(from_stim('H 0\nCX 0 1\nM 0 1\n')).sample_measurements(1,method='tableau')
for name in sys.argv[1:]:
    text=open(O+name+'.stim').read(); r={}
    c=from_stim(text); r['one, first/again']=best(lambda:Program(c).sample_measurements(1,method='tableau'))
    r['1000']=best(lambda:Program(c).sample_measurements(1000))
    if 'surf' in name or 'rep' in name: r['100k']=best(lambda:Program(c).sample_measurements(100000,dtype=np.uint8,bit_packed=True),1)
    print(name,'| sdim |',' | '.join(f'{k} {a:.3f} / {b:.3f}' for k,(a,b) in r.items()),flush=True)
