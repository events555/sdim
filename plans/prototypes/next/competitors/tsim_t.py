import sys,time,numpy as np,tsim
f=sys.argv[1]; t='\n'.join(l for l in open(f).read().splitlines() if not l.startswith('OUTPUT_QUBITS')); t0=time.perf_counter(); p=tsim.Circuit(t).compile_detector_sampler(); c=time.perf_counter()-t0; T=[]
for k in range(3): t0=time.perf_counter(); p.sample(int(sys.argv[2])); T.append(time.perf_counter()-t0)
print('tsim  ',f.split('/')[-1],'compile ms %.0f'%(1e3*c),'first call s %.2f'%T[0],'us/shot after it %.1f'%(1e6*min(T[1:])/int(sys.argv[2])),'width',getattr(p,'active_width',None))
