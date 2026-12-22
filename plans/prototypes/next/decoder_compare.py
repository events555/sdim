import sys,time,json,hashlib,statistics,numpy as np
root,seed,cells=sys.argv[1],int(sys.argv[2]),sys.argv[3:]
B='/tmp/claude-0/s/406379194471/scratchpad/s15/benchmarks'; sys.argv=[sys.argv[0]]
sys.path[:0]=[root+'/shepherd/src',root+'/shepherd']; sys.path+= [B+'/compare',B+'/compare/adapters',B]
import stim,pymatching
from circuits import Spec,build,to_stim_text
from sdim_adapter import to_sdim
from sdim.dem import DetectorErrorModel
from shepherd.decoders import pymatching_binarized_qudit_syndromes as M
import sdim,shepherd
C={"d5":(dict(L=5),400000),"d11":(dict(L=11),60000),"d21":(dict(L=21),6000),"r1000":(dict(L=5,rounds=1000),2000),"biased":(dict(L=11,noise="biased"),60000),"p01":(dict(L=11,p=0.01),8000),"p02":(dict(L=7,p=0.02),20000)}
for n in cells:
    f,shots=C[n]; ir=build(Spec(**{"family":"surface","d":2,"noise":"dep","p":0.001,**f}))
    dem=DetectorErrorModel.from_circuit(to_sdim(ir)); t=time.perf_counter(); dec=M.MatchingDecoder().compile_decoder_for_dem(dem); tc=time.perf_counter()-t
    x,o=dem.compile_sampler(seed,dtype="auto").sample(shots)[:2]; x=np.ascontiguousarray(x)
    t=time.perf_counter(); dec.decode_shots(x[:16]); tf=time.perf_counter()-t
    mt=pymatching.Matching.from_detector_error_model(stim.Circuit(to_stim_text(ir)).detector_error_model(decompose_errors=True)); pk=np.packbits(x.astype(np.uint8)&1,axis=1,bitorder="little")
    for _ in range(3): p=dec.decode_shots(x)
    a=[];b=[]
    for _ in range(4):
        t=time.perf_counter(); p=dec.decode_shots(x); a.append(time.perf_counter()-t)
        t=time.perf_counter(); g=mt.decode_batch(pk,bit_packed_shots=True,bit_packed_predictions=True); b.append(time.perf_counter()-t)
    print(json.dumps(dict(cell=n,compile_ms=round(tc*1e3,2),first_ms=round(tf*1e3,2),us=round(statistics.median(a)/shots*1e6,3),pymatching_us=round(statistics.median(b)/shots*1e6,3),pred=hashlib.sha256(np.asarray(p).astype(np.int64).tobytes()).hexdigest()[:12],errors=int((np.asarray(p)[:,0]!=o[:,0]).sum()),pm_errors=int(((g[:,0]&1)!=o[:,0]).sum()),differ_pm=int((np.asarray(p)[:,0]!=(g[:,0]&1)).sum()),dets=hashlib.sha256(x.astype(np.int64).tobytes()).hexdigest()[:8])),flush=True)
