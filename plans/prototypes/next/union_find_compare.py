import sys,time,json,hashlib,statistics,random,numpy as np
root,seed=sys.argv[1],int(sys.argv[2]); B='/tmp/claude-0/s/406379194471/scratchpad/s15f/benchmarks'
sys.path[:0]=[root+'/shepherd/src']; sys.path+=[B+'/compare',B+'/compare/adapters']
from circuits import Spec,build
from sdim_adapter import to_sdim
from sdim.dem import DetectorErrorModel,ErrorMechanism
from shepherd.decoders import union_find as U
import shepherd; assert shepherd.__file__.startswith(root),shepherd.__file__
def go(name,dem,shots,timed=True,**kw):
    dec=U.QuditUnionFindDecoder(**kw).compile_decoder_for_dem(dem); x,o=dem.compile_sampler(seed,dtype="auto").sample(shots)[:2]; x=np.ascontiguousarray(x)
    try: p=dec.decode_shots(x)
    except Exception as e: print(json.dumps(dict(cell=name,err=type(e).__name__+str(e)[:80])),flush=True); return
    st={k:repr(np.asarray(getattr(dec,k)).tolist() if getattr(dec,k,None) is not None else None)[:4000] for k in ('last_sparse_rows','last_sparse_fill','last_dense_fallbacks') if hasattr(dec,k)}
    r=dict(cell=name,pred=hashlib.sha256(np.asarray(p).astype(np.int64).tobytes()).hexdigest()[:12],stats=hashlib.md5(json.dumps(st).encode()).hexdigest()[:8],fails=int((np.asarray(p)!=o).any(1).sum()),fired=int((x!=0).sum()))
    if timed:
        a=[]
        for _ in range(3): t=time.perf_counter(); dec.decode_shots(x); a.append((time.perf_counter()-t)/shots*1e6)
        r['us']=round(statistics.median(a),2)
    print(json.dumps(r),flush=True)
t0=time.time()
for q in (2,3,5,7,65537,2147483629):
    for d,p,n,sh in ((3,.01,'dep',20000),(5,.01,'dep',5000),(7,.005,'dep',2000),(11,.001,'dep',4000),(11,.005,'dep',300),(5,.01,'biased',3000)):
        try: ir=build(Spec(family="surface",L=d,d=q,noise=n,p=p))
        except TypeError: ir=build(Spec("surface",d,q,noise=n,p=p))
        go(f'q{q} d{d} p{p} {n}',DetectorErrorModel.from_circuit(to_sdim(ir)),sh)
rng=random.Random(seed); h=[]
for i in range(400):
    q=rng.choice([2,3,5,7,65537,2147483629]); nd=rng.randint(2,30); no=rng.randint(1,3); m=[]
    for _ in range(rng.randint(3,70)):
        g=[]
        for _ in range(rng.choice([1,1,1,2,2,3])):
            v={t:rng.randrange(1,q) for t in rng.sample(range(nd),min(nd,rng.choice([1,2,2,2,2]+([3] if rng.random()<.05 else []))))}
            for o in range(no):
                if rng.random()<.25: v[nd+o]=rng.randrange(1,q)
            g.append(v)
        m.append(ErrorMechanism(rng.choice([.001,.02,.1,.25]),g,'x'))
    go(f'rnd{i} q{q}',DetectorErrorModel(q,nd,no,m),300,False)
print(json.dumps(dict(cell='time',s=round(time.time()-t0))))
