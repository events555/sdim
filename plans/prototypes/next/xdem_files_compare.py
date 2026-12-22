"""Random xdem files: read, edited, sampled, written. One hash per file, to compare two builds and both modes."""
import sys,random,hashlib,pathlib,os,tempfile,numpy as np
from sdim import _magic_xdem as mx
a,b=int(sys.argv[1]),int(sys.argv[2])
FILES=[p.read_text() for p in sorted(pathlib.Path('/tmp/claude-0/s/406379194471/scratchpad/s14/tests/testdata/xtim/xdem').glob('*.xdem'))]
FILES=[t for t in FILES if len(t)<60000]
def rnd(r):
    nd,no,nq=r.randint(1,70),r.randint(1,4),r.randint(0,7); out=[f"xdem 1 detectors {nd} observables {no} gauge {nq} hidden {r.choice([0,0,1])} tc {r.choice([0,1,1])}"]
    if r.random()<.2: out=[]
    if out:
        for q in range(nq):
            t=sorted(r.sample(range(nd),min(nd,r.randint(0,3)))); o=[f"L{j}" for j in range(no) if r.random()<.3]
            out.append(f"axis Q{q}"+(" sign -" if r.random()<.3 else "")+(" img "+" ".join([f"D{i}" for i in t]+o) if t or o else "")+f" gauge g{q}")
    for _ in range(r.randint(0,60)):
        p=r.choice(["0.001","0.125","0.25","0.5","1","1e-3","0.3333333333333333","0",repr(r.random())])
        t=[f"D{i}" for i in r.sample(range(nd),min(nd,r.randint(0,4)))]+[f"L{j}" for j in range(no) if r.random()<.2]
        s=f"error({p}) "+" ".join(t)
        if out and nq and r.random()<.35:
            k=r.random(); qs=[f"Q{q}" for q in r.sample(range(nq),r.randint(1,min(3,nq)))]
            if k<.6: s+=" rot "+" ".join(r.choice("+-")+q for q in qs)
            elif k<.8: s+=" late "+" ".join(r.choice("+-")+q for q in qs)
            else: s+=" x "+" ".join(qs)
        out.append(s.rstrip() if r.random()<.9 else s)
    if r.random()<.3: out.append(f"detector(1,2) D{r.randrange(nd)}")
    if r.random()<.2: out.append(f"logical_observable L{r.randrange(no)}")
    return "\n".join(out)+("\n" if r.random()<.9 else "")
def edit(r,t):
    for _ in range(r.choice([0,0,0,1,2])):
        if not t: break
        i=r.randrange(len(t)); k=r.random()
        if k<.4: t=t[:i]+t[i+1:]
        elif k<.7: t=t[:i]+r.choice("0123456789DLQ+- .()#\n\tegx")+t[i:]
        else: L=t.split("\n"); r.shuffle(L) if r.random()<.2 else L.pop(r.randrange(len(L))); t="\n".join(L)
    return t
def show(x):
    if isinstance(x,np.ndarray): return (x.dtype.str,x.shape,hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest())
    if isinstance(x,tuple) and hasattr(x,'_fields'): return tuple((f,show(getattr(x,f))) for f in x._fields)
    if isinstance(x,(tuple,list)): return [type(x).__name__]+[show(y) for y in x]
    if isinstance(x,dict): return [(show(k),show(v)) for k,v in x.items()]
    if isinstance(x,float): return x.hex()
    if isinstance(x,(set,frozenset)): return (type(x).__name__,sorted(map(repr,x)))
    if hasattr(x,'to_text'): return x.to_text()
    if type(x).__module__.startswith('sdim'): return (type(x).__name__,[(k,show(v)) for k,v in sorted(vars(x).items()) if not k.startswith('_')]) if hasattr(x,'__dict__') else repr(x)
    return repr(x)
ok=0
for seed in range(a,b):
    r=random.Random(seed); t=edit(r,rnd(r) if r.random()<.8 else r.choice(FILES)); log=[]
    def T(name,f):
        try: v=f(); log.append((name,show(v))); return v
        except Exception as e: log.append((name,type(e).__name__,str(e).replace(D,''))); return None
    with tempfile.TemporaryDirectory() as D:
        kind=r.random()
        if kind<.4: m=T('read',lambda:(mx.read_xdem(t),)); 
        else:
            p=os.path.join(D,'a.xdem'); open(p,'w',newline='').write(t); lean=kind>.7
            m=T('file',lambda:(mx.XdemModel.from_file(p,sampler_only=lean),))
        if m:
            m=m[0]; ok+=1; n=r.randrange(2**31)
            ops=[('num',lambda:(m.num_axes,m.num_lines,m.num_rotating)),('late',lambda:m.late_axes),('s1',lambda:m.sample(1,seed=n)),('s',lambda:m.sample(r.choice([2,63,64,65,700]),seed=n+1)),
             ('pk',lambda:m.sample(130,seed=n,bit_packed=True)),('post',lambda:m.sample(90,seed=n,postselect=[0])),('law',lambda:m.law(sorted(r.sample(range(m.num_lines),min(m.num_lines,3))))),('law0',lambda:m.law([])),
             ('axes',lambda:list(m.axes)),('lines',lambda:[m.lines[i] for i in range(len(m.lines))]),('text',lambda:m.to_text()),('dem',lambda:str(m.to_dem())),('vg',lambda:m.virtual_gates()),('vgl',lambda:m.virtual_gate_late()),
             ('th',lambda:m.sample(300,seed=n+2,threads=2)),('exact',lambda:m.exact_law(8) if m.num_lines<=8 else None)]
            r.shuffle(ops)
            for name,f in ops[:r.randint(4,len(ops))]: T(name,f)
    print(seed,hashlib.sha256(repr(log).encode()).hexdigest()[:12],len(log),flush=True)
print('models',ok)
