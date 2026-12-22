"""Random noisy T gate circuits: model, seeded rows, post-selection and fired lists. One hash per circuit, to compare two builds."""
import sys,random,hashlib,numpy as np
from sdim import magic, Circuit
from sdim.stim_io import from_stim
a,b,force=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='1'
if force and hasattr(magic,'_LANE_SHOTS'): magic._LANE_SHOTS=0
def text2(r):
    """q = 2: a prepared state, diagonal layers with noise, most of them undone, X measurements."""
    n=r.randint(1,9); pick=lambda k:r.sample(range(n),min(n,k)); L=[f"RX {' '.join(map(str,range(n)))}"]; done=[]
    for _ in range(r.randint(1,14)):
        k=r.random()
        if k<.4: q=pick(r.randint(1,3)); g=r.choice(["T","T_DAG"]); L.append(f"{g} {' '.join(map(str,q))}"); done.append((g,q))
        elif k<.55 and n>1: q=pick(2); L.append(f"CZ {q[0]} {q[1]}"); done.append(("CZ",q))
        elif k<.7 and n>1: q=pick(r.randint(2,3)); g=r.choice(["TPP","TPP_DAG"]); L.append(f"{g} {'*'.join('Z%d'%i for i in q)}"); done.append((g,q))
        elif k<.8: q=pick(2); L.append(f"S {' '.join(map(str,q))}"); done.append(("S",q))
        for _ in range(r.randint(0,2)):
            p=r.choice([.001,.01,.05,.2,.5]); g=r.choice(["X_ERROR","Z_ERROR","Y_ERROR","DEPOLARIZE1","DEPOLARIZE2"])
            if g=="DEPOLARIZE2":
                if n>1: q=pick(2); L.append(f"{g}({p}) {q[0]} {q[1]}")
            else: L.append(f"{g}({p}) {' '.join(map(str,pick(r.randint(1,3))))}")
    inv={"T":"T_DAG","T_DAG":"T","TPP":"TPP_DAG","TPP_DAG":"TPP","S":"S_DAG","CZ":"CZ"}
    for g,q in reversed(done):
        h=inv[g]; L.append(f"{h} {'*'.join('Z%d'%i for i in q) if 'PP' in g else ' '.join(map(str,q))}")
        if r.random()<.3: L.append(f"X_ERROR({r.choice([.002,.03])}) {r.randrange(n)}")
    L.append(f"MX {' '.join(map(str,range(n)))}"); nd=r.randint(0,n)
    for i in range(n): L.append(f"DETECTOR rec[-{i+1}]" if i<nd else f"OBSERVABLE_INCLUDE({i-nd}) rec[-{i+1}]")
    return from_stim("\n".join(L)+"\n")
def oddq(r,q):
    n=r.randint(1,5); c=Circuit(n,q); done=[]
    for i in range(n): c.add_gate("H",i)
    for _ in range(r.randint(1,9)):
        k=r.random()
        if k<.5: g=r.choice(["T","T_INV"]); i=r.randrange(n); c.add_gate(g,i); done.append((g,i,None))
        elif n>1: i,j=r.sample(range(n),2); c.add_gate("CZ",i,j); done.append(("CZ",i,j))
        for _ in range(r.randint(0,2)): c.add_gate("N1",r.randrange(n),prob=r.choice([.001,.02,.3]),noise_channel=r.choice(["d","f","p"]))
    for g,i,j in reversed(done):
        if g=="CZ": c.add_gate("CZ_INV",i,j)
        else: c.add_gate({"T":"T_INV","T_INV":"T"}[g],i)
        if r.random()<.3: c.add_gate("N1",r.randrange(n),prob=.03,noise_channel="d")
    for i in range(n): c.add_gate("H_INV",i)
    c.add_gate("M",list(range(n))); nd=r.randint(0,n-1) if n>1 else 0
    for i in range(nd): c.add_gate("DETECTOR",expr=f"rec[-{i+1}]" if r.random()<.7 or i==0 else f"rec[-{i+1}] + rec[-{i}]")
    c.add_gate("LOGICAL_OBSERVABLE",expr=f"rec[-{n}]")
    return c
def h(x):
    if isinstance(x,np.ndarray): return (x.dtype.str,x.shape,hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest())
    if isinstance(x,(tuple,list)): return [h(y) for y in x]
    if hasattr(x,'indices') and hasattr(x,'indptr'): return [h(np.asarray(x.indices)),h(np.asarray(x.indptr))]
    return repr(x)
ok=0
for seed in range(a,b):
    r=random.Random(seed); log=[]; q=r.choice([2,2,2,3,5,7])
    def T(name,f):
        try: v=f(); log.append((name,h(v))); return v
        except Exception as e: log.append((name,type(e).__name__,str(e)))
    c=text2(r) if q==2 else oddq(r,q)
    m=T('model',lambda:magic.model(c,merge=r.choice([False,True,None])) if r.random()<.3 else magic.model(c))
    log=[(x if x[0]!='model' or len(x)==3 else ('model',)) for x in log]
    if m is not None:
        ok+=1; T('dem',lambda:str(magic.to_dem(c))); T('mech',lambda:m.num_mechanisms)
        for _ in range(2):
            s=magic.compile_sampler(m,seed=r.randrange(2**31),**({'dtype':np.int64} if r.random()<.3 else {})); nd=s.num_detectors
            for _ in range(r.randint(2,6)):
                n=r.choice([1,7,256,257,1000,4096,9001,20000]); kw={}
                k=r.random()
                if k<.3: kw['bit_packed']=True
                elif k<.6 and nd: kw['postselect']=sorted(r.sample(range(nd),r.randint(1,nd)))
                elif k<.7: kw['return_fired']=True
                if r.random()<.3: kw['threads']=r.choice([1,2])
                T(('sample',n,sorted(kw)),lambda:s.sample(n,**kw))
    if len(sys.argv)>4: [print('   ',repr(e)[:260]) for e in log]
    print(seed,q,hashlib.sha256(repr(log).encode()).hexdigest()[:12],len(log),sum(len(x)==3 and isinstance(x[1],str) and x[1].endswith('Error') for x in log),flush=True)
print('models',ok)
