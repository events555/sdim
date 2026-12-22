"""Random programs on Circuit objects. Prints a hash per program, to compare two builds and both modes."""
import sys,random,pickle,copy,hashlib,numpy as np,time
from sdim import Circuit,Program
from sdim.dem import DetectorErrorModel
from sdim.stim_io import to_stim
a,b=int(sys.argv[1]),int(sys.argv[2])
ONE=['I','X','X_INV','Z','Z_INV','H','H_INV','P','P_INV','M','M_X','RESET','MR','R','S','S_DAG','SQRT_Z','F']; TWO=['CNOT','CNOT_INV','CZ','CZ_INV','SWAP','CX']
def desc(o): return (o.name,o.gate_id,o.qudit_index,o.target_index,repr(o.params),type(o.qudit_index).__name__,type(o.target_index).__name__)
def run(seed):
    r=random.Random(seed); log=[]; q=r.choice([2,2,3,5,7,4,65537]); n=r.randint(1,6); cs=[Circuit(n,q)]; held=[]
    def T(f):
        try: v=f(); log.append(('ok',repr(v) if not isinstance(v,(Circuit,type(None))) else ''));return v
        except Exception as e: log.append((type(e).__name__,str(e))); return None
    def qs(c):
        k=r.random(); N=c.num_qudits
        if k<.45: return r.randrange(N)
        if k<.75: return [r.randrange(N) for _ in range(r.randint(1,5))]
        if k<.8: return np.array([r.randrange(N) for _ in range(3)])
        if k<.84: return tuple(r.randrange(N) for _ in range(2))
        if k<.88: return np.int64(r.randrange(N))
        if k<.92: return range(N)
        return r.choice([None,-1,N,N+3,1.5,'0',True,[],[0,N],[0,None],2**70])
    def gate(c,f):
        k=r.random()
        if k<.4: T(lambda:f(r.choice(ONE),qs(c)))
        elif k<.65: 
            if c.num_qudits>1 and r.random()<.7:
                x,y=r.sample(range(c.num_qudits),2); T(lambda:f(r.choice(TWO),x,y))
            else: T(lambda:f(r.choice(TWO),qs(c),qs(c)))
        elif k<.75: T(lambda:f('N1',qs(c),**r.choice([{'prob':.01},{},{'noise_channel':'f','prob':.1},{'noise_channel':'d','prob':.2},{'noise_channel':'p','prob':.2},{'probability':.1},{'prob':2}])))
        elif k<.8 and c.num_qudits>1: x,y=r.sample(range(c.num_qudits),2); T(lambda:f('N2',x,y,prob=.05))
        elif k<.84: T(lambda:f('MUL',qs(c),**r.choice([{'a':1},{'a':q-1},{'scalar':2},{}])))
        elif k<.93: 
            e=r.choice(['rec[-1]','rec[-1]+rec[-2]','rec[-1]-rec[-2]','2*rec[-1]','rec[0]','rec[-3] + 1','rec[-90]','bad','rec[-1]*rec[-2]']); T(lambda:f(r.choice(['DETECTOR','LOGICAL_OBSERVABLE']),expr=e))
        elif k<.95: T(lambda:f('FEEDBACK',f'rec[-{r.randint(1,3)}]',0,pauli=r.choice(['X','Z'])))
        else: T(lambda:f(r.choice(['NOPE','h','cnot','t','T','CCZ','']),qs(c)))
    for step in range(r.randint(5,45)):
        c=r.choice(cs); k=r.random()
        if k<.55:
            for _ in range(r.randint(1,12)): gate(c,c.add_gate)
        elif k<.6:
            for _ in range(3): gate(c,c.add_gates)
        elif k<.63:
            def bl():
                with c.building():
                    for _ in range(4): gate(c,c.add_gate)
            T(bl)
        elif k<.67 and len(c.operations)<400: m=r.choice([0,1,2,3,-1,1.5]); v=T(lambda:c*m); v is not None and isinstance(v,Circuit) and cs.append(v)
        elif k<.7 and len(cs)>1: d=r.choice(cs); v=T(lambda:c+d); isinstance(v,Circuit) and len(v.operations)<900 and cs.append(v)
        elif k<.72 and len(c.operations)<300: 
            def im(): 
                nonlocal c; c*=2
            T(im)
        elif k<.74 and len(c.operations)<300:
            def ia():
                x=c; x+=r.choice(cs)
            T(ia)
        elif k<.77: cs.append(c.copy())
        elif k<.79: cs.append(copy.deepcopy(c))
        elif k<.81: cs.append(pickle.loads(pickle.dumps(c)))
        elif k<.83: v=T(c.without_noise); isinstance(v,Circuit) and cs.append(v)
        elif k<.86 and c.operations: # edit an instruction that other circuits may share
            o=r.choice(c.operations); held.append(o); w=r.random()
            if w<.4: o.qudit_index=r.randrange(c.num_qudits)
            elif w<.6 and isinstance(o.params,dict): o.params['prob']=.125
            elif w<.8: o.params={'prob':.25} if o.name in('N1','N2') else o.params
        elif k<.89 and c.operations:
            w=r.random(); i=r.randrange(len(c.operations))
            if w<.3: del c.operations[i]
            elif w<.5: c.operations.append(r.choice(c.operations))
            elif w<.6: c.operations=c.operations[:i]
            elif w<.8: c.operations.insert(i,c.operations[0])
            else: c.operations.reverse()
        elif k<.91: v=T(lambda:Circuit.from_operation_list([[o.name,o.qudit_index] if o.target_index is None else [o.name,o.qudit_index,o.target_index] for o in c.operations if o.name in('X','H','CNOT','M')],c.num_qudits,q)); isinstance(v,Circuit) and cs.append(v)
        elif k<.94: T(lambda:str(c)); log.append(hashlib.md5(repr(c).encode()).hexdigest())
        elif k<.96: log.append([x==c for x in cs])
        elif k<.98: 
            def dem(): m=DetectorErrorModel.from_circuit(c); return hashlib.md5(repr([(x.probability,x.generators,x.source) for x in m.mechanisms]).encode()).hexdigest()
            T(dem)
        else:
            def smp(): random.seed(1); np.random.seed(1); return hashlib.md5(Program(c).sample_measurements(20).tobytes()).hexdigest()
            T(smp); T(lambda:to_stim(c))
        if len(cs)>7: cs=cs[-7:]
    for c in cs:
        log.append([desc(o) for o in c.operations]); T(lambda:str(c)); log.append((len(c.operations),c.num_qudits,c.dimension))
        ids={}; log.append([ids.setdefault(id(o),len(ids)) for d in cs for o in d.operations] if c is cs[0] else 0)
        if q!=4:
            def dem(): m=DetectorErrorModel.from_circuit(c); return hashlib.md5(repr([(x.probability,x.generators,x.source) for x in m.mechanisms]).encode()).hexdigest()
            T(dem)
        def smp(): random.seed(1); np.random.seed(1); return hashlib.md5(Program(c).sample_measurements(20).tobytes()).hexdigest()
        T(smp)
    log.append([desc(o) for o in held]); return log
t=time.time()
for s in range(a,b):
    if time.time()-t>95: break
    L=run(s); print(s,hashlib.md5(repr(L).encode()).hexdigest()[:12],len(L),sum(1 for x in L if isinstance(x,tuple) and isinstance(x[0],str) and x[0]!='ok'))
