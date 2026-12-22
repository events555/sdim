"""The point method at odd composite q against a separate state vector. Run with PYTHONPATH set to a checkout of single-shot-odd-q: python phase_space_composite.py CHECKOUT/tests 9"""
import sys,random,collections,math,time
import sys; sys.path.insert(0,sys.argv[1])
import _phase_space as P, _statevector as V
from sdim import Circuit,Program
def rnd(q,rng,n=2,g=14):
    c=Circuit(n,q); units=[u for u in range(1,q) if math.gcd(u,q)==1]
    for _ in range(g):
        k=rng.choice(['X','Z','H','H_INV','P','P_INV','P','H','MUL','CNOT','CNOT_INV','CZ','CZ_INV','SWAP','M','M_X','RESET','X_INV'])
        a,b=rng.sample(range(n),2)
        if k=='MUL': c.add_gate(k,a,a=rng.choice(units))
        elif k in('CNOT','CNOT_INV','CZ','CZ_INV','SWAP'): c.add_gate(k,a,b)
        else: c.add_gate(k,a)
    c.add_gate('M',list(range(n))); return c
# exact state vector with branches, own code
import numpy as np
def law(c):
    q,n=c.dimension,c.num_qudits; w=np.exp(2j*np.pi/q); st=[((),np.eye(1,q**n)[0].reshape((q,)*n).astype(complex))]
    F=np.array([[w**(j*k) for k in range(q)] for j in range(q)])/math.sqrt(q); k=np.arange(q)
    def one(U,a): 
        return [(r,np.moveaxis(np.tensordot(U,s,(1,a)),0,a)) for r,s in st]
    def meas(st,a,reset=False):
        out=[]
        for r,s in st:
            for m in range(q):
                t=np.take(s,m,a); p=(abs(t)**2).sum()
                if p>1e-12:
                    u=np.zeros_like(s); ix=[slice(None)]*n; ix[a]=0 if reset else m; u[tuple(ix)]=t; out.append((r+(m,),u))
        return out
    X=np.roll(np.eye(q),1,0); Z=np.diag(w**k); Pg=np.diag(w**((k*(k-1)//2)%q))
    for op in c.operations:
        N,a,b=op.name,op.qudit_index,op.target_index; inv=N.endswith('_INV'); B=N.removesuffix('_INV'); sg=-1 if inv else 1
        if B in('X','Z','H','P'):
            U={'X':X,'Z':Z,'H':F,'P':Pg}[B]; st=one(U.conj().T if inv else U,a)
        elif B=='MUL':
            u=int(op.params['a']); U=np.zeros((q,q)); U[(u*k)%q,k]=1; st=one(U,a)
        elif B in('CNOT','CZ','SWAP'):
            new=[]
            for r,s in st:
                if B=='SWAP': t=np.swapaxes(s,a,b)
                else:
                    s2=np.moveaxis(s,(a,b),(0,1)); t=np.empty_like(s2)
                    for i in range(q):
                        for j in range(q):
                            if B=='CNOT': t[i,(j+sg*i)%q]=s2[i,j]
                            else: t[i,j]=s2[i,j]*w**(sg*i*j)
                    t=np.moveaxis(t,(0,1),(a,b))
                new.append((r,t))
            st=new
        elif N=='M': st=meas(st,a)
        elif N=='M_X': st=one(F.conj().T,a); st=meas(st,a); st=one(F,a)
        elif N=='RESET': st=meas(st,a,True)
        else: raise SystemExit(N)
    out=collections.Counter()
    for r,s in st: out[r]+=(abs(s)**2).sum()
    return out
q=int(sys.argv[2]); rng=random.Random(q); worst=0; done=0; t0=time.time()
for i in range(400):
    if time.time()-t0>40: break
    c=rnd(q,rng)
    if sum(o.name in('M','M_X','RESET') for o in c.operations)>5: continue
    a=law(c)
    try: b=P.record_law(c,V._noise_terms)
    except ValueError: continue
    worst=max(worst,max(abs(a.get(x,0)-b.get(x,0)) for x in set(a)|set(b))); done+=1
print('q',q,'circuits',done,'largest difference',worst)
