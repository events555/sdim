"""Whole-record law of Program.sample_measurements with the point engine against my own exact state vector, with noise."""
import sys,random,math,collections,itertools,time,hashlib
import numpy as np
from sdim import Circuit,Program,_backend
def exact(c,p1,p2):
    q,n=c.dimension,c.num_qudits; w=np.exp(2j*np.pi/q); k=np.arange(q)
    F=np.array([[w**(a*b) for b in range(q)] for a in range(q)])/math.sqrt(q)
    X=np.roll(np.eye(q),1,0); Z=np.diag(w**k); Pg=np.diag(w**((k*(k-1)//2)%q))
    # density matrices per record, axes: row qudits, column qudits
    r0=np.zeros((q,)*(2*n),complex); r0[(0,)*(2*n)]=1; st={():r0}
    def ap(r,U,a):
        r=np.moveaxis(np.tensordot(U,r,(1,a)),0,a); return np.moveaxis(np.tensordot(U.conj(),r,(1,n+a)),0,n+a)
    def ap2(r,U,a,b):
        U=U.reshape(q,q,q,q); r=np.moveaxis(np.tensordot(U,r,((2,3),(a,b))),(0,1),(a,b)); return np.moveaxis(np.tensordot(U.conj(),r,((2,3),(n+a,n+b))),(0,1),(n+a,n+b))
    def meas(st,a,reset):
        o={}
        for rec,r in st.items():
            for m in range(q):
                P=np.zeros((q,q)); P[0 if reset else m,m]=1; t=ap(r,P,a)
                if np.einsum(t.reshape(q**n,q**n),[0,0]).real>1e-14: o[rec+(m,)]=o.get(rec+(m,),0)+t
        return o
    paulis=[np.linalg.matrix_power(X,i)@np.linalg.matrix_power(Z,j) for i in range(q) for j in range(q)]
    for op in c.operations:
        N,a,b=op.name,op.qudit_index,op.target_index; inv=N.endswith('_INV'); B=N.removesuffix('_INV')
        if B in 'XZHP':
            U={'X':X,'Z':Z,'H':F,'P':Pg}[B]; U=U.conj().T if inv else U; st={r:ap(s,U,a) for r,s in st.items()}
        elif B in('CNOT','CZ'):
            U=np.zeros((q*q,q*q),complex); g=-1 if inv else 1
            for i in range(q):
                for j in range(q):
                    if B=='CNOT': U[i*q+(j+g*i)%q,i*q+j]=1
                    else: U[i*q+j,i*q+j]=w**(g*i*j)
            st={r:ap2(s,U,a,b) for r,s in st.items()}
        elif N=='M': st=meas(st,a,False)
        elif N=='M_X': st={r:ap(s,F,a) for r,s in meas({r:ap(s,F.conj().T,a) for r,s in st.items()},a,False).items()}
        elif N=='RESET': st=meas(st,a,True)
        elif N=='N1': st={r:(1-p1)*s+p1/(q*q-1)*sum(ap(s,P,a) for P in paulis[1:]) for r,s in st.items()}
        elif N=='N2':
            st={r:(1-p2)*s+p2/(q**4-1)*(sum(ap(ap(s,P,a),Q,b) for P in paulis for Q in paulis)-s) for r,s in st.items()}
        else: raise SystemExit(N)
    return {r:np.einsum(s.reshape(q**n,q**n),[0,0]).real for r,s in st.items()}
def rnd(q,rng,g=12):
    c=Circuit(2,q)
    for _ in range(g):
        k=rng.choice(['X','Z','H','H_INV','P','P_INV','H','CNOT','CNOT_INV','CZ','CZ_INV','M','M_X','RESET','N1','N2'] if q<7 else ['X','Z','H','H_INV','P','P_INV','H','CNOT','CZ_INV','M','N1'])
        a,b=rng.sample([0,1],2)
        if k[:2]in('CN','CZ'): c.add_gate(k,a,b)
        elif k=='N1': c.add_gate(k,a,prob=.2)
        elif k=='N2': c.add_gate(k,a,b,prob=.3)
        else: c.add_gate(k,a)
    c.add_gate('M',[0,1]); return c
q=int(sys.argv[1]); S=200000; rng=random.Random(100+q); t0=time.time(); z=[]; n=0; h=hashlib.sha256(); hf=hashlib.sha256()
for i in range(60):
    c=rnd(q,rng)
    if sum(o.name in('M','M_X','RESET') for o in c.operations)>(5 if q<7 else 3): continue
    law=exact(c,.2,.3); assert abs(sum(law.values())-1)<1e-9
    random.seed(i); np.random.seed(i); p=Program(c); o=p.sample_measurements(S,method='phase_space'); h.update(o[:2000].tobytes())
    f=Program(c).sample_measurements(S,reference='phase_space'); hf.update(f[:2000].tobytes())
    for arr,indep in ((o,True),):
        cnt=collections.Counter(map(tuple,arr.tolist())); assert set(cnt)<=set(law),"impossible record"
        big=[r for r in law if law[r]*S>=10]; rest=1-sum(law[r] for r in big)
        x=sum((cnt[r]-S*law[r])**2/(S*law[r]) for r in big); df=len(big)-1
        if rest*S>=10: x+=(S-sum(cnt[r] for r in big)-S*rest)**2/(S*rest); df+=1
        if df>0: z.append((x-df)/math.sqrt(2*df))
    n+=1
    if n==int(sys.argv[2]): break
print('q',q,'circuits',n,'chi2 z: mean %.2f largest %.2f'%(np.mean(z),max(z)),'native' if _backend._native() is not None else 'numba','bytes',h.hexdigest()[:12],hf.hexdigest()[:12],round(time.time()-t0),'s')
