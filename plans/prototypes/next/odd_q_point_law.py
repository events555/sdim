import os,sys,time,random,collections,cmath,itertools
sys.path.insert(0,os.environ['SDIM_REPO'])
import numpy as np
from sdim import Circuit, Program
import sdim; print(sdim.__file__)
q=int(sys.argv[1]); n=3
# Fit each gate's affine map from its matrix: U T_v U^dag = w^c T_Sv with T_(a,b)=w^(-ab/2) X^a Z^b
w=cmath.exp(2j*cmath.pi/q); h=pow(2,-1,q)
X=np.roll(np.eye(q),1,axis=0).astype(complex); Z=np.diag([w**k for k in range(q)])
def T(v):
    m=np.eye(1); ph=0
    for i in range(0,len(v),2):
        a,b=v[i]%q,v[i+1]%q
        m=np.kron(m,np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b)); ph+=a*b
    return m*w**((h*ph)%q)     # T symmetric ordering: X^aZ^b = w^{-ab/2} T
H=np.array([[w**(j*k) for k in range(q)] for j in range(q)])/np.sqrt(q)
P=np.diag([w**((j*(j-1)//2)%q) for j in range(q)])
CX=np.zeros((q*q,q*q))
for a in range(q):
    for b in range(q): CX[a*q+(a+b)%q,a*q+b]=1
def affine(U,k):
    cols=[];shift=[]
    for i in range(2*k):
        v=[0]*(2*k); v[i]=1; M=U@T(v)@U.conj().T
        for t in itertools.product(range(q),repeat=2*k):
            tr=np.trace(T(t).conj().T@M)/q**k
            if abs(abs(tr)-1)<1e-9:
                c=round(cmath.phase(tr)/(2*cmath.pi/q))%q; cols.append(t); shift.append(c); break
    return np.array(cols).T,np.array(shift)
# state point u=(x,p): <T_v>_u = w^(chi_u(v)), chi_u a linear form f.v ; f' = (f - shift) S^-1 ... f'(S v)=f(v)-(-shift)
def formmap(U,k):
    S,c=affine(U,k)          # U T_v U+ = w^c(v) T_Sv ; new state rho'=U rho U+ : <T_Sv>' = w^{-c(v)} <T_v>
    N=2*k; A=np.concatenate([S.T%q,np.eye(N,dtype=int)],1)%q   # solve f' S = f - c  -> S^T f'^T = (f-c)^T
    for i in range(N):
        j=next(r for r in range(i,N) if A[r,i]); A[[i,j]]=A[[j,i]]; A[i]=A[i]*pow(int(A[i,i]),-1,q)%q
        for r in range(N):
            if r!=i: A[r]=(A[r]-A[r,i]*A[i])%q
    inv=A[:,N:]; return inv,(-inv@c)%q
G={'H':(formmap(H,1),1),'P':(formmap(P,1),1),'CNOT':(formmap(CX,2),2),'X':(formmap(X,1),1),'Z':(formmap(Z,1),1)}
print({k:(g[0][0].tolist(),g[0][1].tolist()) for k,g in G.items() if k!='CNOT'})
rng=random.Random(5)
def run(ops,shots):
    r=np.random.default_rng(3); f=np.zeros((shots,2*n),dtype=np.int64)  # f[2i]=form on X part, f[2i+1]=on Z part
    f[:,0::2]=r.integers(0,q,(shots,n)); rec=[]
    for g,*t in ops:
        if g=='M':
            i=t[0]; rec.append(f[:,2*i+1].copy()); f[:,2*i]=r.integers(0,q,shots); continue
        (A,c),k=G[g]; idx=[z for i in t for z in(2*i,2*i+1)]; f[:,idx]=(f[:,idx]@A.T+c)%q
    return np.stack(rec,1)
S=40000; worst=0; out=[]
for trial in range(12):
    ops=[]
    for _ in range(25):
        g=rng.choice(['H','P','CNOT','CNOT','X','Z','H','M'])
        ops.append((g,*rng.sample(range(n),2 if g=='CNOT' else 1)))
    while sum(o[0]=='M' for o in ops)>4: ops.remove(next(o for o in ops if o[0]=='M'))
    ops.append(('M',0)); 
    a=run(ops,S)
    c=Circuit(n,q); [c.add_gate(g,*t) for g,*t in ops]
    b=np.asarray(Program(c).sample_measurements(S)); b=b.reshape(S,-1)
    if a.shape!=b.shape: print('shape',a.shape,b.shape); break
    ka,kb=collections.Counter(map(tuple,a.tolist())),collections.Counter(map(tuple,b.tolist()))
    keys=set(ka)|set(kb); chi=sum((ka[k]-kb[k])**2/(ka[k]+kb[k]) for k in keys); out.append((len(keys),set(ka)==set(kb),round(chi/max(1,len(keys)-1),2)))
print(out)
