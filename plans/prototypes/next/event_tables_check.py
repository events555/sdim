# Own implementation of the proposed rules: alias table, count table, streams. Exact checks.
import random,math
from fractions import Fraction as Fr
M64=(1<<64)-1
def alias(ls,minb=0):
    k=len(ls); L=sum(ls); R=[(1<<64)*sum(ls[:i])//L for i in range(k+1)]; W=[R[i+1]-R[i] for i in range(k)]
    b=minb
    while 1<<b<k: b+=1
    C=1<<(64-b); w=W+[0]*((1<<b)-k); th=[0]*(1<<b); al=list(range(1<<b))
    small=[i for i,x in enumerate(w) if x<C]; large=[i for i,x in enumerate(w) if x>=C]
    while small:
        s=small.pop(); g=large[-1]; th[s]=w[s]; al[s]=g; w[g]-=C-w[s]
        if w[g]<C: large.pop(); small.append(g)
    P=[0]*(1<<b)
    for c in range(1<<b): P[c]+=th[c]; P[al[c]]+=C-th[c]
    assert all(t<C for t in th) and P[:k]==W and not any(P[k:]); return b,max(W)
r=random.Random(1); worst=0
for t in range(4000):
    k=r.choice([1,2,3,5,8,9,31,64,100]); ls=[r.choice([1,r.getrandbits(20)+1,r.getrandbits(120)+1,1<<128]) for _ in range(k)]
    b,m=alias(ls); alias(ls,1)
    if k==1: one=(b,m==1<<64)
print('alias: 4000 random tables exact; k=1 gives b, weight is 2^64:',one)
# seeding: distinct states
def mix(z):
    z=(z^(z>>30))*0xbf58476d1ce4e5b9&M64; z=(z^(z>>27))*0x94d049bb133111eb&M64; return z^(z>>31)
def key(n,start=0x1234567,g=0x9e3779b97f4a7c15): return mix((start+(n+1)*g)&M64)
rot=lambda x,k:((x<<k)|(x>>(64-k)))&M64
def lane(jb,l,D=0): 
    a=(1<<63)+(D<<61)+32*jb+4*l; return [key(a+i) for i in range(4)]
def nxt(s):
    o=(rot((s[0]+s[3])&M64,23)+s[0])&M64; t=(s[1]<<17)&M64; s[2]^=s[0]; s[3]^=s[1]; s[1]^=s[2]; s[0]^=s[3]; s[2]^=t; s[3]=rot(s[3],45); return o
# law of counts and events: two-source block, T=1024, mean 5 per tile, chi-square of (count), source share, shot bytes, neighbour correlation
Mean=5.0; c=[]; p=math.exp(-Mean); cum=p; n=0; tab=[]
while cum<1-1e-15 and n<60: tab.append(int(cum*2**64)); n+=1; p*=Mean/n; cum+=p
N=60000; cnt=[]
import bisect
shots=[0]*64; src=0; ev=0
for jb in range(N):
    st=lane(jb,0); w=nxt(st); k=bisect.bisect_right(tab,w); cnt.append(k)
    if k: sh=nxt(st); so=nxt(st); shots[(sh&1023)>>4]+=1; src+= so<0.3*2**64; ev+=1
mu=sum(cnt)/N; var=sum((x-mu)**2 for x in cnt)/N; cor=sum((cnt[i]-mu)*(cnt[i+1]-mu) for i in range(N-1))/N/var
chi=0; pn=math.exp(-Mean)
for k in range(13):
    e=N*pn; o=cnt.count(k); chi+=(o-e)**2/e; pn*=Mean/(k+1)
print('count mean %.4f var %.4f, neighbour corr %.4f (sigma %.4f), chi2 of 13 cells %.1f'%(mu,var,cor,N**-.5,chi))
print('shot chi2 of 64 cells %.1f, source share %.4f (0.3 +- %.4f)'%(sum((x-ev/64)**2/(ev/64) for x in shots),src/ev,(0.21/ev)**.5))
