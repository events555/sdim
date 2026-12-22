import numpy as np,sys
np.seterr(over='ignore'); U=np.uint64
def mix(z):
    z=(z^(z>>U(30)))*U(0xbf58476d1ce4e5b9); z=(z^(z>>U(27)))*U(0x94d049bb133111eb); return z^(z>>U(31))
rot=lambda x,k:(x<<U(k))|(x>>U(64-k))
start=U(int(sys.argv[1])*0x9E3779B97F4A7C15+12345 & (2**64-1)); g=U(0x9e3779b97f4a7c15); N=1<<22; R=6
acc={}
def add(k,v): acc.setdefault(k,[]).append(v)
for r in range(R):
    jb=np.arange(r*N,(r+1)*N,dtype=U)
    def first(l,steps=3):
        a=U(1<<63)+U(32)*jb+U(4*l+1); s=[mix(start+(a+U(i))*g) for i in range(4)]; out=[]
        for _ in range(steps):
            out.append(rot(s[0]+s[3],23)+s[0]); t=s[1]<<U(17); s[2]=s[2]^s[0]; s[3]=s[3]^s[1]; s[1]=s[1]^s[2]; s[0]=s[0]^s[3]; s[2]=s[2]^t; s[3]=rot(s[3],45)
        return out
    a=first(0); b=first(1); f=lambda x:(x>>U(11)).astype(float)*2.0**-53-.5
    c=f(a[0])
    for lag in (1,2,8,13): add('count lag %d'%lag,(c[:-lag]*c[lag:]).mean()*12*(N-lag)**.5)
    add('count, shot step',(c*f(a[1])).mean()*12*N**.5); add('lane 0, lane 1',(f(a[1])*f(b[1])).mean()*12*N**.5); add('shot, source',(f(a[1])*f(a[2])).mean()*12*N**.5)
    h=np.bincount((a[1]&U(1023)).astype(np.int64),minlength=1024); add('low 10 bits, chi2 z',(((h-N/1024)**2/(N/1024)).sum()-1023)/(2*1023)**.5)
    h=np.bincount(((a[0]>>U(56))*U(256)+(np.roll(a[0],1)>>U(56))).astype(np.int64),minlength=65536); add('top bytes of neighbours, chi2 z',(((h-N/65536)**2/(N/65536)).sum()-65535)/(2*65535)**.5)
for k,v in acc.items(): print('%-34s %6.2f'%(k,sum(v)/len(v)**.5),flush=True)
