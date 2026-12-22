import stim,random,os
O='/tmp/claude-0/s/406379194471/scratchpad/meas/ult'; os.makedirs(O,exist_ok=True)
for d in (5,11,21): open(f'{O}/surface_{d}.stim','w').write(str(stim.Circuit.generated('surface_code:rotated_memory_z',distance=d,rounds=d).flattened()))
for d in (100,1000): open(f'{O}/repetition_{d}.stim','w').write(str(stim.Circuit.generated('repetition_code:memory',distance=d,rounds=10).flattened()))
def rnd(n,t,m,seed=5):
    r=random.Random(seed); L=[]
    for _ in range(t):
        g=r.choice(['H','S','S_DAG','X','Y','Z','CX'])
        L.append(f'CX {" ".join(map(str,r.sample(range(n),2)))}' if g=='CX' else f'{g} {r.randrange(n)}')
    return '\n'.join(L+([f'M {" ".join(map(str,range(n)))}'] if m else []))+'\n'
for n in (100,1000,3000): open(f'{O}/random_{n}.stim','w').write(rnd(n,20*n,True))
for n in (300,1000): open(f'{O}/scrambled_{n}.stim','w').write(rnd(n,200*n,True))
