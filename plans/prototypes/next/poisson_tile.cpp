// Exact Poisson sampler, tiled by symptom region and by shots. Bit packed rows, one thread.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <immintrin.h>
using namespace std; typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16;
struct Rng{ __m256i s0,s1,s2,s3; static u64 sm(u64&x){u64 z=(x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
 Rng(u64 seed){u64 a[16];for(auto&v:a)v=sm(seed);s0=_mm256_loadu_si256((__m256i*)a);s1=_mm256_loadu_si256((__m256i*)(a+4));s2=_mm256_loadu_si256((__m256i*)(a+8));s3=_mm256_loadu_si256((__m256i*)(a+12));}
 static inline __m256i rotl(__m256i x,int k){return _mm256_or_si256(_mm256_slli_epi64(x,k),_mm256_srli_epi64(x,64-k));}
 inline __m256i next(){__m256i r=_mm256_add_epi64(rotl(_mm256_add_epi64(s0,s3),23),s0);__m256i t=_mm256_slli_epi64(s1,17);s2=_mm256_xor_si256(s2,s0);s3=_mm256_xor_si256(s3,s1);s1=_mm256_xor_si256(s1,s2);s0=_mm256_xor_si256(s0,s3);s2=_mm256_xor_si256(s2,t);s3=rotl(s3,45);return r;}
 void fill(u64*o,int n){for(int i=0;i<n;i+=4)_mm256_storeu_si256((__m256i*)(o+i),next());}};
struct Ent{u32 thr;u32 ali;u16 t[4];uint8_t m[4];u32 pad;};  // 24 bytes: alias cell, byte offsets and masks
struct Block{int w;int first,k;double M;vector<u64>ct;vector<u16>gd;};
template<int W> static inline void run(const Ent*Q,u32 bk,const u64*x,int m,int TL,uint8_t*base,int rb){
 for(int j=0;j<m;j++){u64 y=x[j];u32 id=((y>>32)*bk)>>32;u32 sh=y&(TL-1);u32 fr=(u32)y&~(u32)(TL-1);const Ent&e=Q[id];u32 k1=-(u32)(fr>=e.thr);u32 al=e.ali;asm(""::"r"(k1));id^=(id^al)&k1;const Ent&h=Q[id];uint8_t*row=base+(size_t)sh*rb;for(int w=0;w<W;w++)row[h.t[w]]^=h.m[w];}}
static void ptab(double M,vector<u64>&ct,vector<u16>&gd){vector<double>cdf;double lw=-M,s=0;for(int n=0;n<20000;n++){s+=exp(lw);cdf.push_back(s);lw+=log(M)-log(n+1.0);if(n>M&&lw<-46)break;}
 ct.resize(cdf.size());for(size_t i=0;i<cdf.size();i++)ct[i]=cdf[i]>=1?~0ULL:(u64)ldexp(cdf[i],64);ct.back()=~0ULL;gd.resize(1025);size_t n=0;for(int i=0;i<=1024;i++){u64 u=i==1024?~0ULL:(u64)i<<54;while(ct[n]<=u&&n+1<ct.size())n++;gd[i]=n;}}
int main(int c,char**v){
 FILE*f=fopen(v[1],"r");int nd,no,k;if(fscanf(f,"%d %d %d",&nd,&no,&k)!=3)return 1;vector<double>p(k);vector<vector<int>>t(k);
 for(int i=0;i<k;i++){int n;if(fscanf(f,"%lf %d",&p[i],&n)!=2)return 1;t[i].resize(n);for(int&x:t[i])if(fscanf(f,"%d",&x)!=1)return 1;}
 int S=atoi(v[2]),reps=atoi(v[3]);int per=atoi(v[4]);int lt=atoi(v[5]);bool chk=c>6;int TL=1<<lt;
 auto T0=chrono::steady_clock::now();vector<int>o(k);iota(o.begin(),o.end(),0);auto W=[&](int a){int n=t[a].size();return n;};sort(o.begin(),o.end(),[&](int a,int b){return W(a)!=W(b)?W(a)<W(b):t[a][0]<t[b][0];});
 vector<Ent>E(k);vector<Block>B;double M=0;
 for(int a=0,ne;a<k;a=ne){Block b;b.w=t[o[a]].size();ne=a;while(ne<k&&ne-a<per&&(int)t[o[ne]].size()==b.w)ne++;b.first=a;b.k=ne-a;b.M=0;vector<double>q(b.k);for(int i=0;i<b.k;i++){q[i]=-0.5*log1p(-2*p[o[a+i]]);b.M+=q[i];}M+=b.M;
  vector<int>s,l;for(int i=0;i<b.k;i++){q[i]*=b.k/b.M;(q[i]<1?s:l).push_back(i);Ent&e=E[a+i];for(int j=0;j<4;j++){int x=j<(int)t[o[a+i]].size()?t[o[a+i]][j]:-1;e.t[j]=x<0?0:x>>3;e.m[j]=x<0?0:1<<(x&7);}e.thr=0xffffffff;e.ali=i;}
  while(!s.empty()&&!l.empty()){int x=s.back(),y=l.back();s.pop_back();E[a+x].thr=(u32)min(4294967295.0,q[x]*4294967296.0);E[a+x].ali=y;q[y]-=1-q[x];if(q[y]<1){l.pop_back();s.push_back(y);}}
  ptab(b.M*TL,b.ct,b.gd);B.push_back(move(b));}
 double setup=chrono::duration<double>(chrono::steady_clock::now()-T0).count();
 int rb=(nd+no+7)/8;vector<uint8_t>out((size_t)S*rb+64);Rng rng(777);const int BUF=8192;static u64 buf[BUF+8];int bp=BUF;double best=1e9;vector<u64>cnt(nd+no);u64 hits=0;
 int G=max(TL,min(S,(int)(1<<19)/rb/TL*TL));   // shots whose rows fit in the cache together
 for(int r=0;r<reps;r++){auto t0=chrono::steady_clock::now();
  for(int g=0;g<S;g+=G){int ge=min(S,g+G);memset(out.data()+(size_t)g*rb,0,(size_t)(ge-g)*rb);
   for(auto&b:B){const Ent*Q=&E[b.first];u32 bk=b.k;
    for(int s0=g;s0<ge;s0+=TL){ if(bp>=BUF){rng.fill(buf,BUF);bp=0;}u64 u=buf[bp++];int n=b.gd[u>>54];while(b.ct[n]<=u)n++;hits+=n;uint8_t*base=out.data()+(size_t)s0*rb;
     while(n){if(bp>=BUF){rng.fill(buf,BUF);bp=0;}int m=min(n,BUF-bp);const u64*x=buf+bp;bp+=m;n-=m;
      switch(b.w){case 1:run<1>(Q,bk,x,m,TL,base,rb);break;case 2:run<2>(Q,bk,x,m,TL,base,rb);break;case 3:run<3>(Q,bk,x,m,TL,base,rb);break;default:run<4>(Q,bk,x,m,TL,base,rb);}
     }}}}
  best=min(best,chrono::duration<double>(chrono::steady_clock::now()-t0).count());
  if(chk)for(int i=0;i<S;i++)for(int d=0;d<nd+no;d++)cnt[d]+=out[(size_t)i*rb+(d>>3)]>>(d&7)&1;}
 printf("ns/shot %.1f  hits %.2f  ns/hit %.2f setup ms %.2f blocks %zu tile %d ",best/S*1e9,(double)hits/S/reps,best/S*1e9/((double)hits/S/reps),setup*1e3,B.size(),TL);
 if(chk){vector<double>e(nd+no,1);for(int i=0;i<k;i++)for(int d:t[i])e[d]*=1-2*p[i];double chi=0,N=(double)S*reps;for(int d=0;d<nd+no;d++){double q=(1-e[d])/2,z=(cnt[d]-N*q)/sqrt(N*q*(1-q));chi+=z*z;}printf("chi2/dof %.3f",chi/(nd+no));}puts("");}
