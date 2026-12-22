// One full measurement record at odd prime q by tracking one point (a linear form on the Weyl labels).
#include <cstdint>
#include <cstdio>
#include <vector>
#include <chrono>
#include <fstream>
using u32=uint32_t;using u64=uint64_t;
struct R{u64 s=88172645463325252ull;u64 n(){s^=s<<13;s^=s>>7;s^=s<<17;return s*0x2545F4914F6CDD1Dull;}u32 b(u32 q){return u32((unsigned __int128)n()*q>>64);}};
int main(int c,char**v){std::ifstream f(v[1]);u32 n,q;size_t m;f>>n>>q>>m;std::vector<u32>op(m*3);for(auto&x:op)f>>x;size_t nd;f>>nd;std::vector<std::vector<std::pair<u32,int>>>D(nd);for(auto&d:D){int k;f>>k;d.resize(k);for(auto&t:d)f>>t.first>>t.second;}
 R r;std::vector<u32>X(n),Z(n),rec;double best=1e9;int bad=0;u32 h=(q+1)/2;
 for(int rep=0;rep<30;rep++){auto t0=std::chrono::steady_clock::now();rec.clear();for(u32 i=0;i<n;i++){X[i]=r.b(q);Z[i]=0;}
  for(size_t i=0;i<m;i++){u32 a=op[3*i+1],b=op[3*i+2];switch(op[3*i]){
   case 0:{u32 x=X[a],z=Z[a];X[a]=z?q-z:0;Z[a]=x;break;}            // H
   case 1:{u32 x=X[a],z=Z[a];X[a]=z;Z[a]=x?q-x:0;break;}            // H inverse
   case 2:{u32 s=Z[a]+Z[b];Z[b]=s>=q?s-q:s;u32 e=X[a]+q-X[b];X[a]=e>=q?e-q:e;break;} // CX
   case 3:{u32 s=Z[b]+q-Z[a];Z[b]=s>=q?s-q:s;u32 e=X[a]+X[b];X[a]=e>=q?e-q:e;break;} // CX inverse
   case 4:rec.push_back(Z[a]);X[a]=r.b(q);break;
   case 5:Z[a]=0;X[a]=r.b(q);break;}}
  double t=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();if(t<best)best=t;
  for(auto&d:D){int64_t s=0;for(auto&t:d)s+=int64_t(rec[t.first])*t.second;if(((s%q)+q)%q)bad++;}}
 printf("n %u q %u ops %zu records %zu detectors %zu nonzero %d best %.3f ms\n",n,q,m,rec.size(),nd,bad,best*1e3);}
