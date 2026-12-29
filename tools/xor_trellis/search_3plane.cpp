// Random search over linear (XOR-only) rate-3/4 trellis codes: 3 info bits -> two 4-level weights. SQNR on a unit Gaussian.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <thread>
#include <mutex>
#include <array>
#include <chrono>
#include <algorithm>
#include <cstring>
using namespace std;
static thread_local float BD,BR;
struct Code{int nu; int mem[3]; unsigned m[6];}; // masks over (state<<3|input); state = delays of x0,x1,x2
static int NEXT(const Code&c,int s,int in){int o=0,sh=0;for(int i=0;i<3;i++){int k=c.mem[i];int f=(s>>sh)&((1<<k)-1);f=((f<<1)|((in>>i)&1))&((1<<k)-1);o|=f<<sh;sh+=k;}return o;}
static double sqnr(const Code&c,const vector<float>&x){int S=1<<c.nu,N=x.size()/2;static thread_local vector<int>nx;static thread_local vector<unsigned char>out;nx.resize(S*8);out.resize(S*8);
 for(int s=0;s<S;s++)for(int i=0;i<8;i++){unsigned v=s<<3|i;nx[s*8+i]=NEXT(c,s,i);int o=0;for(int b=0;b<6;b++)o|=(__builtin_parity(v&c.m[b]))<<b;out[s*8+i]=o;}
 double best=-9;for(float d:{0.36f,0.40f,0.44f,0.48f})for(float hr:{1.6f,1.8f,2.0f,2.2f}){vector<float>a(S,0),b(S);vector<float>g(64);
  for(int t=0;t<N;t++){for(int o=0;o<64;o++){auto V=[&](int q){return d*(((q&1)*2-1)*hr+((q>>1&1)*2-1)+(((q>>2)&1)*2-1)*0.5f);};float e0=x[2*t]-V(o&7),e1=x[2*t+1]-V(o>>3);g[o]=e0*e0+e1*e1;}
   fill(b.begin(),b.end(),1e30f);for(int s=0;s<S;s++)for(int i=0;i<8;i++){int k=s*8+i;float v=a[s]+g[out[k]];if(v<b[nx[k]])b[nx[k]]=v;}swap(a,b);}
  double e=*min_element(a.begin(),a.end())/(2*N);if(-10*log10(e)>best){best=-10*log10(e);BD=d;BR=hr;}}return best;}
static double sqnrq(const Code&c,const vector<float>&x){int S=1<<c.nu,N=x.size()/2;static thread_local vector<int>nx;static thread_local vector<unsigned char>out;nx.resize(S*8);out.resize(S*8);
 for(int s=0;s<S;s++)for(int i=0;i<8;i++){unsigned v=s<<3|i;nx[s*8+i]=NEXT(c,s,i);int o=0;for(int b=0;b<6;b++)o|=(__builtin_parity(v&c.m[b]))<<b;out[s*8+i]=o;}
 double best=-9;for(float d:{0.50f})for(float hr:{2.0f}){vector<float>a(S,0),b(S);vector<float>g(64);
  for(int t=0;t<N;t++){for(int o=0;o<64;o++){auto V=[&](int q){return d*(((q&1)*2-1)*hr+((q>>1&1)*2-1)+(((q>>2)&1)*2-1)*0.5f);};float e0=x[2*t]-V(o&7),e1=x[2*t+1]-V(o>>3);g[o]=e0*e0+e1*e1;}
   fill(b.begin(),b.end(),1e30f);for(int s=0;s<S;s++)for(int i=0;i<8;i++){int k=s*8+i;float v=a[s]+g[out[k]];if(v<b[nx[k]])b[nx[k]]=v;}swap(a,b);}
  double e=*min_element(a.begin(),a.end())/(2*N);if(-10*log10(e)>best){best=-10*log10(e);BD=d;BR=hr;}}return best;}
int main(int ac,char**av){int nu=atoi(av[1]);double secs=atof(av[2]);bool sys=ac>3&&atoi(av[3]);mt19937 r0(5);normal_distribution<float>n;vector<float>xs(1200),xl(40000);for(auto&v:xs)v=n(r0);for(auto&v:xl)v=n(r0);
 mutex mu;vector<pair<double,Code>>top;long tried=0;auto t0=chrono::steady_clock::now();vector<thread>th;
 for(int w=0;w<6;w++)th.emplace_back([&,w]{mt19937 r(100+w+nu*17);while(chrono::duration<double>(chrono::steady_clock::now()-t0).count()<secs){Code c;c.nu=nu;c.mem[0]=c.mem[1]=c.mem[2]=nu/3;for(int i=0;i<nu%3;i++)c.mem[r()%3]++;
   unsigned full=(1u<<(nu+3))-1;for(int b=0;b<6;b++){c.m[b]=r()&full; if(r()%2)c.m[b]&=r();}
   if(sys){c.m[0]=1;c.m[3]=2;} // high bits (signs) stored as is
   double q;{q=sqnrq(c,xs);}lock_guard<mutex>l(mu);tried++;top.push_back({q,c});sort(top.begin(),top.end(),[](auto&a,auto&b){return a.first>b.first;});if(top.size()>12)top.pop_back();}});
 for(auto&t:th)t.join();vector<array<double,3>>q;for(auto&p:top){p.first=sqnr(p.second,xl);q.push_back({p.first,BD,BR});}sort(q.rbegin(),q.rend());sort(top.begin(),top.end(),[](auto&a,auto&b){return a.first>b.first;});double D[12],R[12];for(int i=0;i<(int)q.size();i++){D[i]=q[i][1];R[i]=q[i][2];}
 for(int i=0;i<3;i++){auto&c=top[i].second;int taps=0;for(int b=0;b<6;b++)taps+=__builtin_popcount(c.m[b])-1;printf("nu %d%s tried %ld  %.2f dB  mem %d%d%d masks %x %x %x %x %x %x  xors %d  d %.2f ratio %.1f\n",nu,sys?" signs-plain":"",tried,top[i].first,c.mem[0],c.mem[1],c.mem[2],c.m[0],c.m[1],c.m[2],c.m[3],c.m[4],c.m[5],taps,D[i],R[i]);}}
