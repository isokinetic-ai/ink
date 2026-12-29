// Real rotated weight blocks through a chosen XOR code: circular Viterbi, one scale a block, then rounded inputs.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <array>
#include <algorithm>
using namespace std;
int main(int ac,char**av){ // planes nu mem3 masks
 int P=atoi(av[1]),mem[3]={av[2][0]-48,av[2][1]-48,av[2][2]-48},nu=mem[0]+mem[1]+mem[2],S=1<<nu;unsigned m[6];for(int i=0;i<2*P;i++)m[i]=strtoul(av[3+i],0,16);
 float d=0.48f,R=P==3?1.7f:1.8f;auto val=[&](int q){float v=((q&1)*2-1)*R+((q>>1&1)*2-1);if(P==3)v+=((q>>2&1)*2-1)*.5f;return v*d;};
 vector<int>nx(S*8),o(S*8);for(int s=0;s<S;s++)for(int i=0;i<8;i++){int r=0,sh=0;for(int k=0;k<3;k++){int f=(s>>sh)&((1<<mem[k])-1);f=((f<<1)|(i>>k&1))&((1<<mem[k])-1);r|=f<<sh;sh+=mem[k];}nx[s*8+i]=r;int q=0;for(int b=0;b<2*P;b++)q|=__builtin_parity((s<<3|i)&m[b])<<b;o[s*8+i]=q;}
 FILE*f=fopen("blocks.bin","rb");vector<float>w(128*5184);size_t nb=fread(w.data(),512,5184,f);nb=min<size_t>(nb,1500);mt19937 g(3);normal_distribution<float>gn;
 double E=0,T=0,ES=0;double Y=0,EY[6]={0};int M=(1<<P)-1;
 for(size_t bi=0;bi<nb;bi++){float*x=&w[(bi*7%5184)*128];double s2=0;for(int i=0;i<128;i++)s2+=x[i]*x[i];float rms=sqrt(s2/128)+1e-12f;
  vector<float>a(S,0),b(S);vector<vector<unsigned>>bp(192,vector<unsigned>(S)); // three laps, keep the middle one
  for(int t=0;t<192;t++){float g_[64];int u=t&63;for(int q=0;q<(1<<2*P);q++){float e0=x[2*u]/rms-val(q&M),e1=x[2*u+1]/rms-val(q>>P);g_[q]=e0*e0+e1*e1;}fill(b.begin(),b.end(),1e30f);for(int s=0;s<S;s++)for(int i=0;i<8;i++){int k=s*8+i;float v=a[s]+g_[o[k]];if(v<b[nx[k]]){b[nx[k]]=v;bp[t][nx[k]]=k;}}swap(a,b);}
  int s=min_element(a.begin(),a.end())-a.begin();int in[64];for(int t=191;t>=64;t--){int k=bp[t][s];if(t<128)in[t-64]=k&7;s=k>>3;}
  int st=0;for(int t=48;t<64;t++)st=nx[st*8+in[t]];float z[128],sg[128];for(int t=0;t<64;t++){int q=o[st*8+in[t]];z[2*t]=val(q&M);z[2*t+1]=val(q>>P);sg[2*t]=(q&1)*2-1;sg[2*t+1]=((q>>P)&1)*2-1;st=nx[st*8+in[t]];}
  double xz=0,zz=0,xs=0;for(int i=0;i<128;i++){xz+=x[i]*z[i];zz+=z[i]*z[i];xs+=x[i]*sg[i];}float c=xz/zz,cs=xs/128;for(int i=0;i<128;i++){T+=x[i]*x[i];E+=pow(x[i]-c*z[i],2);ES+=pow(x[i]-cs*sg[i],2);}
  // inputs rounded to 4, 5, 6 bits (signed, clip at 2.7/3.1/3.4 sigma)
  for(int r=0;r<20;r++){float u[128];double y=0,y0=0,yq[3]={0};for(int i=0;i<128;i++){u[i]=gn(g);y+=x[i]*u[i];y0+=c*z[i]*u[i];for(int k=0;k<3;k++){float cl[3]={2.7f,3.1f,3.4f};float h=(1<<(3+k)),st_=cl[k]/h;float v=min(max(floorf(u[i]/st_),-h),h-1)*st_+st_/2;yq[k]+=c*z[i]*v;}}Y+=y*y;EY[3]+=pow(y-y0,2);for(int k=0;k<3;k++)EY[k]+=pow(y-yq[k],2);}}
 auto D=[](double a,double b){return 10*log10(a/b);};printf("planes %d nu %d: weights %.2f dB, signs alone %.2f dB; output error with exact/6/5/4-bit inputs %.2f %.2f %.2f %.2f dB\n",P,nu,D(T,E),D(T,ES),D(Y,EY[3]),D(Y,EY[2]),D(Y,EY[1]),D(Y,EY[0]));}
