// Integral-direct SU(2) coupled word algebra at a spatial orbital cut.
// Condon-Shortley spinors: creation c^+_m, annihilation tilde a_m=(-1)^(1/2-m) a_{-m}.
// Output coefficient multiplies [T_L^k tensor T_R^k]^0_0; right parity is applied to L.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>
#include <stdexcept>
#include <memory>
using U=uint64_t;
struct SpinPath { unsigned path; int j,m; double c; };
static double cg_half(int j,int m,int s,int J){
 if(J==j+1)return std::sqrt(double(j+s*m+2)/(2*(j+1)));
 if(J==j-1 && j>0)return (s==1?-1.:1.)*std::sqrt(double(j-s*m)/(2*(j+1)));
 return 0.;
}
static std::vector<SpinPath> paths(const int* s,int n){
 std::vector<SpinPath> v{{0,0,0,1.}};
 for(int i=0;i<n;++i){std::vector<SpinPath> z;for(auto a:v)for(int J:{a.j-1,a.j+1}){
  if(J<0||std::abs(a.m+s[i])>J)continue; double c=cg_half(a.j,a.m,s[i],J);if(c)z.push_back({(a.path<<3)|unsigned(J+1),J,a.m+s[i],a.c*c});}v.swap(z);}
 return v;
}
struct Row { U left,right; double coefficient; };
struct Result { std::vector<Row> rows; };
struct Op {int p,s;bool create;};
// word high bits: 6-bit orbital/create tokens; path low 16 bits: (2j+1), 3 bits each.
static U key(U word,unsigned path){return (word<<16)|path;}
static void term(std::map<std::pair<U,U>,double>& out,const Op* ops,int n,int cut,double v){
 if(v==0)return; U word[2]={0,0};int s[2][4],len[2]={0,0};int parity=0,seenR=0;
 for(int i=0;i<n;++i){auto o=ops[i];int side=o.p>=cut; if(side)++seenR;else parity^=seenR&1;
  word[side]=(word[side]<<6)|U(2*o.p+int(o.create)+1);
  int m=o.create?o.s:-o.s; if(!o.create && m==-1)parity^=1;
  s[side][len[side]++]=m;
 }
 if(parity)v=-v;
 auto a=paths(s[0],len[0]), b=paths(s[1],len[1]);
 for(auto l:a)for(auto r:b)if(l.j==r.j&&l.m==-r.m){
  double scalar=(((l.j-l.m)/2)&1?-1.:1.)/std::sqrt(double(l.j+1));
  out[{key(word[0],l.path),key(word[1],r.path)}]+=v*l.c*r.c*scalar;
 }
}
extern "C" {
// g is the unordered spatial-pair Coulomb matrix; no spin-orbital ERI expansion.
void* perc_complementary_build(int n,int cut,const double* h,const double* g,double core){try{
 if(n<2||n>31||cut<1||cut>=n)return nullptr; int np=n*(n+1)/2;
 auto pair=[](int a,int b){if(a<b)std::swap(a,b);return a*(a+1)/2+b;};
 std::map<std::pair<U,U>,double> accum;accum[{0,0}]=core;
 for(int p=0;p<n;++p)for(int q=0;q<n;++q)for(int a:{1,-1}){Op o[]={{p,a,true},{q,a,false}};term(accum,o,2,cut,h[p*n+q]);}
 for(int p=0;p<n;++p)for(int q=0;q<n;++q)for(int r=0;r<n;++r)for(int s=0;s<n;++s){double v=.5*g[pair(p,q)*np+pair(r,s)];if(v==0.)continue;
  for(int a:{1,-1})for(int b:{1,-1}){Op o[]={{p,a,true},{r,b,true},{s,b,false},{q,a,false}};term(accum,o,4,cut,v);}}
 auto res=std::make_unique<Result>();for(auto& x:accum)if(x.second!=0.)res->rows.push_back({x.first.first,x.first.second,x.second});return res.release();
 }catch(...){return nullptr;}}
 uint64_t perc_complementary_size(void* p){return static_cast<Result*>(p)->rows.size();}
 const Row* perc_complementary_data(void* p){return static_cast<Result*>(p)->rows.data();}
 void perc_complementary_free(void* p){delete static_cast<Result*>(p);}
}
