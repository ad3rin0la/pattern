// Exact integral-weighted tree operator recursion. Spin-orbital words are
// canonicalized before compiling shared 1/2/3-body complementary channels.
#include <cstdint>
#include <vector>
#include <map>
#include <set>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <cmath>
#include <tuple>
using U=uint64_t;
using W=std::vector<int>;
struct Edge {int node,out,left,right;double coefficient;};
struct Leaf {int node,out;U word;int parity;double coefficient;};
struct Label {int kind,parity;U word; bool operator<(const Label& o)const{return std::tie(kind,parity,word)<std::tie(o.kind,o.parity,o.word);}};
struct Term {W w;double v;};
static int site(int t){return (t-1)/4;}
static int mode(int t){return (t-1)/2;}
static U encode(const W&w){U z=0;for(auto t:w)z=(z<<7)|t;return z;}
static W decode(U z){W w;while(z){w.push_back(z&127);z>>=7;}std::reverse(w.begin(),w.end());return w;}
static void add(std::map<U,double>&a,W w,double v){if(!v)return;for(size_t i=0;i<w.size();i++)for(size_t j=i+1;j<w.size();j++){if(w[i]==w[j])return; if(mode(w[i])>mode(w[j]))v=-v;}std::stable_sort(w.begin(),w.end(),[](int x,int y){return mode(x)<mode(y);});a[encode(w)]+=v;}
struct Node {int lo,hi,l,r;std::map<Label,int> ids;std::vector<Term> h;std::map<int,std::vector<Term>> triple;};
struct Result {std::vector<Node> nodes;std::vector<Edge> edges;std::vector<Leaf> leaf;int root;int terms;double constant;};
static std::pair<W,W> split(const W&w,int mid){W l,r;for(auto t:w)(site(t)<mid?l:r).push_back(t);return {l,r};}
static int ensure(Result& z,int ni,Label q){auto& n=z.nodes[ni];auto found=n.ids.find(q);if(found!=n.ids.end())return found->second;int id=n.ids.size();n.ids[q]=id;
 if(n.l<0){if(q.kind==0)z.leaf.push_back({ni,id,q.word,q.parity,1.});else if(q.kind==2){if(n.lo==0&&z.constant)z.leaf.push_back({ni,id,0,0,z.constant});for(auto&t:n.h)z.leaf.push_back({ni,id,encode(t.w),0,t.v});}else for(auto&t:n.triple[int(q.word)])z.leaf.push_back({ni,id,encode(t.w),q.parity,t.v});return id;}
 int mid=z.nodes[n.r].lo;std::map<std::pair<int,int>,double> edges;std::set<std::pair<int,int>> shared;
 auto pair=[&](Label a,Label b){return std::make_pair(ensure(z,n.l,a),ensure(z,n.r,b));};
 auto prim=[&](const W&a,int p){return Label{0,p,encode(a)};};
 if(q.kind==0){auto [a,b]=split(decode(q.word),mid);edges[pair(prim(a,q.parity^(b.size()%2)),prim(b,q.parity))]+=1.;}
 else if(q.kind==2){edges[pair({2,0,0},prim({},0))]+=1.;edges[pair(prim({},0),{2,0,0})]+=1.;
  for(auto&t:n.h){auto [a,b]=split(t.w,mid);if(a.empty()||b.empty())continue;
   if(a.size()==3&&b.size()==1)shared.insert(pair({1,1,U(b[0])},prim(b,0)));
   else if(a.size()==1&&b.size()==3)shared.insert(pair(prim(a,1),{1,0,U(a[0])}));
   else edges[pair(prim(a,b.size()%2),prim(b,0))]+=t.v;
  }}
 else {for(auto&t:n.triple[int(q.word)]){auto [a,b]=split(t.w,mid);
   if(a.empty())shared.insert(pair(prim({},q.parity^1),{1,q.parity,q.word}));
   else if(b.empty())shared.insert(pair({1,q.parity,q.word},prim({},q.parity)));
   else edges[pair(prim(a,q.parity^(b.size()%2)),prim(b,q.parity))]+=t.v;
  }}
 for(auto p:shared)edges[p]+=1.;for(auto&[p,v]:edges)if(v!=0)z.edges.push_back({ni,id,p.first,p.second,v});return id;
}
extern "C" {
void* perc_weighted_build(int n,int nn,const int* bounds,const double*h,const double*g,double core){try{
 if(n<2||n>31||nn!=2*n-1)return nullptr;auto z=std::make_unique<Result>();z->constant=core;int np=n*(n+1)/2;auto pi=[](int i,int j){if(i<j)std::swap(i,j);return i*(i+1)/2+j;};auto tok=[](int p,int s,int cr){return 4*p+2*s+cr+1;};std::map<U,double>a;
 for(int p=0;p<n;p++)for(int q=0;q<n;q++)for(int s=0;s<2;s++)add(a,{tok(p,s,1),tok(q,s,0)},h[p*n+q]);
 for(int p=0;p<n;p++)for(int q=0;q<n;q++)for(int r=0;r<n;r++)for(int s=0;s<n;s++){double v=.5*g[pi(p,q)*np+pi(r,s)];if(v)for(int x=0;x<2;x++)for(int y=0;y<2;y++)add(a,{tok(p,x,1),tok(r,y,1),tok(s,y,0),tok(q,x,0)},v);}
 for(int i=0;i<nn;i++){auto b=bounds+4*i;if(b[0]<0||b[1]>n||b[0]>=b[1]||b[2]>=i||b[3]>=i)return nullptr;z->nodes.push_back({b[0],b[1],b[2],b[3],{},{},{}});}
 for(auto&[code,v]:a)if(v!=0){z->terms++;W w=decode(code);for(auto&node:z->nodes){W in,out;for(auto t:w)(site(t)>=node.lo&&site(t)<node.hi?in:out).push_back(t);if(out.empty())node.h.push_back({in,v});else if(in.size()==3&&out.size()==1)node.triple[out[0]].push_back({in,v});}}
 z->root=ensure(*z,nn-1,{2,0,0});return z.release();}catch(...){return nullptr;}}
int perc_weighted_terms(void*p){return static_cast<Result*>(p)->terms;}
int perc_weighted_root(void*p){return static_cast<Result*>(p)->root;}
int perc_weighted_channels(void*p,int i){return static_cast<Result*>(p)->nodes.at(i).ids.size();}
uint64_t perc_weighted_edge_count(void*p){return static_cast<Result*>(p)->edges.size();}
const Edge* perc_weighted_edges(void*p){return static_cast<Result*>(p)->edges.data();}
uint64_t perc_weighted_leaf_count(void*p){return static_cast<Result*>(p)->leaf.size();}
const Leaf* perc_weighted_leaves(void*p){return static_cast<Result*>(p)->leaf.data();}
void perc_weighted_free(void*p){delete static_cast<Result*>(p);}
}
// Bounded sparse coefficient accumulation on contiguous reduced FP64 blocks.
struct AccumJob {const double* source;double* target;uint64_t size;double scale;};
extern "C" int perc_weighted_accumulate(const AccumJob* jobs,uint64_t n){
 if(!jobs&&n)return 1;
 for(uint64_t j=0;j<n;++j){const auto& a=jobs[j];if(!a.source||!a.target||!std::isfinite(a.scale))return 2;
  for(uint64_t i=0;i<a.size;++i)a.target[i]+=a.scale*a.source[i];}
 return 0;
}
// Stable raw channel labels for degree- and spin-resolved factorization.
extern "C" int perc_weighted_label(void* p,int node,int id,int* kind,int* parity,uint64_t* word){
 try{if(!p||!kind||!parity||!word)return 1;const auto& ids=static_cast<Result*>(p)->nodes.at(node).ids;
 for(const auto& e:ids)if(e.second==id){*kind=e.first.kind;*parity=e.first.parity;*word=e.first.word;return 0;}return 2;}catch(...){return 3;}
}
