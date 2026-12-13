// Real FP64 contraction programs. Each binary step packs sector matrices and
// contracts with BLAS (or a small-loop microkernel). No Python inside run().
#include <cblas.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>
using I=int64_t;
using V=std::vector<I>;
static I size(const std::string& s,const I* d){ I r=1; for(char c:s){I n=d[(unsigned char)c];if(n<1||r>20000000/n)throw std::runtime_error("workspace cap");r*=n;}return r; }
static V offsets(const std::string& group,const std::string& labels,const I* d){
 V stride(256,0);I st=1;for(auto it=labels.rbegin();it!=labels.rend();++it){stride[(unsigned char)*it]=st;st*=d[(unsigned char)*it];}
 V out(size(group,d));for(I i=0;i<(I)out.size();++i){I x=i,v=0;for(auto it=group.rbegin();it!=group.rend();++it){I n=d[(unsigned char)*it];v+=(x%n)*stride[(unsigned char)*it];x/=n;}out[i]=v;}return out;
}
struct Step{
 int a,b; I B,M,N,K,sz; V ab,am,ak,bb,bn,bk,ob,om,on; bool blas;
 Step(int a_,int b_,const char* a0,const char* b0,const char* o0,const I* d):a(a_),b(b_){
  std::string x(a0),y(b0),o(o0),batch,m,n,k,all=x;
  for(char c:y)if(all.find(c)==std::string::npos)all+=c;
  for(char c:o){bool ax=x.find(c)!=std::string::npos,by=y.find(c)!=std::string::npos;if(!ax&&!by)throw std::runtime_error("label");(ax&&by?batch:ax?m:n)+=c;}
  for(char c:all)if(o.find(c)==std::string::npos)k+=c;
  B=size(batch,d);M=size(m,d);N=size(n,d);K=size(k,d);sz=size(o,d);
  if(M*K>20000000||K*N>20000000)throw std::runtime_error("packing cap");
  ab=offsets(batch,x,d);am=offsets(m,x,d);ak=offsets(k,x,d);bb=offsets(batch,y,d);bn=offsets(n,y,d);bk=offsets(k,y,d);
  ob=offsets(batch,o,d);om=offsets(m,o,d);on=offsets(n,o,d);blas=M*N*K>=256;
 }
 void apply(const double* x,const double* y,double* z,std::vector<double>& A,std::vector<double>& C,std::vector<double>& P)const{
  if(blas){A.resize(M*K);C.resize(K*N);P.resize(M*N);}
  for(I b0=0;b0<B;++b0){
   const double* a0=x+ab[b0]; const double* b1=y+bb[b0]; double* o=z+ob[b0];
   if(blas){
    for(I i=0;i<M;++i)for(I k=0;k<K;++k)A[i*K+k]=a0[am[i]+ak[k]];
    for(I k=0;k<K;++k)for(I j=0;j<N;++j)C[k*N+j]=b1[bk[k]+bn[j]];
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,(int)M,(int)N,(int)K,1.,A.data(),(int)K,C.data(),(int)N,0.,P.data(),(int)N);
    for(I i=0;i<M;++i)for(I j=0;j<N;++j)o[om[i]+on[j]]=P[i*N+j];
   }else for(I i=0;i<M;++i)for(I j=0;j<N;++j){double s=0;for(I k=0;k<K;++k)s+=a0[am[i]+ak[k]]*b1[bk[k]+bn[j]];o[om[i]+on[j]]=s;}
  }
 }
};
struct Plan{int inputs;std::vector<Step> steps;explicit Plan(int n):inputs(n){}};
struct Job{const Plan* plan;const double* ptr[6];double* out;double factor;};
extern "C" {
 void* perc_plan_new(int n){try{if(n<2||n>6)return nullptr;return new Plan(n);}catch(...){return nullptr;}}
 void perc_plan_free(void* p){delete static_cast<Plan*>(p);}
 int perc_plan_step(void* p,int a,int b,const char* x,const char* y,const char* o,const I* d){try{auto& q=*static_cast<Plan*>(p);q.steps.emplace_back(a,b,x,y,o,d);return 0;}catch(...){return 1;}}
 int perc_wigner_run(const Job* jobs,I n){try{
  // Scratch reused across all tasks in one node schedule; output accumulation
  // serial to preserve deterministic reduction order.
  std::vector<std::vector<double>> tmp;std::vector<double> A,C,P;std::vector<const double*> ptr;
  for(I i=0;i<n;++i){const auto& j=jobs[i];const auto& p=*j.plan;tmp.resize(p.steps.size());ptr.assign(j.ptr,j.ptr+p.inputs);
   for(size_t k=0;k<p.steps.size();++k){const auto& s=p.steps[k];tmp[k].resize(s.sz);s.apply(ptr.at(s.a),ptr.at(s.b),tmp[k].data(),A,C,P);ptr.push_back(tmp[k].data());}
   const auto& v=tmp.back();for(size_t k=0;k<v.size();++k)j.out[k]+=j.factor*v[k];
  }return 0;
 }catch(...){return 1;}}
}
