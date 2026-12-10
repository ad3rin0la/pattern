// PERC native Cartesian Gaussian kernels. All quantities in atomic units.
// C ABI; no external quantum chemistry library. OpenMP optional.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

namespace {
using V=std::array<double,3>;
using L=std::array<int,3>;
constexpr double pi=3.1415926535897932384626433832795;
struct G {double a,w; V r; L l;};
struct Term {L l; double c;};
struct Pair {double p,w; V r; std::vector<Term> e;};
using AO=std::vector<G>;
using AP=std::vector<Pair>;

double norm2(const V& a){return a[0]*a[0]+a[1]*a[1]+a[2]*a[2];}
V sub(const V&a,const V&b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
int degree(const L&l){return l[0]+l[1]+l[2];}

double boys(int n,double t){
    if(t<40.0 || t<n+10.0){
        // Positive series from exp(-t) exp(t*(1-u*u)); no cancellation.
        double term=1.,sum=1.;
        for(int k=1;k<10000;++k){
            term*=t/(n+k+0.5);sum+=term;
            if(term<sum*2e-16)break;
        }
        return std::exp(-t)*sum/(2*n+1);
    }
    double f=0.5*std::sqrt(pi/t)*std::erf(std::sqrt(t)),e=std::exp(-t);
    for(int k=1;k<=n;++k) f=((2*k-1)*f-e)/(2*t);
    return f;
}

template<int N> std::vector<double> hermite_fixed(int i,double q,double a,double b){
    std::array<double,N+3> x{},y{};
    const double p=a+b;
    x[1]=std::exp(-a*b/p*q*q);
    for(int k=0;k<N;++k){
        const double shift=k<i?-b*q/p:a*q/p;
        for(int t=0;t<=k+1;++t)y[t+1]=x[t]/(2*p)+shift*x[t+1]+(t+1)*x[t+2];
        x=y;y.fill(0.);
    }
    return std::vector<double>(x.begin()+1,x.begin()+N+2);
}
std::vector<double> hermite(int i,int j,double q,double a,double b){
    switch(i+j){
        case 0:return hermite_fixed<0>(i,q,a,b);
        case 1:return hermite_fixed<1>(i,q,a,b);
        case 2:return hermite_fixed<2>(i,q,a,b);
        case 3:return hermite_fixed<3>(i,q,a,b);
        case 4:return hermite_fixed<4>(i,q,a,b);
        default:break;
    }
    const int n=i+j;const double p=a+b;
    std::vector<double> x(n+3),y(n+3);x[1]=std::exp(-a*b/p*q*q);
    for(int k=0;k<n;++k){
        const double shift=k<i?-b*q/p:a*q/p;
        #ifdef _OPENMP
        #pragma omp simd
        #endif
        for(int t=0;t<=k+1;++t)
            y[t+1]=x[t]/(2*p)+shift*x[t+1]+(t+1)*x[t+2];
        std::swap(x,y);
        // Entries outside the current support are zero, including old buffers.
        std::fill(y.begin(),y.end(),0.);
    }
    return std::vector<double>(x.begin()+1,x.begin()+n+2);
}
double overlap(const G&a,const G&b){
    double s=std::pow(pi/(a.a+b.a),1.5);
    for(int k=0;k<3;++k)s*=hermite(a.l[k],b.l[k],a.r[k]-b.r[k],a.a,b.a)[0];
    return s;
}
double kinetic(const G&a,const G&b){
    double v=b.a*(2*degree(b.l)+3)*overlap(a,b);
    for(int k=0;k<3;++k){
        G c=b;c.l[k]+=2;v-=2*b.a*b.a*overlap(a,c);
        if(b.l[k]>=2){c=b;c.l[k]-=2;v-=.5*b.l[k]*(b.l[k]-1)*overlap(a,c);}
    }
    return v;
}
Pair pair(const G&a,const G&b){
    Pair p{};p.p=a.a+b.a;p.w=a.w*b.w;
    std::array<std::vector<double>,3> e;
    for(int k=0;k<3;++k){
        p.r[k]=(a.a*a.r[k]+b.a*b.r[k])/p.p;
        e[k]=hermite(a.l[k],b.l[k],a.r[k]-b.r[k],a.a,b.a);
    }
    for(int i=0;i<(int)e[0].size();++i)
    for(int j=0;j<(int)e[1].size();++j)
    for(int k=0;k<(int)e[2].size();++k){
        double v=e[0][i]*e[1][j]*e[2][k];
        if(v!=0.)p.e.push_back({{i,j,k},v});
    }
    return p;
}

struct Coulomb {
    double p,t;V r;int nx,ny,nz,nn;
    std::vector<double> memo,base;
    Coulomb(double p_,V r_,L lim):p(p_),t(p_*norm2(r_)),r(r_),
        nx(lim[0]+1),ny(lim[1]+1),nz(lim[2]+1),nn(degree(lim)+1),
        memo((size_t)nx*ny*nz*nn,std::numeric_limits<double>::quiet_NaN()),base(nn){
        double scale=1.;
        for(int n=0;n<nn;++n){base[n]=scale*boys(n,t);scale*=-2*p;}
    }
    double get(L l,int n=0){
        if(degree(l)==0)return base[n];
        size_t id=(((size_t)l[0]*ny+l[1])*nz+l[2])*nn+n;
        double &v=memo[id];if(!std::isnan(v))return v;
        int k=l[0]?0:(l[1]?1:2);int m=l[k];--l[k];
        double a=r[k]*get(l,n+1);
        if(m>1){--l[k];a+=(m-1)*get(l,n+1);}
        return v=a;
    }
};
L limits(const Pair&p){
    L l{};for(auto&e:p.e)for(int k=0;k<3;++k)l[k]=std::max(l[k],e.l[k]);return l;
}
double attraction(const Pair&p,const V&c,int axis=-1){
    L lim=limits(p);if(axis>=0)++lim[axis];
    Coulomb r(p.p,sub(p.r,c),lim);double v=0.;
    for(auto&e:p.e){L l=e.l;if(axis>=0)++l[axis];v+=e.c*r.get(l);}
    return (axis>=0?-1.:1.)*2*pi/p.p*v;
}
double repulsion(const Pair&a,const Pair&b){
    L l=limits(a),m=limits(b);for(int k=0;k<3;++k)l[k]+=m[k];
    Coulomb r(a.p*b.p/(a.p+b.p),sub(a.r,b.r),l);
    double v=0.;
    for(auto&e:a.e)for(auto&f:b.e){
        L u{};for(int k=0;k<3;++k)u[k]=e.l[k]+f.l[k];
        v+=e.c*f.c*(degree(f.l)%2?-1.:1.)*r.get(u);
    }
    return 2*std::pow(pi,2.5)/(a.p*b.p*std::sqrt(a.p+b.p))*v;
}

struct Context{
    int n;std::vector<AO> ao;std::vector<int> atoms;std::vector<AP> pairs;
    std::vector<std::array<int,2>> ids;
};
template<class F> double derivative(G g,int k,F f){
    int l=g.l[k];++g.l[k];double v=2*g.a*f(g);
    if(l){g.l[k]-=2;v-=l*f(g);}return v;
}
// Batched primitive ssss quartets: vectorize argument/prefactor and reduction.
// Boys transcendental evaluations remain scalar (portable libm, no fast-math).
double eri(const AP&a,const AP&b){
    constexpr int B=32;
    alignas(64) double p[B],q[B],r2[B],w[B],t[B],pref[B],f[B];
    int count=0;double s=0.;
    auto flush=[&](){
        #ifdef _OPENMP
        #pragma omp simd
        #endif
        for(int i=0;i<count;++i){
            const double den=p[i]+q[i];
            t[i]=p[i]*q[i]/den*r2[i];
            pref[i]=w[i]/(p[i]*q[i]*std::sqrt(den));
        }
        for(int i=0;i<count;++i)f[i]=boys(0,t[i]);
        double acc=0.;
        #ifdef _OPENMP
        #pragma omp simd reduction(+:acc)
        #endif
        for(int i=0;i<count;++i)acc+=pref[i]*f[i];
        s+=2*std::pow(pi,2.5)*acc;count=0;
    };
    for(auto&x:a)for(auto&y:b){
        if(x.e.size()==1 && y.e.size()==1 && degree(x.e[0].l)==0 && degree(y.e[0].l)==0){
            p[count]=x.p;q[count]=y.p;r2[count]=norm2(sub(x.r,y.r));
            w[count]=x.w*y.w*x.e[0].c*y.e[0].c;
            if(++count==B)flush();
        }else s+=x.w*y.w*repulsion(x,y);
    }
    if(count)flush();
    return s;
}
double eri_derivative(const Context&c,int i,int j,int atom,int axis){
    auto ab=c.ids[i],cd=c.ids[j];
    const int ids[]={ab[0],ab[1],cd[0],cd[1]};
    double value=0.;
    for(auto&a:c.ao[ids[0]])for(auto&b:c.ao[ids[1]])
    for(auto&d:c.ao[ids[2]])for(auto&e:c.ao[ids[3]]){
        const std::array<G,4> gs={a,b,d,e};
        const double w=a.w*b.w*d.w*e.w;
        for(int s=0;s<4;++s)if(c.atoms[ids[s]]==atom){
            value+=w*derivative(gs[s],axis,[&](G x){
                auto t=gs;t[s]=x;
                return repulsion(pair(t[0],t[1]),pair(t[2],t[3]));
            });
        }
    }
    return value;
}
}

extern "C" {
int perc_openmp(){
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}
double perc_boys(int n,double t){return boys(n,t);}
void* perc_create(int n,const int* offsets,const int* angular,const int* atoms,
                  const double* centers,const double* exponents,const double* weights){
    try{
        auto c=std::make_unique<Context>();c->n=n;c->ao.resize(n);c->atoms.assign(atoms,atoms+n);
        for(int i=0;i<n;++i){
            for(int j=offsets[i];j<offsets[i+1];++j)
                c->ao[i].push_back({exponents[j],weights[j],
                  {centers[3*i],centers[3*i+1],centers[3*i+2]},
                  {angular[3*i],angular[3*i+1],angular[3*i+2]}});
            for(int j=0;j<=i;++j)c->ids.push_back({i,j});
        }
        c->pairs.resize(c->ids.size());
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic) if(c->ids.size()>16)
        #endif
        for(int k=0;k<(int)c->ids.size();++k){
            auto ij=c->ids[k];auto &out=c->pairs[k];
            for(auto&a:c->ao[ij[0]])for(auto&b:c->ao[ij[1]])out.push_back(pair(a,b));
        }
        return c.release();
    }catch(...){return nullptr;}
}
void perc_destroy(void*ctx){delete static_cast<Context*>(ctx);}
void perc_one(void*ctx,int nc,const double* xyz,const double*z,double*S,double*T,double*Vout){
    auto&c=*static_cast<Context*>(ctx);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if(c.ids.size()>16)
    #endif
    for(int k=0;k<(int)c.ids.size();++k){
        auto ij=c.ids[k];double s=0.,t=0.,v=0.;
        for(auto&a:c.ao[ij[0]])for(auto&b:c.ao[ij[1]]){
            s+=a.w*b.w*overlap(a,b);t+=a.w*b.w*kinetic(a,b);
        }
        for(auto&p:c.pairs[k])for(int j=0;j<nc;++j)
            v-=p.w*z[j]*attraction(p,{xyz[3*j],xyz[3*j+1],xyz[3*j+2]});
        int i=ij[0]*c.n+ij[1],j=ij[1]*c.n+ij[0];
        S[i]=S[j]=s;T[i]=T[j]=t;Vout[i]=Vout[j]=v;
    }
}
void perc_column(void*ctx,int pivot,double*out){
    auto&c=*static_cast<Context*>(ctx);int m=(int)c.pairs.size();
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if(m>16)
    #endif
    for(int i=0;i<m;++i)out[i]=eri(c.pairs[i],c.pairs[pivot<0?i:pivot]);
}
void perc_column_masked(void*ctx,int pivot,const int*active,double*out){
    auto&c=*static_cast<Context*>(ctx);int m=(int)c.pairs.size();
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if(m>16)
    #endif
    for(int i=0;i<m;++i)out[i]=active[i]&&active[pivot]?eri(c.pairs[i],c.pairs[pivot]):0.;
}
void perc_column_derivative(void*ctx,int pivot,int atom,int axis,double*out){
    auto&c=*static_cast<Context*>(ctx);int m=(int)c.pairs.size();
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if(m>16)
    #endif
    for(int i=0;i<m;++i)out[i]=eri_derivative(c,i,pivot,atom,axis);
}
void perc_gradient(void*ctx,int nq,int nc,int include_eri,const double*xyz,const double*z,
                   const double*P,const double*W,double*out){
    auto&c=*static_cast<Context*>(ctx);int n=c.n;
    std::fill(out,out+3*nc,0.);
    for(int i=0;i<nq;++i)for(int j=i+1;j<nc;++j){
        V d={xyz[3*i]-xyz[3*j],xyz[3*i+1]-xyz[3*j+1],xyz[3*i+2]-xyz[3*j+2]};
        double f=-z[i]*z[j]/std::pow(norm2(d),1.5);
        for(int k=0;k<3;++k){out[3*i+k]+=f*d[k];out[3*j+k]-=f*d[k];}
    }
    #ifdef _OPENMP
    #pragma omp parallel if(n>3)
    #endif
    {
        std::vector<double> g(3*nc,0.);
        auto core=[&](const G&a,const G&b){
            auto p=pair(a,b);double v=kinetic(a,b);
            for(int j=0;j<nc;++j)v-=z[j]*attraction(p,{xyz[3*j],xyz[3*j+1],xyz[3*j+2]});
            return v;
        };
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic)
        #endif
        for(int i=0;i<n;++i)for(int j=0;j<n;++j)
        for(auto&a:c.ao[i])for(auto&b:c.ao[j]){
            double w=a.w*b.w,p=P[i*n+j],ew=W[i*n+j];
            for(int k=0;k<3;++k){
                g[3*c.atoms[i]+k]+=w*(p*derivative(a,k,[&](G x){return core(x,b);})-ew*derivative(a,k,[&](G x){return overlap(x,b);}));
                g[3*c.atoms[j]+k]+=w*(p*derivative(b,k,[&](G x){return core(a,x);})-ew*derivative(b,k,[&](G x){return overlap(a,x);}));
            }
            auto ab=pair(a,b);
            for(int m=0;m<nc;++m)for(int k=0;k<3;++k)
                g[3*m+k]-=w*p*z[m]*attraction(ab,{xyz[3*m],xyz[3*m+1],xyz[3*m+2]},k);
        }
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic)
        #endif
        for(int i=0;i<(include_eri?n:0);++i)for(int j=0;j<n;++j)for(int k=0;k<n;++k)for(int l=0;l<n;++l){
            double weight=.5*P[i*n+j]*P[k*n+l]-.25*P[i*n+k]*P[j*n+l];
            if(weight==0.)continue;
            int ids[]={i,j,k,l};
            for(auto&a:c.ao[i])for(auto&b:c.ao[j])for(auto&d:c.ao[k])for(auto&e:c.ao[l]){
                std::array<G,4> gs={a,b,d,e};
                double w=weight*a.w*b.w*d.w*e.w;
                for(int s=0;s<4;++s)for(int axis=0;axis<3;++axis){
                    auto f=[&](G x){auto t=gs;t[s]=x;return repulsion(pair(t[0],t[1]),pair(t[2],t[3]));};
                    g[3*c.atoms[ids[s]]+axis]+=w*derivative(gs[s],axis,f);
                }
            }
        }
        #ifdef _OPENMP
        #pragma omp critical
        #endif
        {for(int i=0;i<3*nc;++i)out[i]+=g[i];}
    }
    for(int i=0;i<3*nc;++i)out[i]=-out[i];
}
}
