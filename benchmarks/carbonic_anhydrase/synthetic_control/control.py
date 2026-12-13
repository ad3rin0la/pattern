"""Synthetic six-orbital, six-electron Hubbard relay; NOT carbonic anhydrase data."""
import itertools as it, json, csv, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import eigsh
from scipy.linalg import svd
ROOT=Path(__file__).resolve().parent
KCAL=627.509474

def spinbasis(n,k):
    bits=[sum(1<<i for i in c) for c in it.combinations(range(n),k)]
    ix={b:i for i,b in enumerate(bits)}
    occ=np.array([[(b>>p)&1 for p in range(n)] for b in bits]); hops=[]
    for p in range(n-1):
        row=[];col=[]
        for j,b in enumerate(bits):
            if ((b>>p)^(b>>(p+1)))&1:
                row.append(ix[b^(3<<p)]);col.append(j)
        hops.append(csr_matrix((np.ones(len(row)),(row,col)),shape=(len(bits),)*2))
    return bits,occ,hops

def operators(n):
    bits,occ,hop=spinbasis(n,n//2); d=len(bits); I=eye(d,format='csr')
    occs=np.repeat(occ,d,axis=0)+np.tile(occ,(d,1)); double=np.repeat(occ,d,axis=0)*np.tile(occ,(d,1))
    Hops=[kron(t,I,format='csr')+kron(I,t,format='csr') for t in hop]
    dip=occs@np.linspace(-1,1,n)
    return bits,occs,double,Hops,dip

def hamiltonian(n,q,field=0,offset=0):
    bits,occ,du,hop,dip=operators(n)
    x=np.linspace(-1,1,n); eps=.025*q*x+.012*(x*x)+offset*np.cos(np.pi*x)
    t=.06*(1+.25*q*np.cos(np.pi*np.arange(n-1)/(n-2)))
    H=diags(occ@eps+.15*du.sum(axis=1)-field*dip,format='csr')
    dH=diags(occ@(.025*x),format='csr')
    for i,T in enumerate(hop):
        H-=t[i]*T; dH-=.015*np.cos(np.pi*i/(n-2))*T
    return H,dH,dip,bits,eps,t

def exact(H):
    val,vec=eigsh(H,k=1,which='SA',tol=1e-12,v0=np.random.default_rng(19).normal(size=H.shape[0])); return val[0],vec[:,0]

def compress(v,bits,n,cap,order):
    # Convert alpha-major beta-minor determinant amplitudes to local occupation basis.
    # Fermion sign for reordering alpha-then-beta creation to interleaved orbital order.
    d=len(bits); idx=[];sign=[]
    for a in bits:
        for b in bits:
            idx.append(tuple(((a>>p)&1)+2*((b>>p)&1) for p in order))
            seq=[2*p for p in range(n) if a>>p&1]+[2*p+1 for p in range(n) if b>>p&1]
            rank={2*p+s:2*j+s for j,p in enumerate(order) for s in (0,1)}
            inv=sum(rank[z]>rank[w] for j,z in enumerate(seq) for w in seq[j+1:]);sign.append((-1)**inv)
    idx=tuple(np.array(idx).T);sign=np.array(sign); T=np.zeros((4,)*n);T[idx]=v*sign
    cores=[]; r=1; smax=0; entropy=[]
    for j in range(n-1):
        u,s,w=svd(T.reshape(r*4,-1),full_matrices=False,lapack_driver='gesvd'); p=s*s; p=p[p>1e-15]; p/=p.sum();entropy.append(float(-np.sum(p*np.log(p))));rnew=min(cap,len(s)); cores.append(u[:,:rnew].reshape(r,4,rnew));T=s[:rnew,None]*w[:rnew];r=rnew;smax=max(smax,r)
    cores.append(T.reshape(r,4,1));T=cores[0]
    for c in cores[1:]:T=np.tensordot(T,c,axes=([-1],[0]))
    full=T.squeeze((0,-1)); out=full[idx]*sign; sector_weight=float(out@out);out/=np.linalg.norm(out)
    return out,sum(c.size for c in cores),sector_weight,max(entropy)

def write_fcidump(path,n,eps,t):
    with open(path,'w') as f:
        f.write(f'&FCI NORB={n}, NELEC={n}, MS2=0,\n ORBSYM='+','.join(['1']*n)+', ISYM=1,\n&END\n')
        for i in range(n):f.write(f'{.15:.16e} {i+1} {i+1} {i+1} {i+1}\n')
        for i in range(n):f.write(f'{eps[i]:.16e} {i+1} {i+1} 0 0\n')
        for i in range(n-1):f.write(f'{-t[i]:.16e} {i+2} {i+1} 0 0\n')
        f.write('0.0 0 0 0 0\n')

def main():
    start=time.perf_counter();rows=[]; refs=[]; n=6;step=1e-4;dfield=1e-4
    out=ROOT/'synthetic_fcidump';out.mkdir(exist_ok=True)
    for i,q in enumerate(np.linspace(-1,1,10)):
        H,D,mu,bits,eps,t=hamiltonian(n,q); E,v=exact(H); force=-float(v@(D@v)); moment=float(v@(mu*v));
        fd=-(exact(hamiltonian(n,q+step)[0])[0]-exact(hamiltonian(n,q-step)[0])[0])/(2*step)
        ep,vp=exact(hamiltonian(n,q,dfield)[0]);em,vm=exact(hamiltonian(n,q,-dfield)[0]);alpha=-(ep+em-2*E)/dfield**2
        refs.append(dict(point=i,q=float(q),energy_Eh=float(E),force_Eh_per_q=force,force_fd=fd,dipole_model=moment,polarizability_model=alpha))
        write_fcidump(out/f'{i:02d}.FCIDUMP',n,eps,t)
        for label,order in [('chain',list(range(n))),('interleaved',[0,3,1,4,2,5])]:
            for cap in (2,4,8,16,32,64):
                w,c,weight,ent=compress(v,bits,n,cap,order);wp,*_=compress(vp,bits,n,cap,order);wm,*_=compress(vm,bits,n,cap,order)
                er=float(w@(H@w)); # response from compressed wavefunction dipoles, avoiding subtractive energy cancellation
                ar=float((wp@(mu*wp)-wm@(mu*wm))/(2*dfield))
                rows.append(dict(point=i,order=label,cap=cap,parameters=c,sector_weight=weight,energy_error_kcal=(er-E)*KCAL,force_error=abs(-w@(D@w)-force),dipole_error=abs(w@(mu*w)-moment),alpha_error=abs(ar-alpha),max_retained_entropy=ent))
    # Independently select minimum cap per observable (oracle audit, not trained policy).
    thresholds={'energy_error_kcal':.1,'force_error':1e-4,'dipole_error':1e-3,'alpha_error':.05};summary={}
    for key,tol in thresholds.items():
        selected=[min([r for r in rows if r['point']==i and r['order']=='chain' and r[key]<=tol],key=lambda r:r['cap'])['cap'] for i in range(10)]
        summary[key]={'tolerance':tol,'selected_caps':selected,'mean_cap':float(np.mean(selected))}
    for name,records in [('control_reference.csv',refs),('control_rank_audit.csv',rows)]:
        with open(ROOT/name,'w') as f: wr=csv.DictWriter(f,fieldnames=records[0].keys());wr.writeheader();wr.writerows(records)
    # Dimensional scaling using independent sparse exact diagonalization for <= 8 sites.
    scaling=[]
    for m in (4,6,8):
        st=time.perf_counter();H,*_=hamiltonian(m,.0);e,_=exact(H);scaling.append(dict(orbitals=m,determinants=H.shape[0],energy_Eh=float(e),seconds=time.perf_counter()-st))
    result=dict(provenance='synthetic Hubbard model; no enzyme geometries, no native PERC DMRG',max_force_fd_error=max(abs(r['force_fd']-r['force_Eh_per_q']) for r in refs),max_energy_rank64_error=max(abs(r['energy_error_kcal']) for r in rows if r['cap']==64),observable_caps=summary,scaling=scaling,elapsed_seconds=time.perf_counter()-start)
    (ROOT/'control_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
