"""Fixed-chart hybrid PERC integration; orbital Hamiltonians are unchanged.

All supplied templates and sources must use the same units and moving
orbital frame as PERC. Spectral features are scalar invariant geometry,
not fermionic wavefunctions. No implicit real-space/orbital identification.
"""
from dataclasses import dataclass
import torch
from .hyperspherical import spectral_features


@dataclass(frozen=True)
class SpectralResolution:
    order: int
    rank: int
    angular_degree: int
    fidelity: str

    def __post_init__(self):
        if min(self.order,self.rank)<1 or self.angular_degree<0 or not self.fidelity:
            raise ValueError("invalid independent resolution controls")


def smooth_gate(radius,lower,upper):
    """C2 compact switch: 1 below lower, 0 above upper."""
    if not upper>lower:
        raise ValueError("invalid gate interval")
    t=((radius-lower)/(upper-lower)).clamp(0,1)
    return 1-t.pow(3)*(10-15*t+6*t.square())


def chart_features(positions,masses,cells,kmax,*,angular_caps=None,gates=None):
    """Fixed-width feature chart. Caps are fixed for a force trajectory.
    Optional differentiable gates (scalar per angular channel) retain
    their derivatives. A gate is not a change to the wavefunction basis.
    """
    features=spectral_features(positions,masses,cells,kmax)
    out={}
    for c,v in features.items():
        cap=kmax if angular_caps is None else angular_caps[c]
        if not 0<=cap<=kmax:
            raise ValueError("invalid angular cap")
        degrees=torch.arange(1,len(v)-1,device=v.device)*2
        mask=(degrees<=cap).to(v)
        if gates is not None:
            g=torch.as_tensor(gates[c]).to(v)
            if g.shape!=mask.shape or not torch.isfinite(g).all():
                raise ValueError("invalid spectral gates")
            mask=mask*g
        out[c]=torch.cat((v[:2],v[2:]*mask))
    return out


def spectral_parameters(positions,masses,representation,stalk_dims,sheaf_model,
                        coupling_model,templates,sources,*,kmax,latent_rank,
                        angular_caps=None,gates=None,max_stalk_dofs=512,
                        coupling_features=None):
    """Build the SAME K,b,W,quartic,beta chart used by the native SU(2)
    variational solver and coupled_molecular_forces. The existing model
    generates compatible cover maps using a shared latent frame.
    Caller may append physical coupling features using a callable.
    """
    from .hierarchical_incidence import energetic_sheaf_quadratic
    cells=tuple(sorted(representation.complex.closure,key=lambda c:(len(c),c)))
    features=chart_features(positions,masses,cells,kmax,
                            angular_caps=angular_caps,gates=gates)
    maps,metrics,weights=sheaf_model(representation,features,stalk_dims,
                                    latent_rank=latent_rank)
    # Distinguish local stalk channels without encoding atom identities.
    if coupling_features is None:
        coupling_features={c:torch.cat((features[c].expand(stalk_dims[c],-1),
            torch.eye(stalk_dims[c],dtype=features[c].dtype,device=features[c].device)
            if stalk_dims[c]==sheaf_model.max_stalk else
            torch.eye(sheaf_model.max_stalk,dtype=features[c].dtype,device=features[c].device)[:stalk_dims[c]]),dim=1)
            for c in cells}
    else:
        coupling_features=coupling_features(features)
    W,q,beta=coupling_model(coupling_features,templates)
    chart=energetic_sheaf_quadratic(representation,stalk_dims,maps,metrics,
                                   weights,sources,max_dofs=max_stalk_dofs)
    K,b,offsets=chart["stiffness"],chart["source"],chart["offsets"]
    if set(W)!=set(offsets) or set(q)!=set(offsets) or set(beta)!=set(offsets):
        raise ValueError("coupling chart mismatch")
    W={c:(W[c] if c in representation.complex.active else torch.zeros_like(W[c])) for c in offsets}
    return dict(K=K,b=b,W=torch.cat([W[c] for c in offsets]),
                quartic=torch.cat([q[c] for c in offsets]),
                beta=torch.cat([beta[c] for c in offsets]))


def solve_hybrid(source,positions,masses,representation,stalk_dims,sheaf_model,
                 coupling_model,templates,sources,*,kmax,latent_rank,
                 angular_caps=None,gates=None,coupling_features=None,
                 max_stalk_dofs=512,**solver_options):
    """Use existing integral columns and SU(2) nonlinear tensor embedding.
    Orbital count/spin/fermionic algebra are unchanged. Fixed representation.
    """
    from .compression.variational_response import nonlinear_tensor_embedding
    if representation.fidelity!="dmrg" or representation.precision!="float64" or representation.spatial_level!=0:
        raise ValueError("fixed float64 correlated chart required")
    if set(solver_options)&{"tree","cap"}:
        raise ValueError("representation owns tree and rank")
    p=spectral_parameters(positions,masses,representation,stalk_dims,sheaf_model,
        coupling_model,templates,sources,kmax=kmax,latent_rank=latent_rank,
        angular_caps=angular_caps,gates=gates,coupling_features=coupling_features,
        max_stalk_dofs=max_stalk_dofs)
    return nonlinear_tensor_embedding(source,**p,tree=representation.tree,
                                      cap=representation.rank,**solver_options)


def force_environment(masses,representation,stalk_dims,sheaf_model,coupling_model,
                      template_builder,source_builder,*,kmax,latent_rank,
                      angular_caps=None,gate_builder=None,coupling_features=None,
                      max_stalk_dofs=512,extra_builder=None):
    """Callback for coupled_molecular_forces. Builders receive live geometry
    and moving orbital frame; never detach them. Valid only on a fixed
    orbital/representation chart and within the force driver's limits.
    """
    def environment(r,X,mol):
        p=spectral_parameters(r,masses,representation,stalk_dims,sheaf_model,
            coupling_model,template_builder(r,X,mol),source_builder(r,X,mol),
            kmax=kmax,latent_rank=latent_rank,angular_caps=angular_caps,
            gates=None if gate_builder is None else gate_builder(r),
            coupling_features=coupling_features,max_stalk_dofs=max_stalk_dofs)
        if extra_builder is not None:
            p["extra_energy"]=extra_builder(r,X,mol)
        return p
    return environment


def align_subspace(previous,current,*,min_overlap=1e-6):
    """Polar alignment of orthonormal state blocks, not individual
    eigenvectors. Offline/sector tracking; not an eigenvector derivative.
    Reject loss of overlap instead of silently changing state identity.
    """
    if previous.shape!=current.shape or previous.ndim!=2:
        raise ValueError("equal state-block shapes required")
    I=torch.eye(previous.shape[1],dtype=previous.dtype,device=previous.device)
    if not torch.allclose(previous.mH@previous,I,atol=1e-8,rtol=0) or not torch.allclose(current.mH@current,I,atol=1e-8,rtol=0):
        raise ValueError("orthonormal state blocks required")
    U,s,Vh=torch.linalg.svd(current.mH@previous)
    if float(s[-1].detach())<min_overlap:
        raise RuntimeError("state block lost overlap")
    return current@(U@Vh),s


def cusp_log_factor(electrons,nuclei,charges,spins,*,range_parameter=1.):
    """Atomic-unit explicit real-space Jastrow candidate (not integrated
    into orbital solver). Spin labels identify equal-spin pairs. The
    short-distance log slopes are -Z, 1/2 opposite, 1/4 equal spin.
    Positive symmetric factor for simultaneous electron/spin permutation.
    Exact coalescence force is nonanalytic; use away from coincidence.
    """
    if range_parameter<=0:
        raise ValueError("positive range required")
    if electrons.ndim!=2 or electrons.shape[-1]!=3 or nuclei.ndim!=2 or nuclei.shape[-1]!=3:
        raise ValueError("Cartesian coordinates required")
    Z=torch.as_tensor(charges).to(electrons)
    s=torch.as_tensor(spins,device=electrons.device)
    if Z.shape!=(len(nuclei),) or s.shape!=(len(electrons),):
        raise ValueError("charge/spin shape mismatch")
    ren=torch.linalg.vector_norm(electrons[:,None]-nuclei[None],dim=-1)
    i,j=torch.triu_indices(len(electrons),len(electrons),offset=1,device=electrons.device)
    ree=torch.linalg.vector_norm(electrons[i]-electrons[j],dim=-1)
    a=torch.where(s[i]==s[j],.25,.5).to(electrons)
    return -(Z[None]*ren/(1+range_parameter*ren)).sum()+(a*ree/(1+range_parameter*ree)).sum()


def connected_correction(positions,cell_energies,*,lower,upper):
    """Add precomputed CONNECTED (e.g. Mobius) short-range increments
    with smooth pair-product gates. Cross-fragment corrections vanish
    exactly beyond upper; physical long-range interactions stay in the
    caller's baseline. Does not establish electronic size consistency.
    """
    E=positions.sum()*0
    for c,e in cell_energies.items():
        gate=positions.new_ones(())
        for k,i in enumerate(c):
            for j in c[k+1:]:
                gate=gate*smooth_gate(torch.linalg.vector_norm(positions[i]-positions[j]),lower,upper)
        E=E+gate*e
    return E


@dataclass(frozen=True)
class SpectralCandidate:
    """Extend an existing representation with independent cell angular caps.
    Caps use canonical sorted (cell, degree) tuples, fixed per candidate.
    """
    representation: object
    angular_caps: tuple
    def __post_init__(self):
        caps=dict(self.angular_caps)
        if len(caps)!=len(self.angular_caps) or set(caps)!=set(self.representation.complex.closure):
            raise ValueError("one angular degree per closure cell required")
        if any(not isinstance(k,int) or k<0 for k in caps.values()):
            raise ValueError("nonnegative integer angular degrees required")


def select_spectral_candidates(candidates,evaluate,tolerances,*,max_evaluations=100,
                               topology_audit=None):
    """Joint search over physical topology, order, rank, fidelity and K.
    evaluate(candidate) returns (state,cost,error_bounds) in common units.
    No proxy is substituted for missing energy, force or response labels.
    For independently resolved observables, run with separate tolerances
    and share a common conservative energy chart for energy/force.
    """
    from .topology_refinement import select_representation
    return select_representation(candidates,evaluate,tolerances,
        max_evaluations=max_evaluations,topology_audit=topology_audit)


def blend_spectral_energies(energies,weights):
    """Differentiable fixed collection of energy charts. All energies must
    share the same reference and physical units. Caller provides smooth
    nonnegative partition of unity; autograd retains transition forces.
    Not a variational wavefunction interpolation.
    """
    if energies.ndim!=1 or weights.shape!=energies.shape or not torch.isfinite(energies).all() or not torch.isfinite(weights).all():
        raise ValueError("finite chart energies and weights required")
    if (weights.detach()<0).any() or not torch.allclose(weights.detach().sum(),weights.new_ones(()),atol=1e-10,rtol=0):
        raise ValueError("partition of unity required")
    return energies@weights
