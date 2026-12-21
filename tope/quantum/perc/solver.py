"""Unified PERC molecular solver interface.

One public energy/force contract: eV and angstrom, explicit electronic
reference and backend. Native reference engines are retained as numerical
kernels; learned potentials never silently masquerade as exact solvers.
"""
from dataclasses import dataclass,field
import math
import torch
from .integrals import BOHR_PER_ANGSTROM

HA=27.211386245988

@dataclass
class SolverResult:
    energy: torch.Tensor
    forces: object
    method: str
    backend: str
    reference: str
    diagnostics: dict=field(default_factory=dict)
    mm_forces: object=None

class PERCSolver:
    """Default auto dispatch: reference unless a trained model is bound.

    A model must have a declared reference and trained checkpoint.
    Native method names: rhf, rks, dmrg, polarizable_rhf.
    External method names use pyscf:<method>; user can register others.
    A registered backend receives z, R (angstrom), forces, and options,
    and must return SolverResult in eV/angstrom.
    """
    def __init__(self,model=None,*,reference=None,trained=False):
        if model is not None and (not trained or not reference):
            raise ValueError("bind trained model and explicit reference convention")
        self.model=model;self.reference=reference;self.backends={}
    def register(self,name,callback):
        if not name or not callable(callback) or name in self.backends:raise ValueError("invalid backend")
        self.backends[name]=callback
    def solve_electronic_field(self, operator, occupations, **options):
        """Joint charge-preserving MPO/MPS rank adaptation with certificates.

        Energy uses the units of the input operator. Returns (state result,
        operator trial records), not the geometry/force SolverResult. A
        learned state may be supplied as initial_state; its physical
        correctness is audited on this operator.
        """
        from .correlation_field import solve_adaptive_tensor_field
        return solve_adaptive_tensor_field(operator, occupations, **options)

    def solve_density_fitted_field(self, h, factors, occupations, *,
                                   operator_build=None, **options):
        """Correlated charge-block DMRG from real orthonormal orbital factors.

        The operator certificate is relative to supplied factors; caller must
        separately budget upstream integral fitting error.
        """
        from .density_fitted_blocks import density_fitted_charge_mpo
        op = density_fitted_charge_mpo(h, factors, **dict(operator_build or {}))
        return self.solve_electronic_field(op, occupations, **options)

    def solve_electronic_block_response(self, operator, state, sources, **options):
        """Shared charge-MPS static correction vectors; represented-MPO units."""
        from .block_response import solve_block_response
        return solve_block_response(operator, state, sources, **options)

    def solve_dnc_response(self, operator, state, sources, *, engine, frame, **options):
        """Stateful Transformer/DNC routing with native residual-certified fallback.

        Caller owns the engine and explicitly versions the orbital frame.
        Returned DNCResponse contains native response and routing diagnostics.
        No learned memory updates occur on the energy/force path.
        """
        from .dnc_transformer import DNCTransformer
        if not isinstance(engine, DNCTransformer):
            raise TypeError("engine must be a DNCTransformer")
        return engine.solve(operator, state, sources, frame=frame, **options)

    def solve_physical_instruction(self, operator, occupations, sources, *, engine, frame,
                                   ground_options=None, response_options=None):
        """Single EN→DNC route, reusing the same Hamiltonian/cache and rank policy."""
        from .physical_instruction import PhysicalInstructionEngine
        if not isinstance(engine,PhysicalInstructionEngine):
            raise TypeError("expected PhysicalInstructionEngine")
        g=engine.ground(operator,occupations,frame=frame,**dict(ground_options or {}))
        if not g.certificate.eigenpair_converged:
            return g,None
        if ground_options and ground_options.get("ground_lower_bound") is not None and not g.certificate.ground_certified:
            return g,None
        return g,engine.solve(operator,g.state,sources,frame=frame,**dict(response_options or {}))

    def evolve_electronic_field(self, state, dt, steps, **options):
        """Hubbard bond-gate dynamics and time-integrated Stokes flux audit."""
        from .correlation_field import hubbard_trajectory
        return hubbard_trajectory(state, dt, steps, **options)

    def solve_molecular_poisson_field(self, atomic_numbers, positions_bohr, *, charge=0,
                                       spin=0, occupations=None, field_options=None,
                                       operator_options=None, **options):
        """Finite-basis quantum Poisson fields and charge-MPS, atomic units.

        Returns the electronic wavefunction, density/potential readout and
        residual certificate. No dense ERIs are assembled. The default basis
        supports H/He; no nuclear forces or general angular shells yet.
        """
        from .poisson_quantum import molecular_poisson_fields, solve_poisson_quantum
        molecule = molecular_poisson_fields(atomic_numbers, positions_bohr,
                                             charge=charge, **dict(field_options or {}))
        return solve_poisson_quantum(molecule, spin=spin, occupations=occupations,
                                      operator_options=operator_options, **options)

    def solve_molecular_field(self, atomic_numbers, positions_bohr, *, charge=0,
                              spin=0, occupations=None, max_ao=8,
                              operator_build=None, **options):
        """Small-molecule correlated tensor-field reference, atomic units.

        Uses native STO-3G integral generation and symmetric orthogonalized
        AOs, then matrix-free charge-resolved MPS. No forces; full ERI input
        is limited by max_ao, and a large MPO is separately allocation-capped.
        spin is N_alpha-N_beta, not total spin. Explicit occupations or a
        proposed warm state can improve the initial variational chart.
        """
        import numpy as np
        from .integrals import molecular_integrals
        from .correlation_field import molecular_operator, Q

        if int(charge) != charge or int(spin) != spin:
            raise ValueError("integer charge and spin projection required")
        ints = molecular_integrals(atomic_numbers, positions_bohr,
                                   charge=int(charge), max_ao=max_ao,
                                   eri_format="dense")
        to_array = lambda x: x.detach().cpu().numpy()
        S = to_array(ints.overlap)
        values, vectors = np.linalg.eigh(S)
        if np.min(values) <= 1e-10:
            raise ValueError("linearly dependent AO basis")
        X = (vectors / np.sqrt(values)) @ vectors.T
        h = X.T @ to_array(ints.core) @ X
        eri = np.einsum("pa,qb,rc,sd,pqrs->abcd", X, X, X, X,
                        to_array(ints.eri), optimize=True)
        n = len(h)
        electrons = int(ints.electrons)
        if (electrons + int(spin)) % 2:
            raise ValueError("electrons and spin projection are incompatible")
        nu = (electrons + int(spin)) // 2
        nd = electrons - nu
        if not (0 <= nu <= n and 0 <= nd <= n and n >= 2):
            raise ValueError("invalid electronic sector or fewer than two orbitals")
        if occupations is None:
            occupations = [int(i < nu) + 2 * int(i < nd) for i in range(n)]
        if (len(occupations) != n or any(x not in (0, 1, 2, 3) for x in occupations)
                or tuple(Q[list(occupations)].sum(axis=0)) != (nu, nd)):
            raise ValueError("initial occupation sector mismatch")
        build = dict(operator_build or {})
        if n > 2:
            build.setdefault("streaming_rank", 32)
        operator = molecular_operator(h, eri, constant=float(ints.constant), **build)
        return self.solve_electronic_field(operator, occupations, **options)

    def solve(self,z,R,*,method="auto",forces=True,charge=0,spin=0,
              adaptive_topology=True,tolerances=None,topology_options=None,**options):
        """Unified topology-aware execution; fixed kernels remain audit controls.

        With explicit native fragment groups or a frozen resolution policy,
        adaptation is the default. Without a chemically valid partition or
        audited policy, use the unmodified full-system representation and
        report that choice. Never infer fragment charges or a new PES.
        Tolerances are absolute eV and eV/angstrom for this molecular API.
        """
        z=torch.as_tensor(z,dtype=torch.long);R=torch.as_tensor(R)
        if not R.is_floating_point():R=R.double()
        if z.ndim!=1 or not len(z) or R.shape!=(len(z),3) or ((z<1)|(z>118)).any() or not torch.isfinite(R).all():
            raise ValueError("invalid molecular geometry")
        if not isinstance(adaptive_topology,bool):
            raise ValueError("adaptive_topology must be boolean")
        config=dict(topology_options or {})
        tol=dict(tolerances or {})
        if not adaptive_topology:
            if config or tol:raise ValueError("topology options require adaptive_topology=True")
            out=self._solve_fixed(z,R,method=method,forces=forces,charge=charge,spin=spin,**options)
            out.diagnostics.setdefault("topology",{"mode":"fixed","reason":"explicit reference control"})
            return out
        if set(tol)-{"energy","forces"} or any(not math.isfinite(v) or v<0 for v in tol.values()):
            raise ValueError("molecular topology tolerances support finite energy and forces only")
        if "forces" in tol and not forces:raise ValueError("force audit requires forces=True")
        chosen=method
        if chosen=="auto" and self.model is None:chosen="rhf" if spin==0 else "pyscf:uhf"
        if "policy" in config:
            policy=config.pop("policy")
            if config or options or not self.reference or charge or spin:
                raise ValueError("frozen topology policy owns chart options and charge/spin convention")
            if tol:raise ValueError("set tolerances when building the frozen topology policy")
            a=policy.evaluate(torch.as_tensor(R),audit=True)
            return SolverResult(a.energy,a.forces if forces else None,"adaptive","adaptive",self.reference,
                       dict(active=a.active,weights=a.weights,audit=a.audit,transition_forces=a.transition_forces,
                            topology={"mode":"conservative charts","pointwise_only":False}))
        if chosen in ("rhf","rks","dmrg") and ("groups" in config or "groups" in options):
            if "groups" in config and "groups" in options:raise ValueError("duplicate fragment groups")
            if "groups" in options:config["groups"]=options.pop("groups")
            if "method" in config:raise ValueError("use method to select electronic fidelity")
            for public,internal in (("energy","energy_tol"),("forces","force_tol")):
                if public in tol:
                    if internal in config:raise ValueError("duplicate tolerance")
                    config[internal]=tol[public]
            for k in ("fragment_charges","cutoff","max_order","max_candidates","max_subsets","seeds","batch","energy_tol","force_tol","subset_options","full_options","correlation","bound_provider","bound_kind","electronic_bound_provider","candidate_device"):
                if k in options:
                    if k in config:raise ValueError("duplicate topology option: "+k)
                    config[k]=options.pop(k)
            if "options" in config and options:raise ValueError("duplicate electronic options")
            config.setdefault("options",options)
            chart,state,d=plan_native_fragments(self,z,R,charge=charge,spin=spin,forces=forces,method=chosen,**config)
            if not d["converged"]:raise RuntimeError("native topology audit failed: "+str(d))
            e,f,_=state
            d["topology"]={"mode":"adaptive fragments","pointwise_only":True}
            return SolverResult(e,f,chosen,"native",d["reference"],d)
        if config or tol:raise ValueError("this solver needs an explicit supported topology chart or native fragment partition")
        out=self._solve_fixed(z,R,method=method,forces=forces,charge=charge,spin=spin,**options)
        out.diagnostics.setdefault("topology",{"mode":"full representation","reason":"no audited adaptive partition supplied"})
        return out

    def solve_fixed(self,z,R,**options):
        """Independent fixed-representation reference, never adapt recursively."""
        return self.solve(z,R,adaptive_topology=False,**options)

    def solve_active_space(self,source,positions,*,target,native_kernel,adaptive_topology=True,**options):
        """Native SU(2) active-space solve, in Hartree (centroids in angstrom).

        By default select correlation-informed trees and operator/state ranks
        under common observable tolerances. Fixed topology is an explicit
        reference control. Return the underlying model, operator, selected
        diagnostics, candidate records, and reference values.
        """
        from .compression.operator_schmidt import adaptive_schmidt_search,joint_schmidt_search
        if not isinstance(adaptive_topology,bool):raise ValueError("adaptive_topology must be boolean")
        if adaptive_topology:
            return adaptive_schmidt_search(source,positions,target=target,native_kernel=native_kernel,**options)
        return joint_schmidt_search(source,positions,target=target,native_kernel=native_kernel,**options)

    def solve_response(self,K,sources,*,affinity=None,adaptive_topology=True,dofs=1,max_groups=64,
                       vertices=None,frequencies=None,mass=None,damping=None,shift=0.,rtol=1e-9):
        """Full-operator response with optional physical hierarchy preconditioner."""
        from .hierarchical_response import topology_response,HierarchicalResponse,nonlinear_response
        if not isinstance(adaptive_topology,bool):raise ValueError("adaptive_topology must be boolean")
        if adaptive_topology and affinity is not None:
            return topology_response(K,affinity,sources,dofs=dofs,max_groups=max_groups,vertices=vertices,
                frequencies=frequencies,mass=mass,damping=damping,shift=shift,rtol=rtol)
        engine=HierarchicalResponse(K,mass=mass,damping=damping)
        if vertices is not None:
            return nonlinear_response(engine,sources,vertices,frequencies=frequencies,shift=shift,rtol=rtol)
        return engine.solve(sources,shift=shift,rtol=rtol)

    def solve_hodge_response(self,K,sources,*,chain,rank,metrics=None,mass=None,damping=None,coarse=None,omega=0.,shift=0.,rtol=1e-9,max_dense=2048):
        """Hodge-resolved full physical response in whitened coordinates."""
        from .complex import HodgeOperator
        from .hierarchical_response import HierarchicalResponse,hodge_response
        h=HodgeOperator(chain,rank,metrics,max_dense=max_dense)
        return hodge_response(HierarchicalResponse(K,mass=mass,damping=damping,coarse=coarse),h,sources,omega=omega,shift=shift,rtol=rtol)

    def solve_matrix_free_hodge_response(self,K,sources,*,chain,rank,metrics=None,mass=None,damping=None,omega=0.,shift=0.,rtol=1e-9):
        from .complex import MatrixFreeHodge
        from .hierarchical_response import HierarchicalResponse,matrix_free_hodge_response
        return matrix_free_hodge_response(HierarchicalResponse(K,mass=mass,damping=damping),MatrixFreeHodge(chain,rank,metrics,rtol=rtol),sources,omega=omega,shift=shift,rtol=rtol)

    def coupled_molecular_forces(self,atomic_numbers,positions,environment,**options):
        """Bounded conservative fixed-chart molecular force, atomic units."""
        from .gradients import coupled_molecular_forces
        return coupled_molecular_forces(atomic_numbers,positions,environment,**options)

    def solve_tensor_energetic_sheaf(self,source,representation,stalk_dims,maps,metrics,weights,sources,couplings,quartic,beta,**options):
        from .electronic import nonlinear_tensor_sheaf_active_space
        return nonlinear_tensor_sheaf_active_space(source,representation,stalk_dims,maps,metrics,weights,sources,couplings,quartic,beta,**options)

    def solve_learned_tensor_energetic_sheaf(self,source,representation,stalk_dims,sheaf_model,coupling_model,sheaf_features,coupling_features,templates,sources,**options):
        from .electronic import learned_tensor_sheaf
        return learned_tensor_sheaf(source,representation,stalk_dims,sheaf_model,coupling_model,sheaf_features,coupling_features,templates,sources,**options)

    def solve_learned_nonlinear_energetic_sheaf(self,sector,representation,stalk_dims,sheaf_model,coupling_model,sheaf_features,coupling_features,templates,sources,**options):
        from .compression.direct_integrals import IntegralColumns
        if isinstance(sector,IntegralColumns):
            return self.solve_learned_tensor_energetic_sheaf(sector,representation,stalk_dims,sheaf_model,coupling_model,sheaf_features,coupling_features,templates,sources,**options)
        from .electronic import learned_nonlinear_sheaf
        return learned_nonlinear_sheaf(sector,representation,stalk_dims,sheaf_model,coupling_model,sheaf_features,coupling_features,templates,sources,**options)

    def solve_adaptive_tensor_energetic_sheaf(self,source,initial,candidates,model,describe,coupling_model,coupling_features,sources,audit,tolerances,*,inner_options=None,**options):
        """Discrete learned adaptation of the nonlinear correlated tensor chart.
        Each chart is audited without determinants; independent observables
        remain caller-owned. Re-run chosen chart with grad enabled.
        """
        import numpy as np
        from .electronic import nonlinear_tensor_sheaf_active_space
        from .compression.variational_response import TensorEmbeddingFailure
        warm={}
        def inner(rep,b,context):
            f,A=coupling_features(rep,context)
            kw=dict(inner_options or {})
            if set(kw)&{"initial","differentiate","warm_model"}:raise ValueError("outer solver owns restart and differentiation")
            key=(rep.resolution.rank,repr(rep.resolution.tree))
            param=next(coupling_model.parameters())
            tensor=lambda v:torch.as_tensor(np.array(v,copy=True),dtype=param.dtype,device=param.device)
            order=sorted(rep.stalk_dims,key=lambda c:(len(c),c))
            guess=np.concatenate([context[c] if c in context and context[c].shape==(rep.stalk_dims[c],) else np.zeros(rep.stalk_dims[c]) for c in order]) if context else None
            with torch.no_grad():
                W,q,beta=coupling_model(f,A)
                if set(W)!=set(rep.stalk_dims):raise ValueError("coupling chart mismatch")
                out=nonlinear_tensor_sheaf_active_space(source,rep.resolution,rep.stalk_dims,
                    {c:tensor(v) for c,v in rep.restrictions.items()},{c:tensor(v) for c,v in rep.metrics.items()},
                    {c:tensor(v) for c,v in rep.weights.items()},b,{c:W[c] for c in rep.complex.active},q,beta,initial=guess,
                    warm_model=warm.get(key),differentiate=False,**kw)
            a=out["result"];warm[key]=a.model
            K,_=rep.stiffness()
            return dict(stalks={c:v.detach().cpu().numpy() for c,v in out["stalks"].items()},energy=float(a.energy),
                        residual=max(a.electronic_residual,a.stalk_residual),stiffness=K,electronic_tensor_model=a.model,nonlinear=a,inner_converged=True)
        if set(options)&{"snapshot_solver","reject_inner_exceptions"}:raise ValueError("tensor outer solver owns inner solve and rejection policy")
        if "cost" not in options:options["cost"]=lambda rep,s:float(s["nonlinear"].tangent_parameters+s["nonlinear"].diagnostics["operator_elements"]+s["stiffness"].nnz)
        return self.solve_energetic_sheaf(initial,candidates,model,describe,sources,audit,tolerances,snapshot_solver=inner,reject_inner_exceptions=(TensorEmbeddingFailure,),**options)

    def solve_adaptive_nonlinear_energetic_sheaf(self,sector,initial,candidates,model,describe,coupling_model,coupling_features,sources,audit,tolerances,*,inner_options=None,**options):
        """Audited discrete chart selection using nonlinear reciprocal states.

        coupling_features(snapshot,context) returns features and templates.
        Frozen snapshot tensors are intentionally detached in this outer
        selection. Re-evaluate the chosen chart with the learned solver for
        implicit gradients; no derivative through discrete selection.
        """
        from .compression.direct_integrals import IntegralColumns
        if isinstance(sector,IntegralColumns):
            return self.solve_adaptive_tensor_energetic_sheaf(sector,initial,candidates,model,describe,coupling_model,coupling_features,sources,audit,tolerances,inner_options=inner_options,**options)
        import numpy as np
        import torch
        from .electronic import nonlinear_sheaf_active_space
        def inner(rep,b,context):
            f,A=coupling_features(rep,context)
            kw=dict(inner_options or {})
            if set(kw)&{"initial","differentiate"}:raise ValueError("outer solver owns initial state and differentiation")
            if rep.resolution.precision!="float64" or rep.resolution.fidelity!="dmrg":raise ValueError("nonlinear active-space candidate requires float64 correlated fidelity")
            param=next(coupling_model.parameters())
            tensor=lambda x:torch.as_tensor(np.array(x,copy=True),dtype=param.dtype,device=param.device)
            with torch.no_grad():
                W,q,beta=coupling_model(f,A)
                if set(W)!=set(rep.stalk_dims):raise ValueError("one learned coupling chart per stalk required")
                order=sorted(rep.stalk_dims,key=lambda c:(len(c),c))
                guess=np.concatenate([context[c] if c in context and context[c].shape==(rep.stalk_dims[c],) else np.zeros(rep.stalk_dims[c]) for c in order]) if context else None
                result=nonlinear_sheaf_active_space(sector,rep.resolution,rep.stalk_dims,
                    {c:tensor(v) for c,v in rep.restrictions.items()},{c:tensor(v) for c,v in rep.metrics.items()},
                    {c:tensor(v) for c,v in rep.weights.items()},b,{c:W[c] for c in rep.complex.active},q,beta,initial=guess,differentiate=False,**kw)
            a=result["result"];K,_=rep.stiffness()
            return dict(stalks={c:v.detach().cpu().numpy() for c,v in result["stalks"].items()},energy=float(a.energy),
                        residual=max(a.electronic_residual,a.stalk_residual),stiffness=K,
                        electronic_wavefunction=result["wavefunction"].detach().cpu().numpy(),nonlinear=a,inner_converged=True)
        if "snapshot_solver" in options:raise ValueError("nonlinear outer solver owns inner stationary solve")
        return self.solve_energetic_sheaf(initial,candidates,model,describe,sources,audit,tolerances,snapshot_solver=inner,**options)

    def solve_nonlinear_energetic_sheaf(self,sector,representation,stalk_dims,maps,metrics,weights,sources,couplings,quartic,beta,**options):
        from .compression.direct_integrals import IntegralColumns
        if isinstance(sector,IntegralColumns):
            return self.solve_tensor_energetic_sheaf(sector,representation,stalk_dims,maps,metrics,weights,sources,couplings,quartic,beta,**options)
        from .electronic import nonlinear_sheaf_active_space
        return nonlinear_sheaf_active_space(sector,representation,stalk_dims,maps,metrics,weights,sources,couplings,quartic,beta,**options)

    def solve_coupled_energetic_sheaf(self,source,representation,couplings,sources,**options):
        """Reciprocal correlated active-space and frozen sheaf variational solve."""
        from .electronic import coupled_active_space
        return coupled_active_space(source,representation,couplings,sources,**options)

    def solve_adaptive_coupled_energetic_sheaf(self,source,initial,candidates,model,describe,couplings,sources,audit,tolerances,*,target,backend="su2",native_kernel=None,inner_options=None,**options):
        """Outer learned chart adaptation with reciprocal inner stationarity.
        source is a fixed orthonormal active space. A changing electronic
        basis needs a separate, audited orbital transport. Couplings are
        generated per snapshot, in declared common stalk coordinates.
        """
        import numpy as np
        def inner(rep,b,context):
            kw=dict(inner_options or {})
            if "initial_stalks" in kw:raise ValueError("outer solver owns initial stalks")
            initial={c:context[c] if c in context and context[c].shape==(d,) else np.zeros(d) for c,d in rep.stalk_dims.items()} if context else None
            # Explicitly dispatch the fidelity; fixed FCI is an independent
            # audit option, while native correlated charts use DMRG rank.
            if rep.resolution.fidelity!="dmrg":raise ValueError("coupled active-space charts require dmrg fidelity; RHF/RKS adapters are separate")
            out=self.solve_coupled_energetic_sheaf(source,rep,couplings(rep),b,target=target,backend=backend,native_kernel=native_kernel,initial_stalks=initial,**kw)
            K,_=rep.stiffness()
            return dict(stalks=out.stalks,energy=out.energy,residual=max(out.electronic_residual,out.stalk_residual),
                        stiffness=K,electronic_wavefunction=out.wavefunction.detach().cpu().numpy(),coupled=out,inner_converged=out.converged)
        if "snapshot_solver" in options:raise ValueError("coupled solver owns inner variational solve")
        return self.solve_energetic_sheaf(initial,candidates,model,describe,sources,audit,tolerances,snapshot_solver=inner,**options)

    def solve_energetic_sheaf(self,initial,candidates,model,describe,sources,audit,tolerances,**options):
        from .self_consistent_topology import self_consistent_energetic_sheaf
        return self_consistent_energetic_sheaf(initial,candidates,model,describe,sources,audit,tolerances,**options)

    def solve_native_energetic_sheaf(self,z,R,initial,candidates,model,describe,sources,audit,tolerances,*,groups,
                                      fragment_charges=None,forces=False,method_options=None,max_subsets=1000,**options):
        """Native closed-shell electronic fragment feedback to energetic sheaf.

        Each candidate uses actual RHF/RKS/DMRG fidelity and active support;
        DMRG rank sets bond_dim. Fixed geometry native calculations are
        cached by complete discrete resolution. describe(...,physical)
        receives energy/forces/Mobius increments/electronic diagnostics.
        The sheaf state does NOT modify the native Hamiltonian in this
        adapter. Reciprocal embedding requires a physical_evaluate provider.
        """
        z=torch.as_tensor(z,dtype=torch.long);R=torch.as_tensor(R,dtype=torch.double)
        groups=tuple(tuple(g) for g in groups);cache={}
        if "physical_evaluate" in options:raise ValueError("native adapter owns electronic evaluation")
        if len(groups)!=initial.complex.nsites or R.shape!=(len(z),3):raise ValueError("invalid native sheaf geometry/partition")
        def evaluate(res,context):
            if res.fidelity not in ("rhf","rks","dmrg") or res.precision!="float64" or res.spatial_level!=0 or res.tree is not None:
                raise ValueError("native fragment adapter requires float64, native fidelity, fixed spatial convention")
            k=(res.complex.active,res.fidelity,res.rank)
            if k not in cache:
                import time
                kw=dict((method_options or {}).get(res.fidelity,{}))
                if res.fidelity=="dmrg":
                    if "bond_dim" in kw:raise ValueError("rank owns native DMRG bond dimension")
                    kw["bond_dim"]=res.rank
                electronic={};start=time.perf_counter()
                e,f,inc=FragmentChart(groups,res.complex,res.fidelity).evaluate(self,z,R,forces=forces,fragment_charges=fragment_charges,options=kw,max_subsets=max_subsets,electronic_state=electronic)
                cache[k]=dict(energy=e,forces=f,increments=inc,electronic=electronic,method=res.fidelity,subset_count=len(res.complex.closure),seconds=time.perf_counter()-start)
            return cache[k]
        if "cost" not in options:options["cost"]=lambda rep,state:float(state["physical"]["subset_count"])
        return self.solve_energetic_sheaf(initial,candidates,model,describe,sources,audit,tolerances,physical_evaluate=evaluate,**options)

    def qmmm_resolution(self,z,**options):
        """Construct a native fixed-region energy chart for conservative adaptation."""
        from .qmmm import native_qmmm_resolution
        return native_qmmm_resolution(self,z,**options)

    def optimize_representation(self,candidates,evaluate,tolerances,*,learned_model=None,context=(),**options):
        if learned_model is not None:
            from .topology_learning import learned_representation_search
            return learned_representation_search(learned_model,candidates,context,evaluate,tolerances,**options)
        from .topology_refinement import select_representation
        return select_representation(candidates,evaluate,tolerances,**options)

    def transport_state(self,model,tree,*,local=False,**options):
        if local:
            from .compression.local_transport import local_transport
            return local_transport(model,tree,**options)
        from .compression.state_transport import transport_state
        return transport_state(model,tree,**options)

    def boundary_resolution(self,z,**options):
        from .reactive_boundary import link_boundary_resolution
        return link_boundary_resolution(self,z,**options)

    def adaptive_qmmm(self,z,**options):
        from .qmmm import adaptive_qmmm
        return adaptive_qmmm(self,z,**options)

    def _solve_fixed(self,z,R,*,method="auto",forces=True,charge=0,spin=0,**options):
        z=torch.as_tensor(z,dtype=torch.long);R=torch.as_tensor(R)
        if not R.is_floating_point():R=R.double()
        if z.ndim!=1 or not len(z) or R.shape!=(len(z),3) or ((z<1)|(z>118)).any() or not torch.isfinite(R).all():
            raise ValueError("invalid molecular geometry")
        if method=="auto":
            from .observable_potential import ObservablePERC
            from .tensor_field_network import TensorFieldNetwork
            method="tensor_field" if isinstance(self.model,TensorFieldNetwork) else "observable" if isinstance(self.model,ObservablePERC) else "multimodal" if self.model is not None else ("rhf" if spin==0 else "pyscf:uhf")
        if method in self.backends:
            out=self.backends[method](z,R,forces=forces,charge=charge,spin=spin,**options)
            if not isinstance(out,SolverResult):raise TypeError("backend must return SolverResult")
            return out
        if method=="poisson_quantum":
            if forces:
                raise ValueError("poisson_quantum does not yet provide nuclear forces; pass forces=False")
            state=self.solve_molecular_poisson_field(z.tolist(),
                      (R.detach().cpu().double()*BOHR_PER_ANGSTROM).numpy(),
                      charge=charge,spin=spin,**options)
            cert=state.certificate
            if not cert.eigenpair_converged:
                raise RuntimeError("quantum Poisson field electronic residual did not converge")
            diag=dict(field_rank=state.molecule.pivot_count,
                      state_rank=cert.state_rank,operator_rank=cert.operator_rank,
                      residual_hartree=cert.residual,operator_error_bound_hartree=cert.operator_error_bound,
                      sector=cert.sector,ground_certified=cert.ground_certified,
                      field_operator_error_bound_hartree=state.molecule.integral_error_bound,
                      topology={"mode":"Poisson field channels and charge MPS","pointwise_only":True})
            return SolverResult(R.new_tensor(cert.energy*HA),None,method,"poisson_mps",
                                "finite-basis isolated nonrelativistic Coulomb physics, eV",diag)
        if method=="tensor_field":
            from .tensor_field_network import TensorFieldNetwork
            if not isinstance(self.model,TensorFieldNetwork):
                raise ValueError("trained tensor field model not bound")
            if options:
                raise ValueError("tensor field checkpoint owns resolution and state options")
            x=R.to(next(self.model.parameters()));z=z.to(x.device)
            self.model.eval()
            if forces:
                e,f,d=self.model.energy_forces(z,x,charge=charge,spin=spin)
            else:
                with torch.no_grad():
                    e,d=self.model(z,x,charge=charge,spin=spin,diagnostics=True)
                f=None
            d["topology"]={"mode":"compact tensor field","pointwise_only":False}
            return SolverResult(e.detach(),None if f is None else f.detach(),method,"learned_tensor_field",self.reference,d)
        if method=="observable":
            from .observable_potential import ObservablePERC
            if not isinstance(self.model,ObservablePERC):raise ValueError("trained observable potential not bound")
            if spin!=0:raise ValueError("open-shell state not supported by current observable pilot")
            x=R.to(next(self.model.parameters()));z=z.to(x.device)
            groups=options.pop("groups",[[i] for i in range(len(z))])
            charges=options.get("charges")
            if charges is not None and abs(sum(charges)-charge)>1e-8:raise ValueError("fragment charges disagree with total")
            if charge and charges is None:raise ValueError("charged calculation requires fragment charges")
            self.model.eval()
            if forces:e,f,d=self.model.energy_forces(z,x,groups,**options)
            else:e,d=self.model(z,x,groups,diagnostics=True,**options);f=None
            return SolverResult(e.detach(),None if f is None else f.detach(),method,"learned",self.reference,d)
        if method=="multimodal":
            if self.model is None:raise ValueError("trained multimodal model not bound")
            x=R.to(next(self.model.parameters()));z=z.to(x.device)
            self.model.eval()
            if forces:e,f,d=self.model.energy_forces(z,x,charge=charge,spin=spin,**options)
            else:e,d=self.model(z,x,charge=charge,spin=spin,diagnostics=True,**options);f=None
            return SolverResult(e.detach(),None if f is None else f.detach(),method,"learned",self.reference,d)
        if method=="adaptive":
            # Accept an existing frozen SmoothResolution or JointPolicy.
            policy=options.pop("policy")
            if options or not self.reference:raise ValueError("adaptive policy requires explicit reference convention")
            a=policy.evaluate(R)
            return SolverResult(a.energy,a.forces if forces else None,method,"adaptive",self.reference,dict(active=a.active,weights=a.weights,audit=a.audit))
        if method.startswith("pyscf:"):
            from .reference_backend import pyscf_reference
            return pyscf_reference(z,R,method=method.split(":",1)[1],forces=forces,charge=charge,spin=spin,**options)
        if spin:raise ValueError("native closed-shell backend does not support nonzero spin")
        x=R.detach().cpu().double()*BOHR_PER_ANGSTROM;zs=z.tolist()
        kw=dict(options,charge=charge);mm=None;diag={}
        if method=="rhf":
            from .integrals import molecular_rhf
            from .gradients import rhf_analytic_forces
            if forces:result,f,mm=rhf_analytic_forces(zs,x,**kw)
            else:result=molecular_rhf(zs,x,**kw);f=None
            e=result.energy;diag["density"]=result.density;diag["scf_residual"]=result.residual
        elif method in ("rks","dmrg","polarizable_rhf"):
            from .dft import molecular_rks
            from .compression.reference_extensions import native_correlated
            from .embedding import polarizable_rhf
            step=kw.pop("step",1e-3)
            if method=="rks":energy=lambda r:molecular_rks(zs,r,**kw).energy
            elif method=="dmrg":energy=lambda r:native_correlated(zs,r,**kw).energy
            else:
                sites=kw.pop("sites");alpha=kw.pop("alpha")
                # Native backend MM coordinates/alpha are in bohr and bohr^3.
                energy=lambda r:polarizable_rhf(zs,r,sites,alpha,**kw)[0]
            e=energy(x);f=None
            if forces:
                if step<=0:raise ValueError("positive difference step required")
                f=torch.zeros_like(x)
                for i in range(len(x)):
                    for j in range(3):
                        d=torch.zeros_like(x);d[i,j]=step
                        f[i,j]=-(energy(x+d)-energy(x-d))/(2*step)
                diag["gradient"]="central finite difference"
        else:raise ValueError("unknown solver: "+method)
        return SolverResult(e*HA,None if f is None else f*HA*BOHR_PER_ANGSTROM,
                            method,"native","absolute Hartree converted to eV; native basis/options",diag,
                            None if mm is None else mm*HA*BOHR_PER_ANGSTROM)

def solve(z,R,**options):
    """Unified default molecular calculation, exact reference by default."""
    return PERCSolver().solve(z,R,**options)


# Native topology planning and conservative chart construction.
from dataclasses import dataclass
from itertools import combinations
import math
import torch
from .adaptive_complex import AdaptiveComplex,canonical,faces
from .cell_discovery import connected_candidates
from .self_consistent_topology import self_consistent_topology
from .compression.smooth_resolution import Resolution,SmoothResolution,Transition

def device_pairs(R,cutoff,*,block=256,max_edges=100000):
    """Bounded-memory torch pair discovery; O(N^2) work, no dense N^2 storage."""
    if R.ndim!=2 or R.shape[1]!=3 or not len(R) or not R.is_floating_point() or not torch.isfinite(R).all() or not math.isfinite(cutoff) or cutoff<=0 or block<1 or max_edges<0:
        raise ValueError("invalid pair discovery")
    x=R.detach();n=len(x);out=[];count=0
    for i in range(0,n,block):
        for j in range(i,n,block):
            d=(x[i:i+block,None,:]-x[None,j:j+block,:]).square().sum(-1)
            a,b=torch.where(d<=cutoff**2)
            a=a+i;b=b+j;keep=a<b;a=a[keep];b=b[keep]
            count+=len(a)
            if count>max_edges:raise ValueError("edge budget exceeded")
            out.append(torch.stack((a,b),dim=1))
    return torch.cat(out,dim=0)

@dataclass(frozen=True)
class FragmentChart:
    groups: tuple
    complex: AdaptiveComplex
    method: str="rhf"

    def __post_init__(self):
        if len(self.groups)!=self.complex.nsites or not all(self.groups) or sorted(i for g in self.groups for i in g)!=list(range(sum(map(len,self.groups)))):
            raise ValueError("fragment partition must match complex")
        if self.method not in ("rhf","rks","dmrg"):
            raise ValueError("native closed-shell fragment method required")

    def evaluate(self,solver,z,R,*,forces=True,fragment_charges=None,subset_options=None,options=None,cache=None,max_subsets=1000,electronic_state=None):
        """Exact Mobius coefficients on active support; cache is geometry-local."""
        z=torch.as_tensor(z,dtype=torch.long);R=torch.as_tensor(R)
        if len(z)!=sum(map(len,self.groups)) or R.shape!=(len(z),3):raise ValueError("chart atom count mismatch")
        if max_subsets<1:raise ValueError("positive subset budget required")
        q=(0,)*len(self.groups) if fragment_charges is None else tuple(fragment_charges)
        if len(q)!=len(self.groups) or any(int(v)!=v for v in q):raise ValueError("integer fragment charges required")
        kw=dict(options or {})
        forbidden={"charge","spin","forces","method","shells","mm_positions","mm_charges","fixed_pivots","sites","alpha"}
        if forbidden&set(kw):raise ValueError("use subset-specific options for atom/basis indexed data; no embedding in fragment chart")
        # Private caller cache must correspond to same geometry, method, options and force convention.
        cache={} if cache is None else cache
        if len(set(cache)|set(self.complex.closure))>max_subsets:raise ValueError("subset solve budget exceeded")
        increments={}
        for c in sorted(self.complex.closure,key=lambda s:(len(s),s)):
            if c not in cache:
                ids=sorted(i for j in c for i in self.groups[j]);extra={} if subset_options is None else dict(subset_options(c))
                if {"charge","spin","forces","method","mm_positions","mm_charges","sites","alpha"}&set(extra):raise ValueError("invalid subset options")
                result=solver.solve_fixed(z[ids],R[ids],method=self.method,charge=sum(q[j] for j in c),spin=0,forces=forces,**{**kw,**extra})
                e=torch.as_tensor(result.energy,dtype=R.dtype,device=R.device)
                f=torch.zeros_like(R)
                if forces:
                    if result.forces is None:raise RuntimeError("native subset force unavailable")
                    f[ids]=result.forces.to(f)
                if e.ndim or not torch.isfinite(e) or not torch.isfinite(f).all():raise RuntimeError("nonfinite subset")
                cache[c]=(e,f)
                if electronic_state is not None:
                    electronic_state[c]={k:v.detach().clone() if isinstance(v,torch.Tensor) else v for k,v in result.diagnostics.items() if k in ('density','scf_residual','natural_occupations','correlation_energy')}
            e,f=cache[c]
            for s in faces(c):
                if s==c:continue
                de,df=increments[s];e=e-de;f=f-df
            increments[c]=(e,f)
        energy=sum((increments[c][0] for c in sorted(self.complex.active)),R.new_zeros(()))
        force=sum((increments[c][1] for c in sorted(self.complex.active)),torch.zeros_like(R))
        return energy,force if forces else None,increments

def plan_native_fragments(solver,z,R,*,groups,charge=0,spin=0,fragment_charges=None,forces=True,
                          method="rhf",cutoff=5.,max_order=3,max_candidates=1000,max_subsets=1000,
                          seeds=(),batch=4,energy_tol=.01,force_tol=.02,options=None,
                          subset_options=None,full_options=None,correlation=None,bound_provider=None,bound_kind=None,electronic_bound_provider=None,candidate_device=None):
    """Prospective connected support with independent full-native point audit.

    Cheap geometric/correlation edges propose cells; evaluated lower-order
    increments prioritize supersets. No exhaustive subset enumeration unless
    needed by the chosen support. Full reference is evaluated once for audit.
    Returns chart, numerical state, and an explicit success flag.
    """
    if spin or batch<1 or max_order<1 or max_candidates<1 or not all(math.isfinite(t) and t>=0 for t in (energy_tol,force_tol)):
        raise ValueError("invalid native adaptive energetic topology controls")
    z=torch.as_tensor(z,dtype=torch.long);R=torch.as_tensor(R)
    groups=tuple(tuple(g) for g in groups);n=len(groups)
    seeds=tuple(canonical(s) for s in seeds)
    initial=AdaptiveComplex.build(n)
    first=FragmentChart(groups,initial,method)
    q=(0,)*n if fragment_charges is None else tuple(fragment_charges)
    if len(q)!=n or sum(q)!=charge or any(int(v)!=v for v in q):raise ValueError("fragment charge sum mismatch")
    centers=torch.stack([R[list(g)].mean(0) for g in groups])
    device=centers.device if candidate_device is None else torch.device(candidate_device)
    pairs=device_pairs(centers.to(device),cutoff,max_edges=max_candidates)
    if correlation is not None:
        a=torch.as_tensor(correlation,device=R.device)
        if a.shape!=(n,n) or not torch.isfinite(a).all() or (a<0).any() or not torch.allclose(a,a.T):raise ValueError("invalid correlation matrix")
        # Explicit nonzero supplied affinities may introduce nonlocal pairs.
        i,j=torch.where(torch.triu(a,diagonal=1)>0)
        if len(i)>max_candidates:raise ValueError("correlation edge budget exceeded")
        pairs=torch.cat((pairs,torch.stack((i,j),1).to(device)),dim=0)
    if seeds:
        candidates=connected_candidates(n,pairs.cpu().tolist(),max_order=max_order,max_candidates=max_candidates,seeds=seeds)
    else:
        from .topology_refinement import device_connected_cells
        by_order=device_connected_cells(n,pairs,max_order=max_order,max_candidates=max_candidates)
        candidates=tuple(tuple(c) for rows in by_order for c in rows.cpu().tolist())
    kw=dict(options or {})
    cache={};electronic={}
    if electronic_bound_provider is not None:
        if bound_provider is not None:raise ValueError('choose one bound provider')
        bound_provider=lambda c,state:electronic_bound_provider(c,state,electronic)
    full=None
    if bound_provider is None:
        full=solver.solve_fixed(z,R,method=method,charge=charge,spin=0,forces=forces,**{**kw,**dict(full_options or {})})
    elif bound_kind not in ('certified','calibrated'):
        raise ValueError('declare certified or calibrated bound scope')
    def evaluate(c):
        return FragmentChart(groups,c,method).evaluate(solver,z,R,forces=forces,fragment_charges=q,
                    subset_options=subset_options,options=kw,cache=cache,max_subsets=max_subsets,
                    electronic_state=electronic if electronic_bound_provider is not None else None)
    if bound_provider is not None:
        from .topology_refinement import refine_with_bounds
        tol={"energy":energy_tol}
        if forces:tol["forces"]=force_tol
        def safe_evaluate(c):
            # Do not accidentally solve the complete system as a subset.
            if tuple(range(n)) in c.closure:raise RuntimeError("reference-free support reached full system")
            return evaluate(c)
        result,audit=refine_with_bounds(initial,candidates,safe_evaluate,bound_provider,tol,
                       batch=batch,max_iterations=len(candidates)+1,max_faces=max_subsets)
        info=dict(converged=result.converged and audit.passed,reason=result.reason,
                  bounds=audit.bounds,bound_kind=bound_kind,missing_bounds=audit.missing,
                  reference_solves=0,candidate_device=str(device),electronic_feedback=electronic_bound_provider is not None,subset_solves=len(cache),candidate_count=len(candidates),
                  active_count=len(result.complex.active),active_cells=sorted(result.complex.active),
                  history=result.history,reference="isolated native "+method+"; "+bound_kind+" supplied omission bounds",
                  pointwise_only=True)
        return FragmentChart(groups,result.complex,method),result.state,info
    def errors(state):
        e,f,_=state
        de=float((e-full.energy.to(e)).abs())
        df=float((f-full.forces.to(f)).norm()) if forces else 0.
        return de,df
    def audit(c,state):
        de,df=errors(state)
        return max(de,df),de<=energy_tol and (not forces or df<=force_tol)
    def propose(c,state):
        if audit(c,state)[1]:return c
        remaining=set(candidates)-c.active
        inc=state[2]
        def priority(s):
            lower=[max(float(inc[t][0].abs())/max(energy_tol,1e-30),
                       float(inc[t][1].norm())/max(force_tol,1e-30) if forces else 0.)
                   for t in combinations(s,len(s)-1) if t in inc and len(t)>1]
            dist=float(torch.pdist(centers[list(s)]).max())
            return (len(s),-max(lower,default=0.),dist,s)
        add=[]
        for s in sorted(remaining,key=priority):
            if len(s)>2 and not any(t in c.active for t in combinations(s,len(s)-1)) and s not in seeds:continue
            trial=c.refine(add=add+[s],max_faces=max(100000,max_subsets))
            if len(trial.closure|set(cache))<=max_subsets:add.append(s)
            if len(add)>=batch:break
        return c.refine(add=add) if add else c
    result=self_consistent_topology(first.complex,evaluate,propose,audit,max_iterations=len(candidates)+1,
                          state_tol=max(energy_tol,force_tol if forces else 0.),stable_steps=1)
    de,df=errors(result.state)
    info=dict(converged=result.converged,reason=result.reason,energy_error_eV=de,
              force_error_eV_A=df if forces else None,subset_solves=len(cache),
              reference_solves=1,candidate_device=str(device),candidate_count=len(candidates),active_count=len(result.complex.active),
              active_cells=sorted(result.complex.active),history=result.history,
              reference="full native "+method+"; no counterpoise",pointwise_only=True)
    return FragmentChart(groups,result.complex,method),result.state,info

def solver_resolution(solver,z,*,name,method,order,rank,spatial_level=0,complex=None,charge=0,spin=0,energy_offset=0.,options=None):
    """Bind existing native or trained solver to a fixed conservative chart.

    order/rank describe the actual supplied solver settings, not automatic
    caps. Explicit cell masks are supported for local multimodal models only.
    """
    if not math.isfinite(energy_offset):raise ValueError("finite energy offset required")
    if method=="adaptive":raise ValueError("nested adaptive dispatch is not a fixed chart")
    kw=dict(options or {})
    if complex is not None:
        if method!="multimodal" or solver.model is None or getattr(solver.model,"global_order",0):
            raise ValueError("explicit support requires local multimodal model")
        if complex.nsites!=len(z) or any(len(c)>solver.model.order for c in complex.active):raise ValueError("complex exceeds model support")
        if "cells" in kw:raise ValueError("duplicate cell specification")
        kw["cells"]=tuple(sorted(c for c in complex.active if len(c)>1))
    def evaluate(R):
        a=solver.solve_fixed(z,R,method=method,forces=True,charge=charge,spin=spin,**kw)
        if a.forces is None:raise RuntimeError("chart force unavailable")
        return a.energy+energy_offset,a.forces
    return Resolution(name,order,rank,spatial_level,evaluate)

def fragment_resolution(solver,z,chart,*,name,rank=1,spatial_level=0,**options):
    def evaluate(R):
        e,f,_=chart.evaluate(solver,z,R,forces=True,**options)
        return e,f
    return Resolution(name,max(map(len,chart.complex.active)),rank,spatial_level,evaluate)

def topology_policy(resolutions,scores,*,reference,energy_tol,force_tol):
    """Use existing conservative full-energy ladder, with mandatory reference audit."""
    if reference is None:raise ValueError("independent energy/force reference required")
    return SmoothResolution(resolutions,[Transition(score,lo,hi) for score,lo,hi in scores],
                            reference=reference,energy_tol=energy_tol,force_tol=force_tol)

