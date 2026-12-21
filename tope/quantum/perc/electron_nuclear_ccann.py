"""PERC-EN/ATG-CCANN bridge: observable feedback and stationary quantum fields.
Fixed geometry/chart, finite closed quantum model. No fitted molecular accuracy.
"""
from dataclasses import dataclass
import math
import torch
from .electron_nuclear import (Hamiltonian, ProductTerm, Observable, Controls,
                               TensorTrain, HBAR, norm, ranks, scale, schmidt_weights)
from .electronic_density import electronic_density, electronic_distance2
from .electron_nuclear_mpo import MPOHamiltonian, ReuseAdaptiveEN
from .vibration_response import VibrationResponse


@dataclass(frozen=True)
class ModalChannel:
    site: int
    feature: int
    terms: tuple
    scale: float = 1.


class CCANNFeedback:
    """Physical ATG model uses scalar expectation features; explicit atom/bond map.
    Advisory only: never changes H or acceptance tolerances during a fixed-H run.
    """
    def __init__(self, H, model, z, positions, masses, plan, channels, bond_sites, *,
                 vibration_response=None, vibration_coordinates=(), vibration_sites=(),
                 orbital_sites=(), orbital_atoms=(), density_probes=(), density_anchors=(),
                 **options):
        self.H, self.model, self.plan = H, model, plan
        self.z, self.positions, self.masses = z, positions, masses
        self.options = options
        if model.modal is None:
            raise ValueError('ATGPhysicalCCANN needs modal_width')
        self.width = model.modal.in_features
        self.density_probes = tuple(tuple(i) for i in density_probes)
        self.density_anchors = tuple(density_anchors)
        required = 5 + len(self.density_anchors) + sum(len(i) for i in self.density_probes)
        if (self.density_probes or self.density_anchors) and not orbital_sites:
            raise ValueError('probes require orbital sites')
        self.orbital_sites = tuple(orbital_sites)
        self.orbital_atoms = tuple(orbital_atoms)
        if (len(self.orbital_atoms) != len(self.orbital_sites)
                or any(a < 0 or a >= plan.nsites for a in self.orbital_atoms)
                or (self.orbital_sites and self.width < required)):
            raise ValueError('RDM feedback requires sufficient modal columns and an atom per orbital')
        self.channels = []
        for i, c in enumerate(channels):
            if not (0 <= c.site < plan.nsites and 0 <= c.feature < self.width and math.isfinite(c.scale)):
                raise ValueError('invalid modal channel')
            self.channels.append((c, H.observable(Observable(str(i), c.terms, 1.))))
        self.bond_sites = tuple(tuple(s) for s in bond_sites)
        if len(self.bond_sites) != len(H.shape)-1 or any(not s or any(i<0 or i>=plan.nsites for i in s) for s in self.bond_sites):
            raise ValueError('explicit bond-to-atom map required')
        self.vibration_response = vibration_response
        self.vibration_sites = tuple(vibration_sites)
        self.vibration_coordinates = tuple(H.observable(Observable(
            f'vibration_{i}', terms, 1.)) for i,terms in enumerate(vibration_coordinates))
        if vibration_response is not None:
            if not isinstance(vibration_response,VibrationResponse):
                raise TypeError('expected shared VibrationResponse')
            if len(self.vibration_coordinates)!=vibration_response.masses.numel():
                raise ValueError('one displacement observable per response coordinate')
            # Validate explicit feature map independently of the evolving state.
            vibration_response.site_force_features(
                torch.zeros_like(vibration_response.masses),self.vibration_sites,plan.nsites,self.width)
        elif self.vibration_coordinates or self.vibration_sites:
            raise ValueError('vibration response required')
        self.calls = 0

    @torch.no_grad()
    def report(self, x):
        out, modal, _ = self.report_with_density(x)
        return out, modal

    @torch.no_grad()
    def report_with_density(self, x):
        """Add orbital descriptors to columns 0..4 and return the same RDMs for retrieval."""
        modal, density = self._modal(x)
        return self._evaluate(modal), modal, density

    @torch.no_grad()
    def report_adaptive(self, x, atlas):
        """One model pass per reference, retaining the ordered distance row.

        Reserve the last modal column exclusively for the varying anchor.
        Re-evaluate past queries after growth to compare equal-length rows.
        """
        used = 5 + len(self.density_anchors) + sum(map(len, self.density_probes))
        if not self.orbital_sites or atlas.sites != self.orbital_sites:
            raise ValueError('atlas must share the feedback orbital frame')
        if self.width <= used or any(c.feature == self.width-1 for c, _ in self.channels):
            raise ValueError('reserve one final modal column for adaptive distances')
        modal, density = self._modal(x)
        slot, distances = atlas.observe(x)
        reports = []
        for distance in distances:
            current = modal.clone()
            current[:, -1] = distance.to(current)
            reports.append(self._evaluate(current))
        return slot, distances, tuple(reports), density

    def report_field(self, x, field, *, refine=False, time=None, frame_link=None, orbital_order=None):
        """One CCANN pass over shared operator coordinates and cumulant probes.

        Reserve max_channels columns per tree depth plus explicit probe columns.
        Return unpooled field coordinates and residuals alongside modal output.
        """
        if field.sites != self.orbital_sites:
            raise ValueError("density field orbital chart mismatch")
        offset,depth,ranks=self._field_layout(x,field)
        current=x
        if frame_link is not None:
            sample,transport=field.sample_in_frame(x,frame_link,refine=refine,time=time,orbital_order=orbital_order)
            current=transport.state
        else:
            sample=field.sample(x,refine=refine,time=time,orbital_order=orbital_order)
        return self._field_report(x,current,field,sample,offset,depth,ranks)

    def report_su2_field(self, model, field, *, refine=False, time=None, **options):
        """Route a native SU(2) tree through the same audited field channels."""
        result=field.sample_su2(model,refine=refine,time=time,**options)
        x=result.sample.density.state
        offset,depth,ranks=self._field_layout(x,field)
        out,modal,_=self._field_report(x,x,field,result.sample,offset,depth,ranks)
        return out,modal,result

    def _field_layout(self,x,field):
        if field.sites != self.orbital_sites:
            raise ValueError("density field orbital chart mismatch")
        offset = 5 + len(self.density_anchors) + sum(map(len, self.density_probes))
        ranks = field.memory.max_channels
        depth = field.modal_depth
        width = depth*ranks + sum(map(len, field.probes))
        if self.width < offset+width or any(offset <= c.feature < offset+width for c, _ in self.channels):
            raise ValueError("reserve modal columns for shared field")
        if x.shape != self.H.shape:
            raise ValueError("quantum state/chart mismatch")
        return offset,depth,ranks

    def _field_report(self,x,current,field,sample,offset,depth,ranks):
        density=(sample.density if field.probes==self.density_probes else
                 electronic_density(current,self.orbital_sites,probes=self.density_probes))
        modal, _ = self._modal(x,density)
        for cell, fit in zip(sample.cells, sample.fits):
            order=sample.orbital_order or tuple(range(len(self.orbital_atoms)))
            atoms = sorted({self.orbital_atoms[j] for j in order[cell.start:cell.stop]})
            start = offset + cell.depth*ranks
            modal[atoms, start:start+fit.rank] += fit.coefficients.to(modal)/len(atoms)
        start = offset + depth*ranks
        values = sample.density.probe_values().to(modal)
        index = 0
        for p in field.probes:
            modal[self.orbital_atoms[p[0]], start+index:start+index+len(p)] += values[index:index+len(p)]
            index += len(p)
        return self._evaluate(modal), modal, sample

    def _modal(self, x, density=None):
        if x.shape != self.H.shape:
            raise ValueError('quantum state/chart mismatch')
        vals = self.H.values(x, [o for _, o in self.channels])
        modal = self.positions.new_zeros((self.plan.nsites, self.width))
        for c, o in self.channels:
            modal[c.site, c.feature] += c.scale * vals[o.name]
        if self.vibration_response is not None:
            v = self.H.values(x,self.vibration_coordinates)
            q = self.vibration_response.masses.new_tensor([v[o.name] for o in self.vibration_coordinates])
            modal += self.vibration_response.site_force_features(
                q,self.vibration_sites,self.plan.nsites,self.width).to(modal)
        if self.orbital_sites:
            if density is None:
                density = electronic_density(x, self.orbital_sites, probes=self.density_probes)
            atoms = torch.tensor(self.orbital_atoms, device=modal.device)
            values = density.probe_values().to(modal)
            offset = 5
            for idx in self.density_probes:
                end = offset + len(idx)
                modal[self.orbital_atoms[idx[0]], offset:end] += values[offset-5:end-5]
                offset = end
            for j, anchor in enumerate(self.density_anchors):
                modal[:, offset+j] += electronic_distance2(x, anchor, self.orbital_sites).to(modal)
            modal[:, :5].index_add_(0, atoms, density.features().to(modal))
        return modal, density

    def _evaluate(self, modal):
        out = self.model(self.z, self.positions, self.masses, self.plan, modal=modal, **self.options)
        self.calls += 1
        return out

    def __call__(self, x, caps, scores, eligible, allocation):
        out, _ = self.report(x)
        site = torch.linalg.vector_norm(out['site_states'].flatten(1), dim=1)
        # Bounded modulation of measured residual tails; never an error certificate.
        if not torch.isfinite(site).all():
            return tuple(eligible)
        site = site / max(1e-15, float(site.max()))
        priority = {i: scores[i]*(1.+float(site[list(self.bond_sites[i])].mean())) for i in eligible}
        return (max(eligible, key=priority.__getitem__),)


@dataclass(frozen=True)
class FieldChannel:
    index: tuple  # (cell, spectral sector, multiplicity) in COMMON latent frame
    terms: tuple  # Hermitian electron/nuclear/joint operator, eV per latent unit


class VariationalENField:
    """Frozen ATG chart, live self-consistent field x=K^{-1}(b-<X>).
    E[psi,x]=<H0>+x.K.x/2-b.x+sum x_i<X_i>+extra.
    Gates multiply physical coupling operators; no isolated sheaf double count.
    """
    def __init__(self, H, report, plan, channels, *, tol=1e-11, maxiter=500):
        from .atg_ccann import sheaf_action, stationary_sheaf
        self._action, self._solve = sheaf_action, stationary_sheaf
        self.H, self.tol, self.maxiter = H, tol, maxiter
        self.m, self.b, self.w = (report[k].detach().cpu().double().clone() for k in ('metric','source','edge_weights'))
        if self.m.ndim!=3 or self.m.shape!=self.b.shape or self.m.shape[0]!=len(plan.cells):
            raise ValueError('invalid field chart')
        _,_,_,self.f,self.g = plan.indices(torch.device('cpu'))
        if self.w.shape!=(len(self.f),*self.m.shape[1:]) or not all(torch.isfinite(a).all() for a in (self.m,self.b,self.w)) or (self.m<=0).any() or (self.w<0).any():
            raise ValueError('SPD field chart required')
        self.floor = float(self.m.min())
        self.extra = float(report['extra_energy'].detach())
        gate = (report['cell_weights'][:,None,None]*report['gates']).detach().cpu()
        if gate.shape!=self.m.shape or not torch.isfinite(gate).all() or not math.isfinite(self.extra):
            raise ValueError('invalid gates/extra energy')
        self.ops = []
        seen = set()
        for i,c in enumerate(channels):
            idx=tuple(c.index)
            if len(idx)!=3 or any(not isinstance(j,int) or j<0 or j>=d for j,d in zip(idx,self.m.shape)) or idx in seen:
                raise ValueError('unique valid field index required')
            seen.add(idx)
            terms=H._convert(c.terms); H._check_hermitian(terms)
            terms=tuple(ProductTerm(float(gate[idx])*t.coefficient,t.operators) for t in terms)
            o=Observable(str(i),terms,1.)
            self.ops.append((idx,o))
        self.coupling_norm=math.sqrt(sum(H.operator_bound(o.terms)**2 for _,o in self.ops))
        self.lipschitz=2*self.coupling_norm**2/self.floor

    @torch.no_grad()
    def evaluate(self, psi):
        q=self.b.new_zeros(self.b.shape)
        values=self.H.values(psi,[o for _,o in self.ops])
        for idx,o in self.ops:q[idx]=values[o.name]
        rhs=self.b-q
        _,field,_,_=self._solve(self.m,rhs,self.w,self.f,self.g,tol=self.tol,maxiter=self.maxiter)
        Kx=self._action(field,self.m,self.w,self.f,self.g)
        residual=float((Kx-rhs).norm())
        terms=self.H.terms+tuple(ProductTerm(float(field[idx])*t.coefficient,t.operators) for idx,o in self.ops for t in o.terms)
        energy=self.H.energy(psi)+float((.5*field*Kx-rhs*field).sum())+self.extra
        return dict(terms=terms,field=field,source=rhs,residual=residual,energy=energy,
                    energy_error=residual**2/(2*self.floor),operator_error=self.coupling_norm*residual/self.floor)


class CoupledCCANNEN:
    """Certified first-order frozen-field nonlinear evolution, fixed ATG chart.
    Exact arithmetic finite model; no nuclear basis or learned-model error claim.
    """
    def __init__(self, field, observables=(), controls=Controls(), *, mpo=True):
        self.field,self.controls,self.mpo=field,controls,mpo
        base=ReuseAdaptiveEN(field.H,observables,controls)
        self.obs,self.budget,self.limits=base.obs,base.budget,base.limits

    def run(self, initial, t_end, dt, callback=None, *, rank_refiner=None):
        if not math.isfinite(t_end) or not math.isfinite(dt) or min(t_end,dt)<=0 or initial.shape!=self.field.H.shape:
            raise ValueError('invalid state/time')
        x=TensorTrain(tuple(a.to(device='cpu',dtype=torch.complex128) for a in initial.cores))
        n=norm(x)
        if n<1e-15 or any(a>b for a,b in zip(ranks(x),self.limits)):raise ValueError('invalid initial state/rank')
        x=scale(x,1/n);t=0.;err=0.;h=dt;hist=[];c=self.controls
        L=self.field.lipschitz/HBAR
        if L*t_end>600:raise ValueError('nonlinear certificate too stiff for this trajectory')
        initial_field=self.field.evaluate(x); E0=initial_field['energy']; e0=initial_field['energy_error']
        caps=[min(l,k+2) for k,l in zip(ranks(x),self.limits)]
        while t<t_end-1e-12:
            f=self.field.evaluate(x)
            H=(MPOHamiltonian if self.mpo else Hamiltonian)(f['terms'],self.field.H.ne)
            solver=ReuseAdaptiveEN(H,self.obs,c)
            h=min(h,t_end-t);attempt=0
            while True:
                attempt+=1
                if attempt>c.max_attempts:raise RuntimeError('coupled step attempt limit')
                growth=math.exp(L*h)
                target=self.budget*(t+h)/t_end*math.exp(-L*(t_end-t-h))
                alloc=target-growth*err
                if alloc>0:
                    a,e,_=H.action(x,tuple(caps),alloc*c.rounding_fraction,H.energy(x))
                    speed=(norm(a)+e)/HBAR
                    field_defect=growth*(h*f['operator_error']/HBAR+.5*L*h*h*speed)
                    y,tn,s,_=solver._trial(x,h,tuple(caps),max(0.,alloc-field_defect)) if field_defect<alloc else (None,math.inf,[0.]*len(caps),{})
                    if y is not None and tn+field_defect<=alloc:
                        fy=self.field.evaluate(y)
                        drift=abs(fy['energy']-E0)+fy['energy_error']+e0
                        if drift<=c.energy_tolerance:break
                    eligible=[i for i in range(len(caps)) if caps[i]<self.limits[i] and s[i]>max(1e-14,alloc*1e-4)]
                    if eligible:
                        if rank_refiner is not None and attempt==1:
                            suggested=tuple(rank_refiner(x,tuple(caps),tuple(s),tuple(eligible),alloc))
                            if suggested and set(suggested).issubset(eligible):eligible=list(dict.fromkeys(suggested))
                        for i in eligible:caps[i]=min(self.limits[i],max(caps[i]+1,math.ceil(1.5*caps[i])))
                        continue
                h*=.5
                if h<c.min_dt:raise RuntimeError('coupled certificate unmet at minimum step')
            err=growth*err+field_defect+tn;t+=h;x=y
            rec=dict(t=t,dt=h,bound=err,tn_increment=tn,field_increment=field_defect,
                     field_residual=fy['residual'],field_energy=fy['energy'],energy_error=drift,
                     field=fy['field'].flatten().tolist(),ranks=ranks(x),attempts=attempt,
                     observables=self.field.H.values(x,self.obs),observable_bounds={o.name:o.diameter*min(1.,err) for o in self.obs},
                     schmidt_tail=float(schmidt_weights(x,H.ne-1)[1:].sum()))
            hist.append(rec)
            if callback:callback(x,rec)
            caps=[min(l,max(k+1,old-1)) for k,l,old in zip(ranks(x),self.limits,caps)]
            h=min(dt,2*h)
        return x,hist
