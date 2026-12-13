"""Primary molecular benchmark: Ettenhuber et al. CA proton-transfer path.
Coordinates alone are not an electronic Hamiltonian. The electronic runner
requires provenance-labelled embedded FCIDUMPs, not surrogate matrices.
"""
import argparse, hashlib, json, math
from itertools import combinations, product
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

DOI = '10.1021/acs.jctc.5c00022'
PRIORITY_FRAMES = (5, 0, 8)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_xyz(path):
    lines = Path(path).read_text().splitlines(); i = 0; frames = []
    while i < len(lines):
        if not lines[i].strip(): i += 1; continue
        n = int(lines[i]); rows = [x.split() for x in lines[i+2:i+n+2]]
        if n < 1 or len(rows) != n or any(len(x) != 4 for x in rows):
            raise ValueError('invalid XYZ frame')
        symbols = tuple(x[0] for x in rows); xyz = np.array([x[1:] for x in rows], float)
        if not np.isfinite(xyz).all(): raise ValueError('invalid XYZ coordinates')
        frames.append((symbols, xyz)); i += n+2
    if not frames or any(f[0] != frames[0][0] for f in frames): raise ValueError('inconsistent atom order')
    return frames


def geometry(full_path, qm_path):
    full, qm = read_xyz(full_path), read_xyz(qm_path)
    if len(full) != 10 or len(qm) != 10 or len(full[0][0]) != 4108 or len(qm[0][0]) != 178:
        raise ValueError('unexpected published trajectory dimensions')
    rows = []; mapping = None
    for i, ((sf, xf), (sq, xq)) in enumerate(zip(full, qm)):
        d, j = cKDTree(xf).query(xq)
        mp = tuple((k+1, int(v)+1) for k,v in enumerate(j) if d[k] < 1e-6 and sq[k] == sf[v])
        if len(mp) != 161 or len(set(v for k,v in mp)) != 161 or mapping not in (None, mp):
            raise ValueError('inconsistent QM/full atom mapping')
        mapping = mp; caps = sorted(set(range(1,179))-set(k for k,v in mp))
        if any(sq[k-1] != 'H' for k in caps): raise ValueError('nonhydrogen unmatched atom')
        if tuple(sq[k-1] for k in (137,142,141,159)) != ('Zn','O','H','O'): raise ValueError('unexpected relay assignment')
        dist = lambda a,b: float(np.linalg.norm(xq[a-1]-xq[b-1]))
        rows.append(dict(frame=i, zn_ligand_distances_A={str(k):dist(137,k) for k in (19,54,73,96,142)}, donor_H_A=dist(142,141), acceptor_H_A=dist(159,141), relay_coordinate_A=dist(142,141)-dist(159,141)))
    return dict(benchmark='carbonic_anhydrase_proton_transfer',doi=DOI,priority_frames=PRIORITY_FRAMES,frames=rows,full_atoms=4108,qm_atoms=178,mapped_atoms=len(mapping),cap_atoms=caps,atom_mapping_1based=mapping,sha256={'full_xyz':digest(full_path),'qm_xyz':digest(qm_path)},relay_assignment='geometry diagnostic O142-H141-O159; verify against electronic fragment assignment',electronic_status='not_run_without_embedded_integrals')


def fci_row(source, target):
    """Pack real spatial integrals for the existing independent determinant FCI."""
    n = source.n; N,S,M = target
    if n > 6 or (N+M)%2 or not 0 <= (N+M)//2 <= n or not 0 <= (N-M)//2 <= n:
        raise ValueError('independent dense reference limited to <=6 orbitals and valid sector')
    pairs = [(i,j) for i in range(n) for j in range(i+1)]
    cols = np.stack([np.asarray(source.column(k),float) for k in range(len(pairs))],axis=1)
    if not np.allclose(cols,cols.T,atol=1e-12,rtol=0): raise ValueError('non-symmetric ERIs')
    return dict(n=n,na=(N+M)//2,nb=(N-M)//2,twoS=S,ec=float(source.constant),h=[float(source.h[i,j]) for i,j in pairs],g=[float(cols[i,j]) for i in range(len(pairs)) for j in range(i+1)])


def solve_case(source, positions, kernel, *, target=(6,0,0), caps=(1,2,4), sweeps=5, local_limit=512, operator_budgets=(0.,), state_budgets=(0.,1e-7), adaptive_topology=True):
    import torch
    from .metal_benchmark import reference
    from .benchmark_su2_dmrg import compact
    from ..solver import PERCSolver
    n=source.n; x=torch.as_tensor(positions,dtype=torch.float64)
    if x.shape != (n,3) or not torch.isfinite(x).all(): raise ValueError('provide physical orbital centroids, (n,3) in angstrom')
    row=fci_row(source,target); v,ops,e,dim,sd=reference(row)
    obs={}
    for i in range(n): obs[f'q{i}']=compact(n,[(1.,[(2*i+s,1),(2*i+s,0)]) for s in range(2)])
    for i,j in combinations(range(n),2):
        ts=[(.25*(-1)**(a+b),[(2*i+a,1),(2*i+a,0),(2*j+b,1),(2*j+b,0)]) for a,b in product(range(2),repeat=2)]
        ts +=[(.5,[(2*i,1),(2*i+1,0),(2*j+1,1),(2*j,0)]),(.5,[(2*i+1,1),(2*i,0),(2*j,1),(2*j+1,0)])]
        obs[f'spin{i}_{j}']=compact(n,ts)
    truth={'energy':e,**{k:float(torch.vdot(v[ops[k].indices],ops[k].matrix@v[ops[k].indices])) for k in obs}}
    model,op,result,records,_=PERCSolver().solve_active_space(source,x,adaptive_topology=adaptive_topology,target=target,native_kernel=kernel,caps=caps,sweeps=sweeps,local_limit=local_limit,observables=obs,tolerances={k:1e-4 for k in obs},energy_tol=1e-5,audit_reference=truth,operator_budgets=operator_budgets,state_budgets=state_budgets,refine_sweeps=0)
    return dict(exact_energy_Ha=e,selected=result,records=records,reference=truth,determinant_dimension=dim,spin_dimension=sd,sweep_converged=model.converged)


def run(manifest_path, report, library, *, sweeps=5, adaptive_topology=True, compare=False):
    import time
    import torch
    from .direct_integrals import IntegralColumns
    from .weighted_complementary import GroupedWigner
    torch.set_num_threads(1); manifest_path=Path(manifest_path); base=manifest_path.parent
    spec=json.loads(manifest_path.read_text()); geom=geometry(base/spec['full_xyz'],base/spec['qm_xyz'])
    if spec.get('doi') != DOI: raise ValueError('incorrect benchmark DOI')
    entries=spec['frames']; ids=[e['frame'] for e in entries]
    if len(ids)!=len(set(ids)) or any(i not in range(10) for i in ids): raise ValueError('invalid frame list')
    # Check all entries before starting any solver.
    prepared=[]
    for entry in entries:
        path=base/entry['fcidump']; f=entry['frame']
        for key in ('embedding_method','basis','active_orbital_definition','energy_convention'):
            if not isinstance(entry.get(key),str) or not entry[key].strip(): raise ValueError(f'frame {f}: missing {key}')
        if entry.get('geometry_sha256') != geom['sha256']['qm_xyz'] or entry.get('fcidump_sha256') != digest(path): raise ValueError('provenance checksum mismatch')
        if entry['energy_convention']!='embedded_active_hamiltonian_plus_separate_offset_Ha': raise ValueError('explicit non-double-counted embedding offset required')
        offset=float(entry['embedding_offset_Ha']);
        if not math.isfinite(offset): raise ValueError('invalid offset')
        source,meta=IntegralColumns.fcidump(path)
        if (source.n,meta['electrons'],meta['twoM']) != (6,6,0): raise ValueError('published baseline requires CAS(6e,6o), MS2=0')
        prepared.append((entry,source,offset))
    kernel=GroupedWigner(library,allow_fallback=True); out=dict(geometry=geom,frames=[],scope='solver accuracy on supplied Hamiltonians; paper reproduction requires independently verified embedding')
    def save(): Path(report).write_text(json.dumps(out,indent=2)+'\n')
    save()
    for entry,source,offset in prepared:
        try:
            start=time.perf_counter()
            r=solve_case(source,entry['orbital_centroids_A'],kernel,sweeps=sweeps,adaptive_topology=adaptive_topology)
            r['elapsed_seconds']=time.perf_counter()-start
            if compare:
                start=time.perf_counter()
                fixed=solve_case(source,entry['orbital_centroids_A'],kernel,sweeps=sweeps,adaptive_topology=not adaptive_topology)
                r['comparison']=dict(adaptive_topology=not adaptive_topology,elapsed_seconds=time.perf_counter()-start,selected=fixed['selected'],same_reference=abs(fixed['exact_energy_Ha']-r['exact_energy_Ha'])<1e-10)
            row=dict(frame=entry['frame'],status='audited',**r,embedding_offset_Ha=offset,reference_total_Ha=r['exact_energy_Ha']+offset,selected_total_Ha=r['selected']['energy']+offset)
        except (ValueError,RuntimeError) as exc: row=dict(frame=entry['frame'],status='blocked',reason=str(exc))
        out['frames'].append(row);save()
    complete=[r for r in out['frames'] if r['status']=='audited'];
    if complete:
        ref=min(r['reference_total_Ha'] for r in complete)
        for r in complete:
            r['reference_relative_kcal_mol']=(r['reference_total_Ha']-ref)*627.509474
            r['selected_relative_kcal_mol']=(r['selected_total_Ha']-ref)*627.509474
    out['complete_ten_frame_pes']=len(complete)==10;save();return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    g=sub.add_parser('geometry');g.add_argument('full_xyz');g.add_argument('qm_xyz');g.add_argument('--output',required=True)
    r=sub.add_parser('solve');r.add_argument('manifest');r.add_argument('--library',default='/tmp/perc_ca.so');r.add_argument('--build',action='store_true');r.add_argument('--fixed-topology',action='store_true');r.add_argument('--compare',action='store_true');r.add_argument('--sweeps',type=int,default=5);r.add_argument('--output',required=True)
    a=p.parse_args()
    if a.mode=='geometry': Path(a.output).write_text(json.dumps(geometry(a.full_xyz,a.qm_xyz),indent=2)+'\n')
    else:
        if a.build:
            from .weighted_complementary import build_weighted
            build_weighted(a.library)
        run(a.manifest,a.output,a.library,sweeps=a.sweeps,adaptive_topology=not a.fixed_topology,compare=a.compare)
