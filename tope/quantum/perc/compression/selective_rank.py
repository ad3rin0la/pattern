"""Budget-constrained multiplet expansion without uniform-rank allocation."""
import math
import torch
from .su2_dmrg import D,_fusions
from .weighted_complementary import WeightedSU2,NativeEnvironment
from .operator_schmidt import SchmidtSU2
from .spin_tree import leaves


def _layout(model,ranks):
    rows={}
    for n in model.nodes:
        left=ranks.get(n.left.tree,n.left.sectors);right=ranks.get(n.right.tree,n.right.sectors);parent=ranks[n.tree]
        rows[n.tree]=sum(ma*mb*parent[k] for _,_,k,ma,mb in _fusions(left,right) if k in parent)
    return rows


@torch.no_grad()
def selective_rank_plan(model,*,cap,local_limit,total_limit,correlation=None,max_additions=None):
    """Grow highest-weight saturated sectors per added reduced coefficient.
    No new dense state, no uniform cap allocation. All preexisting sectors
    retained. Scores are heuristic; a variational/observable audit is needed.
    """
    if not all(isinstance(x,int) and x>=1 for x in (cap,local_limit,total_limit)) or cap<max(v for n in model.nodes for v in n.sectors.values()):raise ValueError('invalid rank growth budget')
    if max_additions is not None and (not isinstance(max_additions,int) or max_additions<0):raise ValueError('invalid additions cap')
    ranks={n.tree:dict(n.sectors) for n in model.nodes};current=_layout(model,ranks)
    if max(current.values())>local_limit or sum(current.values())>total_limit:raise ValueError('existing chart exceeds requested rank budget')
    initial=dict(parameters=sum(current.values()),max_local=max(current.values()));nsite=len(model.sites)
    corr=None if correlation is None else torch.as_tensor(correlation,dtype=D)
    if corr is not None and (corr.shape!=(nsite,nsite) or not torch.isfinite(corr).all() or (corr<0).any() or not torch.allclose(corr,corr.T)):raise ValueError('invalid correlation')
    # Canonicalize a private model, never mutate the variational pilot.
    import copy
    m=copy.deepcopy(model);m.canonicalize();env=NativeEnvironment(m,m.identity,kernel=m.native_kernel);norm=float(env.value());scores={}
    if norm<=1e-28:raise ValueError('zero pilot norm')
    for n in m.nodes[:-1]:
        E=env.downward(n);ids=set(leaves(n.tree));rest=set(range(nsite))-ids;boost=1. if corr is None else 1.+float(corr[list(ids)][:,list(rest)].sum())/max(1,len(ids)*len(rest))
        for k,v in n.sectors.items():
            g=E.get((k,k,0));weight=0. if g is None else float(torch.linalg.eigvalsh(g.reshape(v,v)).clamp_min(0).min())/norm
            scores[n.tree,k]=boost*weight
    additions=[]
    while max_additions is None or len(additions)<max_additions:
        candidates=[]
        for n in model.nodes[:-1]:
            t=n.tree;left=ranks.get(n.left.tree,n.left.sectors);right=ranks.get(n.right.tree,n.right.sectors);avail={}
            for a,b,k,ma,mb in _fusions(left,right):avail[k]=avail.get(k,0)+ma*mb
            for k,v in ranks[t].items():
                if v>=min(cap,avail.get(k,0)):continue
                ranks[t][k]+=1;costs=_layout(model,ranks);ranks[t][k]-=1
                total=sum(costs.values());local=max(costs.values());delta=total-sum(current.values())
                if total>total_limit or local>local_limit or delta<1:continue
                score=scores.get((t,k),0.)/(delta*(1+v-max(1,n.sectors[k])))
                if score>0:candidates.append((score,repr(t),k,t,delta,total,local,costs))
        if not candidates:break
        score,_,k,t,delta,total,local,costs=max(candidates,key=lambda x:(x[0],-x[4],x[1],x[2]));ranks[t][k]+=1;current=costs;additions.append(dict(bond=repr(t),sector=list(k),rank=ranks[t][k],added_parameters=delta,parameters=total,max_local=local,priority=score))
    return ranks,dict(initial=initial,final=dict(parameters=sum(current.values()),max_local=max(current.values())),additions=additions,cap=cap,local_limit=local_limit,total_limit=total_limit)


@torch.no_grad()
def grow_selective(model,*,cap,local_limit,total_limit,correlation=None,max_additions=None,noise=1e-3,seed=17):
    """Warm-start only selected multiplets; zero noise preserves pilot exactly."""
    if not math.isfinite(noise) or noise<0:raise ValueError('invalid noise')
    ranks,report=selective_rank_plan(model,cap=cap,local_limit=local_limit,total_limit=total_limit,correlation=correlation,max_additions=max_additions)
    out=SchmidtSU2(model.sites,model.tree,model.target,cap,seed=seed,native_kernel=model.native_kernel,local_limit=local_limit,local_elements=model.local_elements,batch=model.batch,max_channels=model.max_channels,max_transitions=model.max_transitions,batch_jobs=model.batch_jobs,max_cached_elements=model.max_cached_elements,max_action_jobs=model.max_action_jobs,sector_caps=ranks)
    for old,new in zip(model.nodes,out.nodes):
        if old.tree!=new.tree:raise ValueError('rank chart mismatch')
        for x in new.blocks.values():x.mul_(noise)
        for key,x in old.blocks.items():
            if key not in new.blocks or any(a>b for a,b in zip(x.shape,new.blocks[key].shape)):raise ValueError('selective chart lost pilot channel')
            new.blocks[key][tuple(slice(0,d) for d in x.shape)]=x
    actual=_layout(out,{n.tree:n.sectors for n in out.nodes})
    if max(actual.values())>local_limit or sum(actual.values())>total_limit:raise RuntimeError('allocated chart exceeds planned budget')
    return out,report
