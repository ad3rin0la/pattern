"""Error-budget-driven interaction order and bond resolution."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Candidate:
    cell: tuple
    order: int
    rank: int
    cost: float
    error: float


def allocate(candidates,budget):
    """Choose one approximation per cell by greedy discrete upgrades.

    error is a caller-supplied conservative additive bound in common units.
    The result reports unmet error budgets rather than silently claiming
    convergence. Greedy allocation is not guaranteed globally cost-optimal.
    """
    if budget<0 or not math.isfinite(budget): raise ValueError("invalid budget")
    groups={}
    for c in candidates:
        if c.order<1 or c.rank<1 or c.cost<0 or c.error<0 or not all(map(math.isfinite,(c.cost,c.error))):
            raise ValueError("invalid candidate")
        groups.setdefault(c.cell,[]).append(c)
    if not groups: raise ValueError("no candidates")
    choices={k:min(g,key=lambda c:(c.cost,c.error)) for k,g in groups.items()}
    error=sum(c.error for c in choices.values())
    while error>budget:
        upgrades=[]
        for k,old in choices.items():
            for c in groups[k]:
                if c.error<old.error and c.cost>=old.cost:
                    score=(old.error-c.error)/max(1e-30,c.cost-old.cost)
                    upgrades.append((score,k,c))
        if not upgrades: break
        _,k,c=max(upgrades,key=lambda x:x[0])
        choices[k]=c;error=sum(x.error for x in choices.values())
    return choices,{"error_bound":error,"cost":sum(c.cost for c in choices.values()),"met_budget":error<=budget}
