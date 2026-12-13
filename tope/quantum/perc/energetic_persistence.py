"""Exact finite simplicial superlevel persistence over F2 (small complexes)."""
import math
from .adaptive_complex import faces,canonical

def persistence(scores,*,max_faces=4000):
    # Faces must enter before cofaces: raise each face to max coface score.
    weight={}
    for cell,v in scores.items():
        c=canonical(cell);v=float(v)
        if not math.isfinite(v):raise ValueError("nonfinite filtration")
        if (1<<len(c))-1>max_faces:raise ValueError("persistence budget exceeded")
        for f in faces(c):
            weight[f]=max(v,weight.get(f,-math.inf))
            if len(weight)>max_faces:raise ValueError("persistence budget exceeded")
    order=sorted(weight,key=lambda c:(-weight[c],len(c),c));idx={c:i for i,c in enumerate(order)}
    pivots={};births=set();deaths={}
    for j,c in enumerate(order):
        col={idx[c[:i]+c[i+1:]] for i in range(len(c))} if len(c)>1 else set()
        while col and max(col) in pivots:col^=pivots[max(col)]
        if col:
            p=max(col);pivots[p]=col;deaths[p]=j
        else:births.add(j)
    return tuple((len(order[i])-1,weight[order[i]],weight[order[deaths[i]]] if i in deaths else -math.inf,order[i]) for i in sorted(births))
