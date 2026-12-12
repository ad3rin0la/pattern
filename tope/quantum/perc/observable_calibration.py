"""Grouped observable-specific calibration and fail-closed inference.

Calibration samples contain normalized per-observable errors and
predicted nonnegative error scores from a frozen predictor. Families,
not correlated geometries, are exchangeable units. This module does not
claim distribution-free guarantees under chemical distribution shift.
"""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class ObservableCalibration:
    margins: dict
    group_counts: dict
    alpha: float
    def upper(self,predicted):
        out={}
        for name,margin in self.margins.items():
            if name not in predicted:out[name]=float("inf");continue
            v=float(predicted[name])
            out[name]=v+margin if math.isfinite(v) and v>=0 else float("inf")
        return out
    def accepted(self,predicted):
        upper=self.upper(predicted)
        return bool(upper) and all(v<=1 for v in upper.values()),upper

def calibrate_observables(records,observables,*,alpha=.1,excluded_groups=(),simultaneous=True):
    """records: group, predicted, actual (each error normalized by tolerance).
    
    One-sided conformal residuals, maximum within each family. Bonferroni
    allocation controls the union across observables when simultaneous.
    Insufficient families return infinity, not an optimistic zero margin.
    Scores/normalization must be fixed before calibration. Missing labels
    cannot certify an observable.
    """
    names=tuple(observables)
    if not names or len(set(names))!=len(names) or not 0<alpha<1:raise ValueError("invalid calibration controls")
    a=alpha/len(names) if simultaneous else alpha
    maxima={m:{} for m in names}
    for row in records:
        g=row["group"]
        if g in excluded_groups:raise ValueError("calibration group leakage")
        for m in names:
            if m not in row["actual"] or m not in row["predicted"]:continue
            x=float(row["actual"][m]);p=float(row["predicted"][m])
            if min(x,p)<0 or not all(math.isfinite(v) for v in (x,p)):raise ValueError("invalid normalized error")
            maxima[m][g]=max(maxima[m].get(g,0.),x-p,0.)
    margins={};counts={}
    for m,d in maxima.items():
        n=len(d);k=math.ceil((n+1)*(1-a))
        margins[m]=sorted(d.values())[k-1] if 1<=k<=n else float("inf")
        counts[m]=n
    return ObservableCalibration(margins,counts,alpha)

def choose_observable_chart(candidates,calibrations,predictions,*,reference=None):
    """Choose a fixed audited chart BEFORE a trajectory starts.

    Each candidate is (name,cost,callback); independent predicted errors
    and calibration bounds per observable must pass. If none pass, use
    explicit reference callback or raise. Do not call at every MD step:
    abrupt changes between energy charts would break conservation.
    """
    for name,cost,callback in sorted(candidates,key=lambda x:x[1]):
        if name not in calibrations or name not in predictions:continue
        ok,upper=calibrations[name].accepted(predictions[name])
        if ok:return dict(name=name,callback=callback,upper=upper,backend="learned")
    if reference is None:raise RuntimeError("no certified observable chart; independent reference required")
    return dict(name="reference",callback=reference,upper=None,backend="reference")
