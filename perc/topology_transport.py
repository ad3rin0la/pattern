"""Smooth fixed-support energy chart transitions and orthonormal frame alignment."""
import torch

def smooth_gate(q,lo,hi):
    if not lo<hi:raise ValueError("gate interval must be increasing")
    t=((q-lo)/(hi-lo)).clamp(0,1)
    return t**3*(10-15*t+6*t*t)

def blend_energy(R,old,new,score,*,lo=0.,hi=1.):
    w=smooth_gate(score(R),lo,hi)
    if w.numel()!=1:raise ValueError("scalar chart weight required")
    return (1-w)*old(R)+w*new(R)

def align_frame(reference,frame):
    """Equal-rank orthonormal frames, common ambient metric already whitened."""
    if reference.ndim!=2 or reference.shape!=frame.shape:raise ValueError("equal frame shape required")
    eye=torch.eye(frame.shape[1],dtype=frame.dtype,device=frame.device)
    if not torch.allclose(frame.mH@frame,eye,atol=1e-6,rtol=1e-6) or not torch.allclose(reference.mH@reference,eye,atol=1e-6,rtol=1e-6):
        raise ValueError("orthonormal frames required")
    u,s,vh=torch.linalg.svd(frame.mH@reference,full_matrices=False)
    return frame@(u@vh),s
