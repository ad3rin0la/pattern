"""Device-resident sparse incidence and block contraction kernels.

Uses native PyTorch CUDA/MPS dispatch, not custom compiled GPU extensions.
Floating-point summation order can vary; require independent parity tests.
"""
import torch

def incidence_apply(rows,cols,values,x,nrows,*,transpose=False,ncols=None,block=65536):
    """Sparse COO matrix-vector/matrix product without dense materialization.
    Supports autograd in values and x. Duplicate entries are summed."""
    if rows.ndim!=1 or cols.shape!=rows.shape or values.shape!=rows.shape or rows.dtype!=torch.long or cols.dtype!=torch.long or block<1 or nrows<0 or x.ndim<1:
        raise ValueError("invalid COO input")
    if any(t.device!=x.device for t in (rows,cols,values)) or values.dtype!=x.dtype:
        raise ValueError("common device/dtype required")
    if transpose:
        if ncols is None:raise ValueError("transpose requires ncols")
        rows,cols,nrows=cols,rows,ncols
    if nrows<0 or (len(rows) and ((rows<0).any() or (rows>=nrows).any() or (cols<0).any() or (cols>=len(x)).any())):raise ValueError("invalid COO indices")
    out=x.new_zeros((nrows,*x.shape[1:]))
    for r,c,w in zip(rows.split(block),cols.split(block),values.split(block)):
        out=out.index_add(0,r,x.index_select(0,c)*w.reshape((-1,)+(1,)*(x.ndim-1)))
    return out

def grouped_bilinear(left,right,weights,indices,noutputs,*,block=4096):
    """Batched sparse scalar contractions L_i @ R_i and segmented reduction.

    Inputs left/right (jobs, m, k)/(jobs,k,n), output (noutputs,m,n).
    This handles homogeneous reduced block shapes; group distinct shapes
    before dispatch. Does not replace SU(2) Wigner kernels yet.
    """
    if left.ndim!=3 or right.ndim!=3 or left.shape[0]!=right.shape[0] or left.shape[2]!=right.shape[1] or weights.shape!=(len(left),) or indices.shape!=(len(left),) or indices.dtype!=torch.long or block<1 or noutputs<0:
        raise ValueError("invalid grouped contraction")
    if any(t.device!=left.device for t in (right,weights,indices)) or any(t.dtype!=left.dtype for t in (right,weights)):
        raise ValueError("common device/dtype required")
    if len(indices) and ((indices<0).any() or (indices>=noutputs).any()):raise ValueError("invalid output group")
    out=left.new_zeros((noutputs,left.shape[1],right.shape[2]))
    for a,b,w,i in zip(left.split(block),right.split(block),weights.split(block),indices.split(block)):
        out=out.index_add(0,i,torch.bmm(a,b)*w[:,None,None])
    return out
