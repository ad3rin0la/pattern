"""Fixed-chart real transfer kernels for PERC SU(2) product environments."""
import torch


def transfer(left, right, core):
    """L[t,a,b] R[t,c,d] C[a,c,e] C[b,d,f] -> M[t,e,f].

    Three staged batched matrix products, without a Kronecker operator.
    Supports rectangular bond dimensions and arbitrary (including
    nonsymmetric) real input messages; no symmetry assumption.
    """
    a,c,e = core.shape
    t = left.shape[0]
    x = (left.transpose(1,2) @ core.reshape(a,c*e)).reshape(t,a,c,e)
    y = (right.transpose(1,2) @ x.transpose(1,2).reshape(t,c,a*e))
    y = y.reshape(t,c,a,e).transpose(1,2).reshape(t,a*c,e)
    return y.transpose(1,2) @ core.reshape(a*c,e)


def product_local_matrix(left, right, outside, basis, weights):
    """One graphable assembly/reduction/projection region per term chunk.

    Uses native PyTorch contractions, not a custom fused CUDA kernel.
    The coefficient axis is reduced before the final basis projection.
    """
    p = basis.shape[-1]
    v = torch.einsum("tab,tcd,tef,bdfq,t->aceq",
                     left,right,outside,basis,weights)
    return basis.reshape(-1,p).T @ v.reshape(-1,p)
