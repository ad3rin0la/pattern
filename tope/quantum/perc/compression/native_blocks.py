"""Optional compiled reduced-block Gram kernel. Explicit build, no implicit compile."""
from pathlib import Path
import ctypes,subprocess
import torch

def build_native(output,compiler='c++'):
    output=Path(output).resolve()
    subprocess.run([compiler,'-O3','-std=c++17','-shared','-fPIC',str(Path(__file__).with_name('reduced_blocks.cpp')),'-o',str(output)],check=True)
    return output

class NativeGram:
    def __init__(self,path):
        self.lib=ctypes.CDLL(str(Path(path).resolve()));self.fn=self.lib.perc_gram_add
        self.fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t];self.fn.restype=ctypes.c_int
    def __call__(self,blocks,m):
        if m<1:raise ValueError('positive multiplicity')
        g=torch.zeros(m,m,dtype=torch.float64)
        for a in blocks:
            if a.device.type!='cpu' or a.dtype!=torch.float64 or a.shape[-1]!=m or a.requires_grad:raise ValueError('real CPU float64 no-grad blocks required')
            b=a.contiguous().reshape(-1,m)
            if self.fn(b.data_ptr(),g.data_ptr(),b.shape[0],m):raise RuntimeError('native Gram error')
        return g
    def __deepcopy__(self,memo):return self # immutable loaded shared library
