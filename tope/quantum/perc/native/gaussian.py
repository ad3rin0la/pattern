"""Explicitly built optional C++ backend; Python reference remains default."""
from pathlib import Path
import argparse
import ctypes as ct
import os
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE/"gaussian.cpp"
DEFAULT=HERE/("libperc_gaussian.dylib" if sys.platform=="darwin" else "libperc_gaussian.so")
DP=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
IP=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")


def build(*,output=DEFAULT,cxx=None,openmp=False,vector_report=False):
    """Explicit build; GCC/Clang C++17, Linux/macOS. Never builds on import."""
    output=Path(output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    args=[cxx or os.environ.get("CXX","c++"),"-O3","-std=c++17","-fPIC","-shared"]
    if openmp:args.append("-fopenmp")
    if vector_report:args.append("-fopt-info-vec-optimized")  # GCC diagnostic
    subprocess.run([*args,str(SOURCE),"-o",str(output)],check=True)
    return output


def library(path=None):
    p=Path(path or os.environ.get("PERC_NATIVE_LIBRARY",DEFAULT)).resolve()
    lib=ct.CDLL(str(p))
    lib.perc_create.argtypes=[ct.c_int,IP,IP,IP,DP,DP,DP];lib.perc_create.restype=ct.c_void_p
    lib.perc_destroy.argtypes=[ct.c_void_p];lib.perc_destroy.restype=None
    lib.perc_one.argtypes=[ct.c_void_p,ct.c_int,DP,DP,DP,DP,DP];lib.perc_one.restype=None
    lib.perc_column.argtypes=[ct.c_void_p,ct.c_int,DP];lib.perc_column.restype=None
    lib.perc_column_masked.argtypes=[ct.c_void_p,ct.c_int,IP,DP];lib.perc_column_masked.restype=None
    lib.perc_column_derivative.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,DP];lib.perc_column_derivative.restype=None
    lib.perc_gradient.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,DP,DP,DP,DP,DP];lib.perc_gradient.restype=None
    lib.perc_openmp.argtypes=[];lib.perc_openmp.restype=ct.c_int
    lib.perc_boys.argtypes=[ct.c_int,ct.c_double];lib.perc_boys.restype=ct.c_double
    return lib


def _d(x):return np.ascontiguousarray(x,dtype=np.float64)


class GaussianContext:
    def __init__(self,aos,positions,*,path=None):
        self.lib=library(path);self.n=len(aos);self.m=self.n*(self.n+1)//2
        self.ptr=None;self.nq=len(positions)
        if self.n<1 or self.m>2**31-1:raise ValueError("invalid AO count")
        if any(sum(a.angular)>4 or len(a.angular)!=3 or min(a.angular)<0 for a in aos):
            raise ValueError("native path supports Cartesian s through g; use Python for higher orders")
        off=np.array([0,*np.cumsum([len(a.exponents) for a in aos])],dtype=np.int32)
        angular=np.ascontiguousarray([a.angular for a in aos],dtype=np.int32)
        atoms=np.ascontiguousarray([a.atom for a in aos],dtype=np.int32)
        xyz=_d(positions)[atoms]
        exps=_d([x for a in aos for x in a.exponents]);weights=_d([x for a in aos for x in a.weights])
        self.ptr=self.lib.perc_create(self.n,off,angular,atoms,xyz,exps,weights)
        if not self.ptr:raise RuntimeError("native context creation failed")

    def close(self):
        if self.ptr:
            self.lib.perc_destroy(self.ptr);self.ptr=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def _check(self):
        if not self.ptr:raise RuntimeError("native context is closed")

    def _centers(self,centers,charges):
        xyz,z=_d(centers),_d(charges)
        if xyz.shape!=(len(z),3) or z.ndim!=1 or len(z)<self.nq or not np.isfinite(xyz).all() or not np.isfinite(z).all():
            raise ValueError("invalid center arrays")
        return xyz,z

    def one(self,centers,charges):
        self._check();xyz,z=self._centers(centers,charges)
        out=[np.empty((self.n,self.n),dtype=np.float64) for _ in range(3)]
        self.lib.perc_one(self.ptr,len(z),xyz,z,*out)
        return tuple(out)

    def column(self,pivot):
        self._check()
        if not -1<=pivot<self.m:raise ValueError("invalid pair pivot")
        out=np.empty(self.m,dtype=np.float64);self.lib.perc_column(self.ptr,pivot,out)
        return out

    def masked_column(self,pivot,active):
        self._check()
        active=np.ascontiguousarray(active,dtype=np.int32)
        if not 0<=pivot<self.m or active.shape!=(self.m,):raise ValueError("invalid pair mask")
        out=np.empty(self.m,dtype=np.float64)
        self.lib.perc_column_masked(self.ptr,pivot,active,out)
        return out

    def column_derivative(self,pivot,atom,axis):
        self._check()
        if not 0<=pivot<self.m or not 0<=atom<self.nq or not 0<=axis<3:raise ValueError("invalid derivative index")
        out=np.empty(self.m,dtype=np.float64)
        self.lib.perc_column_derivative(self.ptr,pivot,atom,axis,out)
        return out

    def gradient(self,centers,charges,density,weighted_density,*,include_eri=True):
        self._check();xyz,z=self._centers(centers,charges)
        p,w=_d(density),_d(weighted_density)
        if p.shape!=(self.n,self.n) or w.shape!=p.shape or not np.isfinite(p).all() or not np.isfinite(w).all():
            raise ValueError("invalid density matrices")
        out=np.empty_like(xyz)
        self.lib.perc_gradient(self.ptr,self.nq,len(z),int(include_eri),xyz,z,p,w,out)
        return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openmp",action="store_true")
    parser.add_argument("--output",type=Path,default=DEFAULT)
    parser.add_argument("--cxx")
    parser.add_argument("--vector-report",action="store_true")
    args=parser.parse_args()
    print(build(output=args.output,cxx=args.cxx,openmp=args.openmp,vector_report=args.vector_report))
