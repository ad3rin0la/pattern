"""Sector-aware transferable structural frames and gyrosimplex coefficient cells."""
from dataclasses import dataclass
import torch
from .exact import GeneratorModule
from .sphere import RationalAnchor, polar_coefficients
from ..gyrosimplex import gyro_sum, project


@dataclass(frozen=True)
class AtomicSector:
    atomic_number: int
    charge: int
    twice_spin: int
    basis_id: str

    def __post_init__(self):
        if (any(type(i) is not int for i in (self.atomic_number,self.charge,self.twice_spin))
                or not 1<=self.atomic_number<=118 or self.atomic_number-self.charge<0
                or not 0<=self.twice_spin<=self.atomic_number-self.charge
                or (self.atomic_number-self.charge-self.twice_spin)%2
                or not isinstance(self.basis_id,str) or not self.basis_id):
            raise ValueError("invalid atomic sector")


@dataclass(frozen=True)
class AtomicChart:
    sector: AtomicSector
    module: GeneratorModule
    anchors: tuple

    def __post_init__(self):
        if not isinstance(self.sector,AtomicSector) or not isinstance(self.module,GeneratorModule):
            raise TypeError("sector and exact generator module required")
        if not self.module.basis or any(not isinstance(a,RationalAnchor) or
                len(a.coordinates)!=len(self.module.basis) for a in self.anchors):
            raise ValueError("anchors must lie on the reduced real coefficient sphere")


class AtomicAtlas:
    """Explicit sector atlas. Sharing a module is not physical transfer calibration."""
    def __init__(self):
        self._charts={}

    def register(self,chart):
        if not isinstance(chart,AtomicChart) or chart.sector in self._charts:
            raise ValueError("unique explicit sector chart required")
        self._charts[chart.sector]=chart

    def get(self,sector):
        return self._charts[sector]

    def transfer(self,source,target,coefficients,**options):
        """Exact frame change for compatible word dictionaries in SAME sector.

        Different basis IDs are allowed only when the caller assigns both
        modules the same word semantics. Charge/spin transitions require a
        physical map outside this frame-change routine.
        """
        if ((source.atomic_number,source.charge,source.twice_spin) !=
                (target.atomic_number,target.charge,target.twice_spin)):
            raise ValueError("cross-sector physical transition operator required")
        a,b=self.get(source),self.get(target)
        if (coefficients.ndim<1 or coefficients.shape[-1]!=len(a.module.basis)
                or not (coefficients.is_floating_point() or coefficients.is_complex())
                or not torch.isfinite(coefficients).all()):
            raise ValueError("reduced coefficient dimension mismatch")
        C=b.module.coordinates_of(a.module.basis,**options)
        matrix=coefficients.new_tensor([[float(v) for v in row] for row in C])
        return coefficients@matrix.T


@dataclass(frozen=True)
class ArithmeticGyrocell:
    """A Klein gyrocell with an independent continuous coefficient sphere.

    Vertices are NOT wavefunction amplitudes. A shared exact frame maps the
    coefficient field to structural word coordinates, with no claim that its
    Euclidean coefficient norm is the physical wavefunction norm.
    """
    vertices: torch.Tensor
    module: GeneratorModule

    def evaluate(self, weights, coefficients):
        point=project(gyro_sum(self.vertices,weights))
        reduced=self.module.reduce(coefficients)
        radius,direction=polar_coefficients(reduced)
        return point,radius,direction

    def reconstruct(self, reduced):
        """Sparse word field reconstructed in the canonical module frame."""
        if reduced.ndim<1 or reduced.shape[-1]!=len(self.module.basis):
            raise ValueError("reduced coefficient dimension mismatch")
        out={}
        for i,col in enumerate(self.module.basis):
            for word,v in col.items():
                out[word]=out.get(word,0)+reduced[...,i]*float(v)
        return out
