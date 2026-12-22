"""Experimental arithmetic gyrocomplex reference engine (PERC-ATG)."""
from .exact import (DependencyCertificate, GeneratorModule, discover_dependencies,
                    projective_height, rational_reconstruct)
from .sphere import (RationalAnchor, polar_coefficients, tangent_projection,
                     parallel_transport, sphere_retract, align_phase)
from .harmonics import (sphere_moment, harmonic_pair, harmonic_triple,
                        harmonic_product_coordinates, spin_coupling, coupled_harmonic,
                        RationalHarmonicFrame, HarmonicCouplingPlan)
from .atlas import AtomicSector, AtomicChart, AtomicAtlas, ArithmeticGyrocell
from .topology import ArithmeticHodge
from .compiler import (ArithmeticHamiltonian, compile_fermion_hamiltonian,
                       compile_connected_interactions, solve_arithmetic_dmrg)

__all__ = [
    "DependencyCertificate","GeneratorModule","discover_dependencies","projective_height",
    "rational_reconstruct","RationalAnchor","polar_coefficients","tangent_projection",
    "parallel_transport","sphere_retract","align_phase","sphere_moment","harmonic_pair",
    "harmonic_triple","harmonic_product_coordinates","spin_coupling","coupled_harmonic",
    "RationalHarmonicFrame","HarmonicCouplingPlan",
    "AtomicSector","AtomicChart","AtomicAtlas","ArithmeticGyrocell","ArithmeticHodge",
    "ArithmeticHamiltonian","compile_fermion_hamiltonian","compile_connected_interactions",
    "solve_arithmetic_dmrg",
]
