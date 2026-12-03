"""rift: plane-strain finite-element strength reduction (SRM/SSR) for slopes.

Modules
-------
fem        Q4 plane-strain mesh, Mohr-Coulomb viscoplastic solver, SSR bisection
interface  embedded soil-nail bars with an elastic-plastic bond-slip interface
fem_exc    variant of the solver for a braced excavation with a structural wall
"""

from .fem import FeResult, QuadField, QuadMesh, SoilModel, SSRAnalysis, TerrainMesh

__all__ = ["FeResult", "QuadField", "QuadMesh", "SoilModel", "SSRAnalysis", "TerrainMesh"]
__version__ = "0.1.0"
