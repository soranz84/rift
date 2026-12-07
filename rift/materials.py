"""Minimal material interface for rift boundary-value drivers.

The interface is intentionally small: a material owns its state and updates it
from a strain increment.  Element and solver code should depend on this
protocol, not on a particular sand law.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Tuple

import numpy as np


@dataclass
class TriaxialState:
    """Committed state for a drained triaxial material point."""
    void_ratio: float
    back_stress: float = 0.0
    fabric: float = 0.0
    plastic_volume: float = 0.0


class TriaxialMaterial(Protocol):
    """Protocol for a triaxial material point.

    stress is (q, p); the increment is (d_eps_a, d_sigma_3).
    Implementations return the updated stress and a new committed state.
    """
    def initial_state(self, e0: float) -> TriaxialState: ...

    def update(self, stress: Tuple[float, float], dstrain: Tuple[float, float],
               state: TriaxialState) -> Tuple[Tuple[float, float], TriaxialState]: ...


class ElasticTriaxial:
    """Reference implementation used by the protocol test."""
    def __init__(self, E: float = 30e3, nu: float = 0.3):
        self.E = float(E); self.nu = float(nu)

    def initial_state(self, e0: float) -> TriaxialState:
        return TriaxialState(void_ratio=float(e0))

    def update(self, stress, dstrain, state):
        q, p = stress
        deps_a, ds3 = dstrain
        G = self.E / (2.0 * (1.0 + self.nu))
        K = self.E / (3.0 * (1.0 - 2.0 * self.nu))
        dq = 3.0 * G * deps_a
        dp = ds3 + dq / 3.0
        ev = dp / K
        st = TriaxialState(void_ratio=state.void_ratio - (1.0 + state.void_ratio) * ev,
                           back_stress=state.back_stress,
                           fabric=state.fabric,
                           plastic_volume=state.plastic_volume)
        return (q + dq, p + dp), st
