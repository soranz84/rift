"""Local SANISAND material with committed state and algorithmic tangent.

The update is the viscoplastic form of Dafalias & Manzari (2004): the
rate-independent model is recovered as mu -> 0.  The state is committed at the
material point; the tangent is obtained by finite differences of the update.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .materials import numerical_tangent


@dataclass
class SandState:
    e: float
    alpha: float = 0.0
    z: float = 0.0
    ev: float = 0.0


class SANISANDMaterial:
    def __init__(self, G0=125.0, nu=0.10, Mc=1.30, lam=0.03, e0=0.90,
                 xi=0.70, h0=8.0, ch=0.90, nb=1.30, A0=0.70, nd=2.50,
                 mu=2e-4, max_step=2e-4, m=0.05, zmax=10.0, cz=100.0,
                 pa=100.0):
        self.p = dict(G0=G0, nu=nu, Mc=Mc, lam=lam, e0=e0, xi=xi, h0=h0,
                      ch=ch, nb=nb, A0=A0, nd=nd, mu=mu, max_step=max_step,
                      m=m, zmax=zmax, cz=cz, pa=pa)

    def initial_state(self, e0):
        return SandState(e=float(e0))

    def _point(self, q, p, st):
        s = self.p
        e = st.e
        p = max(float(p), 1e-6)
        ec = s["e0"] - s["lam"] * (p / s["pa"]) ** s["xi"]
        psi = e - ec
        G = s["G0"] * s["pa"] * (2.97 - e) ** 2 / (1.0 + e) * np.sqrt(p / s["pa"])
        K = 2.0 * (1.0 + s["nu"]) / (3.0 * (1.0 - 2.0 * s["nu"])) * G
        ab = np.sqrt(2.0 / 3.0) * (s["Mc"] * np.exp(-s["nb"] * psi) - s["m"])
        ad = np.sqrt(2.0 / 3.0) * (s["Mc"] * np.exp(s["nd"] * psi) - s["m"])
        eta = q / p
        sgn = 1.0 if eta - st.alpha >= 0 else -1.0
        b0 = s["G0"] * s["h0"] * (1.0 - s["ch"] * e) * (p / s["pa"]) ** -0.5
        hh = b0 / max(abs(st.alpha), 0.10)
        F = abs(eta - st.alpha) - s["m"]
        Ad = s["A0"] * (1.0 + max(st.z * sgn, 0.0))
        D = Ad * (ad - st.alpha) * sgn
        return G, K, ab, F, D, sgn, hh

    def update(self, stress, dstrain, state):
        q, p = float(stress[0]), float(stress[1])
        da, ds3 = float(dstrain[0]), float(dstrain[1])
        s = self.p
        n = max(1, int(np.ceil(abs(da) / s["max_step"])))
        h = da / n
        st = SandState(**state.__dict__)
        for _ in range(n):
            p = max(p, 1e-6)
            G, K, ab, F, D, sgn, hh = self._point(q, p, st)
            L = s["mu"] * max(F, 0.0)
            dq = 3.0 * G * (h - np.sqrt(2.0 / 3.0) * L)
            dp = ds3 + dq / 3.0
            if L > 0.0:
                dev = dp / K + L * D
                st.alpha += (2.0 / 3.0) * L * hh * (ab - st.alpha)
                st.z += -s["cz"] * max(-L * D, 0.0) * (s["zmax"] * sgn + st.z)
                st.alpha = float(np.clip(st.alpha, -2.0, 2.0))
                st.z = float(np.clip(st.z, -s["zmax"], s["zmax"]))
            else:
                dev = dp / K
            q += dq
            p += dp
            st.ev += dev
            st.e -= (1.0 + st.e) * dev
        return (q, p), st

    def tangent(self, stress, dstrain, state, h=1e-6):
        return numerical_tangent(self, stress, dstrain, state, h)
