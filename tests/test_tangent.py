import numpy as np
from rift.materials import ElasticTriaxial, numerical_tangent


def test_elastic_algorithmic_tangent():
    m = ElasticTriaxial(E=30e3, nu=0.3)
    st = m.initial_state(0.8)
    stress = (0.0, 100.0)
    dstrain = (0.001, 0.0)
    J = m.tangent(stress, dstrain, st)
    G = 30e3 / (2 * 1.3)
    K = 30e3 / (3 * 0.4)
    # dq/deps_a = 3G, dp/deps_a = G, dp/dsigma3 = 1
    assert np.isclose(J[0, 0], 3 * G, rtol=1e-5)
    assert np.isclose(J[1, 0], G, rtol=1e-5)
    assert np.isclose(J[1, 1], 1.0, rtol=1e-5)
    J2 = numerical_tangent(m, stress, dstrain, st)
    assert np.allclose(J, J2)
