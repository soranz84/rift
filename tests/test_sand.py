import numpy as np
from rift.sand import SANISANDMaterial


def test_sand_state_and_tangent():
    m = SANISANDMaterial()
    st = m.initial_state(0.90)
    stress = (0.0, 100.0)
    dstrain = (1e-3, 0.0)
    (q, p), st2 = m.update(stress, dstrain, st)
    assert q > 0.0
    assert p >= 100.0 - 1e-9
    assert st2.e != st.e
    J = m.tangent(stress, dstrain, st)
    assert J.shape == (2, 2)
    assert np.all(np.isfinite(J))
    # central-difference self-consistency
    h = 1e-6
    (qp, _) = m.update(stress, (dstrain[0] + h, dstrain[1]), st)[0]
    (qm, _) = m.update(stress, (dstrain[0] - h, dstrain[1]), st)[0]
    assert np.allclose(J[:, 0], (np.array(qp) - np.array(qm)) / (2 * h), rtol=1e-4)
