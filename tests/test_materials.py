from rift.materials import ElasticTriaxial


def test_protocol_reference_material():
    m = ElasticTriaxial(E=30e3, nu=0.3)
    st = m.initial_state(0.8)
    (q, p), st2 = m.update((0.0, 100.0), (0.001, 0.0), st)
    assert q > 0.0
    assert p > 100.0
    assert st2.void_ratio < st.void_ratio
