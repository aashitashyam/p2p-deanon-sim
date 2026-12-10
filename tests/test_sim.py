import numpy as np
import pytest

from deanonsim import RelayParams, bitcoin_like, dandelion_pp, diffusion
from deanonsim import adversary as adv
from deanonsim.experiments import wilson


@pytest.fixture
def topo():
    return bitcoin_like(300, rng=np.random.default_rng(7))


def test_topology_degrees(topo):
    assert all(len(o) == 8 for o in topo.outbound)
    assert sum(map(len, topo.inbound)) == 8 * topo.n
    for u in range(topo.n):
        assert u not in topo.outbound[u]
        assert len(set(topo.neighbors(u))) == len(topo.neighbors(u))  # no duplicate links


def test_diffusion_reaches_everyone_with_consistent_parents(topo):
    prop = diffusion(topo, 0, np.random.default_rng(1))
    assert np.isfinite(prop.arrival).all()
    assert prop.parent[0] == -1 and prop.arrival[0] == 0
    for v in range(1, topo.n):
        u = prop.parent[v]
        assert v in topo.neighbors(u)
        assert prop.arrival[u] < prop.arrival[v]


def test_dandelion_stem_uses_outbound_links(topo):
    rng = np.random.default_rng(2)
    for _ in range(50):
        prop = dandelion_pp(topo, 5, rng)
        assert prop.stem[0] == 5 and len(prop.stem) >= 2
        for a, b in zip(prop.stem, prop.stem[1:]):
            assert b in topo.outbound[a]
            assert prop.parent[b] == a
        assert np.isfinite(prop.arrival).all()


def test_stem_length_is_geometric():
    topo = bitcoin_like(2000, rng=np.random.default_rng(3))
    rng = np.random.default_rng(4)
    q = 0.2
    hops = [len(dandelion_pp(topo, int(rng.integers(2000)), rng, RelayParams(dandelion_q=q)).stem) - 1
            for _ in range(400)]
    # stem hops ~ Geometric(q) -> mean 1/q (minus loop truncation)
    assert 3.5 < np.mean(hops) < 5.5


def test_all_spy_neighbours_identify_source_under_diffusion(topo):
    rng = np.random.default_rng(5)
    spies = np.zeros(topo.n, dtype=bool)
    spies[topo.neighbors(10)] = True
    spies[10] = False
    prop = diffusion(topo, 10, rng)
    assert adv.first_spy(prop, spies) == 10


def test_dandelion_beats_diffusion_against_spies():
    from deanonsim.experiments import spy_fraction
    rows = spy_fraction(n=300, trials=200, fractions=(0.2,), topologies=2, seed=9)
    acc = {r["protocol"]: r["accuracy"] for r in rows}
    assert acc["dandelion++"] < acc["diffusion"]


def test_wilson_interval():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo < 0.21
    assert wilson(0, 10)[0] == 0.0
