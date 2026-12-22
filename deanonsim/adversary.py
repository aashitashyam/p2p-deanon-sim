"""Deanonymization adversaries and source estimators.

Two adversary models from the literature:

* **Spy nodes / botnet** (Fanti & Viswanath, "Anonymity Properties of the
  Bitcoin P2P Network", 2017): a fraction ``p`` of ordinary peers are
  controlled by the adversary. They relay honestly but log, for every
  transaction, when it arrived and which neighbour sent it.

* **Supernode eavesdropper** (Biryukov, Khovratovich & Pustogarov, CCS 2014;
  Koshy et al., FC 2014): a well-provisioned observer opens ``k`` inbound
  connections to every reachable node and timestamps the first announcement
  it hears from each one. Extra connections only help when each inbound link
  has its own relay timer; with Bitcoin Core's shared inbound timer all ``k``
  connections are told at the same instant.

Estimators return a single guess for the source; accuracy over many random
sources is the probability of correct deanonymization (the recall metric
used by Fanti et al.).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .propagation import Propagation, RelayParams
from .topology import Topology


def choose_spies(n: int, fraction: float, rng: np.random.Generator) -> np.ndarray:
    spies = np.zeros(n, dtype=bool)
    spies[rng.choice(n, size=int(round(fraction * n)), replace=False)] = True
    return spies


# ---------------------------------------------------------------- spy nodes
def first_spy(prop: Propagation, spies: np.ndarray) -> int:
    """Guess the honest neighbour that delivered the transaction to the
    earliest spy. Against Dandelion++ this is the stem predecessor of the
    first spy on the stem, if any; otherwise a node near the fluff point."""
    spy_idx = np.flatnonzero(spies & np.isfinite(prop.arrival))
    if len(spy_idx) == 0:
        return -1
    first = spy_idx[np.argmin(prop.arrival[spy_idx])]
    return int(prop.parent[first])


# ---------------------------------------------------------------- supernode
def supernode_timestamps(prop: Propagation, honest: np.ndarray, rng: np.random.Generator,
                         connections: int = 1, p: RelayParams | None = None) -> np.ndarray:
    """Time at which the supernode first hears each honest node announce.

    The supernode is an inbound peer of everyone. If the propagation used a
    shared inbound timer (``prop.inbound_wait`` is set), all of its `k` links
    to a node are told on that node's single inbound tick, the same one its
    honest inbound peers hear, so `k` makes no difference. Otherwise each
    link is trickled independently at the inbound rate and the supernode
    keeps the earliest of its `k` links."""
    p = p or RelayParams()
    n = len(prop.announce)
    if prop.inbound_wait is not None:
        delays = prop.inbound_wait
    else:
        delays = rng.exponential(p.mean_delay_inbound, size=(connections, n)).min(axis=0)
    lat = p.latency_median * np.exp(p.latency_sigma * rng.standard_normal(n))
    ts = prop.announce + delays + lat
    ts[~honest] = np.inf
    return ts


def first_timestamp(ts: np.ndarray) -> int:
    return int(np.argmin(ts))


def reporter_center(ts: np.ndarray, topo: Topology, k: int = 8) -> int:
    """Jordan-centre heuristic: among the earliest `k` reporters and their
    neighbours, pick the node minimising the hop distance to the farthest of
    those reporters. More robust than first-timestamp when announcement
    delays are noisy."""
    order = np.argsort(ts)[:k]
    dist = np.stack([_bfs(topo, int(r)) for r in order])
    candidates = set(int(r) for r in order)
    for r in order:
        candidates.update(topo.neighbors(int(r)))
    cand = np.fromiter(candidates, dtype=int)
    ecc = dist[:, cand].max(axis=0)
    # tie-break by earliest timestamp
    best = cand[ecc == ecc.min()]
    return int(best[np.argmin(ts[best])])


def _bfs(topo: Topology, s: int) -> np.ndarray:
    d = np.full(topo.n, np.iinfo(np.int32).max, dtype=np.int64)
    d[s] = 0
    q = deque([s])
    while q:
        u = q.popleft()
        for v in topo.neighbors(u):
            if d[v] > d[u] + 1:
                d[v] = d[u] + 1
                q.append(v)
    return d
