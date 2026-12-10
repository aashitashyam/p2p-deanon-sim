"""Transaction propagation models.

Two relay protocols are simulated on a :class:`~deanonsim.topology.Topology`:

* **Diffusion** (Bitcoin Core since 2015): when a node learns a transaction
  it announces it to each neighbour after an independent exponential delay
  ("trickling"). Core uses a shorter mean for outbound peers (2 s) than for
  inbound peers (5 s). With independent per-link delays, arrival times are a
  first-passage-percolation problem, solved exactly with Dijkstra.

* **Dandelion++** (Fanti et al., SIGMETRICS 2018; BIP 156): an *anonymity
  phase* (stem) forwards the transaction along a random path over outbound
  links; at every hop the receiving node is, for the current epoch, either a
  *relayer* (keeps stemming) or, with probability ``q``, a *diffuser* (starts
  normal diffusion — the fluff phase).

Simplifications (documented in the README): per-transaction independent
exponential delays rather than shared per-peer Poisson timers; INV/GETDATA
round trips folded into one latency term; no embargo timers (adversaries
relay honestly, so the stem never stalls).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .topology import Topology


@dataclass
class RelayParams:
    mean_delay_outbound: float = 2.0   # s, Core trickle to outbound peers
    mean_delay_inbound: float = 5.0    # s, Core trickle to inbound peers
    latency_median: float = 0.10       # s, one-way network latency (log-normal)
    latency_sigma: float = 0.5
    dandelion_q: float = 0.1           # P(node is a diffuser this epoch)
    stem_relays: int = 2               # outbound peers used as stem relays
    max_stem: int = 50                 # safety cap on stem length


@dataclass
class Propagation:
    """Result of spreading one transaction.

    arrival[v]  time node v first received the transaction
    parent[v]   neighbour that delivered it (-1 for the origin of diffusion)
    stem        nodes on the stem, starting with the true source
                (just ``[source]`` for plain diffusion)
    announce[v] time v starts announcing it to ordinary peers (equal to
                arrival, except stem nodes, which only announce once the
                fluffed copy reaches them)
    """
    source: int
    arrival: np.ndarray
    parent: np.ndarray
    stem: list[int]
    announce: np.ndarray

    def time_to_fraction(self, frac: float) -> float:
        t = np.sort(self.arrival[np.isfinite(self.arrival)])
        k = int(np.ceil(frac * len(self.arrival))) - 1
        return float(t[min(k, len(t) - 1)])


def _latency(rng: np.random.Generator, p: RelayParams) -> float:
    return float(p.latency_median * np.exp(p.latency_sigma * rng.standard_normal()))


def _diffuse_from(topo: Topology, origin: int, t0: float, rng: np.random.Generator,
                  p: RelayParams, arrival: np.ndarray, parent: np.ndarray,
                  origin_parent: int) -> None:
    """Dijkstra over random per-link delays, starting at `origin` at time t0."""
    arrival[origin] = t0
    parent[origin] = origin_parent
    done = np.zeros(topo.n, dtype=bool)
    heap = [(t0, origin)]
    while heap:
        t, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        for v in topo.outbound[u]:
            if not done[v]:
                tv = t + rng.exponential(p.mean_delay_outbound) + _latency(rng, p)
                if tv < arrival[v]:
                    arrival[v], parent[v] = tv, u
                    heapq.heappush(heap, (tv, v))
        for v in topo.inbound[u]:
            if not done[v]:
                tv = t + rng.exponential(p.mean_delay_inbound) + _latency(rng, p)
                if tv < arrival[v]:
                    arrival[v], parent[v] = tv, u
                    heapq.heappush(heap, (tv, v))


def diffusion(topo: Topology, source: int, rng: np.random.Generator,
              p: RelayParams | None = None) -> Propagation:
    p = p or RelayParams()
    arrival = np.full(topo.n, np.inf)
    parent = np.full(topo.n, -2, dtype=int)
    _diffuse_from(topo, source, 0.0, rng, p, arrival, parent, -1)
    return Propagation(source, arrival, parent, [source], arrival.copy())


def dandelion_pp(topo: Topology, source: int, rng: np.random.Generator,
                 p: RelayParams | None = None,
                 diffusers: np.ndarray | None = None,
                 stem_choice: list[list[int]] | None = None) -> Propagation:
    """Dandelion++ stem followed by diffusion from the first diffuser.

    `diffusers` (bool array) and `stem_choice` (each node's stem relays) are
    per-epoch state; pass them in to share an epoch across transactions,
    otherwise a fresh epoch is drawn.
    """
    p = p or RelayParams()
    if diffusers is None:
        diffusers = rng.random(topo.n) < p.dandelion_q
    if stem_choice is None:
        stem_choice = draw_stem_relays(topo, rng, p)

    arrival = np.full(topo.n, np.inf)
    parent = np.full(topo.n, -2, dtype=int)
    stem = [source]
    arrival[source], parent[source] = 0.0, -1
    t, u, prev = 0.0, source, -1
    # The source never fluffs its own transaction: it always takes one stem hop.
    while True:
        relays = stem_choice[u]
        if not relays:
            break
        v = relays[0] if prev == -1 else relays[int(rng.integers(len(relays)))]
        t += _latency(rng, p)
        if np.isfinite(arrival[v]):        # loop: fluff where we are
            break
        arrival[v], parent[v] = t, u
        stem.append(v)
        prev, u = u, v
        if diffusers[v] or len(stem) > p.max_stem:
            break
    # Fluff: ordinary diffusion from the last stem node. Stem nodes already hold
    # the transaction, so they keep their (earlier) arrival times.
    fluff = stem[-1]
    stem_arrival = {s: (arrival[s], parent[s]) for s in stem}
    arrival[:] = np.inf
    parent[:] = -2
    _diffuse_from(topo, fluff, stem_arrival[fluff][0], rng, p, arrival, parent,
                  stem_arrival[fluff][1])
    announce = arrival.copy()
    for s, (ts, ps) in stem_arrival.items():
        arrival[s], parent[s] = ts, ps
    return Propagation(source, arrival, parent, stem, announce)


def draw_stem_relays(topo: Topology, rng: np.random.Generator,
                     p: RelayParams | None = None) -> list[list[int]]:
    p = p or RelayParams()
    out = []
    for u in range(topo.n):
        peers = topo.outbound[u]
        k = min(p.stem_relays, len(peers))
        out.append([peers[i] for i in rng.choice(len(peers), size=k, replace=False)] if k else [])
    return out
