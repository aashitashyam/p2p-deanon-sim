"""Bitcoin-like overlay topologies.

Bitcoin Core nodes open a small, fixed number of *outbound* connections
(8 full-relay by default) to peers they pick themselves, and accept up to
~125 *inbound* connections. The resulting overlay is an undirected graph
whose edges remember which side initiated them. That direction matters for
relay timing (Core trickles to inbound peers more slowly than to outbound
peers) and for Dandelion++ (stem relays are chosen among outbound peers).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Topology:
    n: int
    # outbound[u] = peers u connected to; inbound[u] = peers that connected to u
    outbound: list[list[int]] = field(default_factory=list)
    inbound: list[list[int]] = field(default_factory=list)

    def neighbors(self, u: int) -> list[int]:
        return self.outbound[u] + self.inbound[u]

    def is_outbound(self, u: int, v: int) -> bool:
        """True if v is one of u's outbound peers."""
        return v in self._out_sets[u]

    def finalize(self) -> "Topology":
        self._out_sets = [set(o) for o in self.outbound]
        return self

    def degree_stats(self) -> dict:
        deg = np.array([len(self.outbound[u]) + len(self.inbound[u]) for u in range(self.n)])
        return {"mean": float(deg.mean()), "min": int(deg.min()), "max": int(deg.max())}

    def to_networkx(self):
        import networkx as nx

        g = nx.Graph()
        g.add_nodes_from(range(self.n))
        for u in range(self.n):
            for v in self.outbound[u]:
                g.add_edge(u, v)
        return g


def bitcoin_like(n: int, outbound: int = 8, max_inbound: int = 125,
                 rng: np.random.Generator | None = None) -> Topology:
    """Each node opens `outbound` connections to distinct random peers,
    respecting an inbound cap. Duplicate (u,v)/(v,u) links are avoided."""
    rng = rng or np.random.default_rng()
    if outbound >= n:
        raise ValueError("outbound degree must be smaller than n")
    topo = Topology(n, [[] for _ in range(n)], [[] for _ in range(n)])
    linked: list[set[int]] = [set() for _ in range(n)]
    for u in rng.permutation(n):
        u = int(u)
        attempts = 0
        while len(topo.outbound[u]) < outbound and attempts < 50 * outbound:
            attempts += 1
            v = int(rng.integers(n))
            if v == u or v in linked[u] or len(topo.inbound[v]) >= max_inbound:
                continue
            topo.outbound[u].append(v)
            topo.inbound[v].append(u)
            linked[u].add(v)
            linked[v].add(u)
    return topo.finalize()
