"""Reproducible experiments. Each returns a list of row dicts and can be
written to CSV and plotted by :mod:`deanonsim.cli`."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import adversary as adv
from .propagation import RelayParams, dandelion_pp, diffusion
from .topology import bitcoin_like

PROTOCOLS = {"diffusion": diffusion, "dandelion++": dandelion_pp}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _row(**kw):
    k, n = kw.pop("hits"), kw.pop("trials")
    lo, hi = wilson(k, n)
    return {**kw, "accuracy": k / n, "ci_low": lo, "ci_high": hi, "trials": n}


def spy_fraction(n=1000, trials=400, fractions=(0.02, 0.05, 0.1, 0.15, 0.2, 0.3),
                 topologies=4, seed=0, params: RelayParams | None = None):
    """Exp. 1: first-spy accuracy vs fraction of adversarial peers."""
    params = params or RelayParams()
    rng = np.random.default_rng(seed)
    rows = []
    for frac in fractions:
        hits = {name: 0 for name in PROTOCOLS}
        total = 0
        for _ in range(topologies):
            topo = bitcoin_like(n, rng=rng)
            spies = adv.choose_spies(n, frac, rng)
            honest = np.flatnonzero(~spies)
            for _ in range(trials // topologies):
                src = int(rng.choice(honest))
                total += 1
                for name, proto in PROTOCOLS.items():
                    prop = proto(topo, src, rng, params)
                    hits[name] += adv.first_spy(prop, spies) == src
        for name in PROTOCOLS:
            rows.append(_row(protocol=name, spy_fraction=frac, hits=hits[name], trials=total))
    return rows


def supernode(n=1000, trials=400, connections=(1, 2, 4, 8, 16), topologies=4, seed=1,
              params: RelayParams | None = None):
    """Exp. 2: supernode eavesdropper accuracy vs connections per node,
    under both inbound-timer models: "shared" (one timer for all inbound
    peers of a node, as in Bitcoin Core) and "independent" (one per link)."""
    params = params or RelayParams()
    rng = np.random.default_rng(seed)
    honest_mask = np.ones(n, dtype=bool)
    rows = []
    for timer in ("shared", "independent"):
        p = replace(params, shared_inbound_timer=(timer == "shared"))
        for k in connections:
            hits = {(pr, e): 0 for pr in PROTOCOLS for e in ("first-timestamp", "reporter-centre")}
            total = 0
            for _ in range(topologies):
                topo = bitcoin_like(n, rng=rng)
                for _ in range(trials // topologies):
                    src = int(rng.integers(n))
                    total += 1
                    for name, proto in PROTOCOLS.items():
                        prop = proto(topo, src, rng, p)
                        ts = adv.supernode_timestamps(prop, honest_mask, rng, k, p)
                        hits[(name, "first-timestamp")] += adv.first_timestamp(ts) == src
                        hits[(name, "reporter-centre")] += adv.reporter_center(ts, topo) == src
            for (name, est), h in hits.items():
                rows.append(_row(protocol=name, inbound_timer=timer, estimator=est,
                                 connections=k, hits=h, trials=total))
    return rows


def privacy_latency(n=1000, trials=400, qs=(0.05, 0.1, 0.2, 0.4, 1.0), spy=0.1,
                    topologies=4, seed=2, params: RelayParams | None = None):
    """Exp. 3: Dandelion++ fluff probability q vs privacy and latency.
    q = 1.0 is a one-hop stem (still hides the source behind one relay);
    plain diffusion is included as the baseline."""
    params = params or RelayParams()
    rng = np.random.default_rng(seed)
    rows = []
    configs = [("diffusion", None)] + [("dandelion++", q) for q in qs]
    for name, q in configs:
        p = params if q is None else replace(params, dandelion_q=q)
        proto = PROTOCOLS[name]
        hits = total = 0
        t50, t90, stem = [], [], []
        for _ in range(topologies):
            topo = bitcoin_like(n, rng=rng)
            spies = adv.choose_spies(n, spy, rng)
            honest = np.flatnonzero(~spies)
            for _ in range(trials // topologies):
                src = int(rng.choice(honest))
                prop = proto(topo, src, rng, p)
                hits += adv.first_spy(prop, spies) == src
                total += 1
                t50.append(prop.time_to_fraction(0.5))
                t90.append(prop.time_to_fraction(0.9))
                stem.append(len(prop.stem) - 1)
        rows.append(_row(protocol=name, q=q if q is not None else "", hits=hits, trials=total,
                         t50_median=float(np.median(t50)), t90_median=float(np.median(t90)),
                         t90_p95=float(np.percentile(t90, 95)),
                         mean_stem_hops=float(np.mean(stem))))
    return rows
