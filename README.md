# p2p-deanon-sim

![tests](https://github.com/aashitashyam/p2p-deanon-sim/actions/workflows/tests.yml/badge.svg)

**How well can an adversary link a Bitcoin transaction to the IP of the node that created it, and how much does Dandelion++ help?**

`deanonsim` is a small, tested Python simulator for studying **transaction deanonymization on Bitcoin-like peer-to-peer networks**. It models the overlay topology, the two relay protocols used in practice (Bitcoin Core's *diffusion* and *Dandelion++*), and two adversary models from the literature. Then it measures how often each attack finds the true source.

![First-spy attack vs. fraction of spy peers](figures/spy_fraction.svg)

## What is modelled

| Component | Model |
|---|---|
| Topology | Each node opens 8 outbound connections to random peers, inbound capped at 125 (Bitcoin Core defaults). Edges remember who initiated them. |
| Diffusion | Every node announces to its peers after exponential delays, plus log-normal network latency. Each outbound peer has its own timer (mean 2 s). All inbound peers of a node share one timer (mean 5 s) and hear the announcement at the same moment, as in Bitcoin Core (`NextInvToInbounds` in `net_processing.cpp`). An option gives every inbound link its own timer instead, the behaviour the early eavesdropping papers assumed. Arrival times are computed exactly with Dijkstra. |
| Dandelion++ | Each node picks 2 outbound stem relays per epoch. With probability *q* a node is a *diffuser* for the epoch. A transaction is forwarded along the stem until it reaches a diffuser, which starts ordinary diffusion (fluff). The source always takes at least one stem hop. |
| Spy-node adversary | A fraction *p* of peers are adversarial. They relay honestly but log arrival times and senders. **First-spy estimator**: blame the honest peer that delivered the transaction to the earliest spy. |
| Supernode adversary | One observer holds *k* inbound connections to every node and timestamps the first announcement from each. With the shared inbound timer all *k* connections are told at once; with independent timers the observer keeps the earliest. **First-timestamp** and a **Jordan-centre** ("reporter-centre") estimator over the earliest reporters. |

Accuracy is *P(estimate = true source)* over random honest sources, reported with 95 % Wilson intervals.

## Results (n = 1000 nodes, 400 transactions per point)

**1. Spy nodes.** Under diffusion, 10 % spy peers identify the source **≈ 30 %** of the time, and 30 % spies get **≈ 58 %**. Dandelion++ cuts this to ≈ 10 % and ≈ 30 %. Against first-spy, Dandelion++ accuracy tracks *p* closely. This is the probability that the source's first stem relay is a spy, which is the floor a stem-based design can offer against this estimator.

**2. Supernode.** The answer depends on how inbound peers are timed. If every inbound link has its own timer, accuracy against diffusion rises steeply with the adversary's connections per node: **16 % → 73 %** from 1 to 16 connections. This is why multi-connection eavesdroppers were effective against early Bitcoin. With Bitcoin Core's shared inbound timer, extra connections buy nothing: accuracy stays at **≈ 20 %** from 1 to 16 connections, because all of them are told at the same instant. The shared timer does not remove the attack (one connection per node still finds the source about one time in five); it removes the benefit of opening more. Against Dandelion++ the supernode sees only the fluff phase and stays **< 1 %** in both models. The Jordan-centre estimator does *not* beat first-timestamp in either model.

![Supernode eavesdropper](figures/supernode.svg)

**3. Privacy vs. latency.** Lowering Dandelion++'s fluff probability *q* lengthens the stem (mean ≈ 1/*q* hops) and adds latency: median time to reach 90 % of nodes goes from 2.7 s (diffusion) to 3.6 s at *q* = 0.1 and 4.3 s at *q* = 0.05. **Against a first-spy adversary, longer stems buy almost no extra privacy.** Accuracy stays near 10 % across all *q*. Longer stems are aimed at stronger, graph-aware adversaries, which is a natural next experiment.

![Privacy vs latency](figures/privacy_latency.svg)

Raw numbers are in [`results/`](results/).

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                 # 9 tests, ~20 s
python -m deanonsim --quick         # smoke run, ~10 s
python -m deanonsim                 # full run (n=1000, 400 trials/point), ~6 min
```

Use it as a library:

```python
import numpy as np
from deanonsim import bitcoin_like, diffusion, dandelion_pp, adversary as adv

rng = np.random.default_rng(0)
topo = bitcoin_like(1000, rng=rng)
spies = adv.choose_spies(1000, 0.1, rng)
prop = dandelion_pp(topo, source=42, rng=rng)
print(adv.first_spy(prop, spies) == 42, len(prop.stem) - 1, "stem hops")
```

## Assumptions and limitations

- Relay delays are drawn fresh for each transaction; Core's timers are Poisson processes shared across transactions, which matters once several transactions are in flight. INV/GETDATA round trips are folded into one latency term.
- Core keeps one inbound timer per network (IPv4, IPv6, Tor, ...), so an observer connecting over several networks gets a few independent draws. Here every node has a single inbound timer.
- Adversaries relay honestly, so Dandelion++ embargo timers never fire. Black-holing attacks are not modelled.
- Each transaction is a fresh Dandelion++ epoch. Intersection attacks across many transactions from the same node in one epoch are future work.
- Topology is random, not measured. Plugging in a measured snapshot (e.g. from [bitcoin-p2p-crawler](https://github.com/aashitashyam/bitcoin-p2p-crawler)) is a planned extension.

## Roadmap

- [ ] Graph-aware maximum-likelihood estimators (rumour centrality) for the spy model
- [ ] Multi-transaction intersection attacks within an epoch
- [ ] Measured topologies and latency distributions
- [ ] Erlay (BIP 330) set-reconciliation relay

## References

1. G. Fanti, P. Viswanath. *Anonymity Properties of the Bitcoin P2P Network.* NeurIPS 2017.
2. G. Fanti, S. B. Venkatakrishnan, S. Bakshi, B. Denby, S. Bhargava, A. Miller, P. Viswanath. *Dandelion++: Lightweight Cryptocurrency Networking with Formal Anonymity Guarantees.* ACM SIGMETRICS 2018.
3. A. Biryukov, D. Khovratovich, I. Pustogarov. *Deanonymisation of Clients in Bitcoin P2P Network.* ACM CCS 2014.
4. P. Koshy, D. Koshy, P. McDaniel. *An Analysis of Anonymity in Bitcoin Using P2P Network Traffic.* Financial Cryptography 2014.
5. BIP 156: Dandelion.

## Author

**Aashita Shyam**: M.Tech (Research), Communication Engineering, IIT Bombay · [aashitashyam.github.io](https://aashitashyam.github.io)

MIT licensed.
