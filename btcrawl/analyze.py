"""Summarise a crawl: client diversity, protocol versions, service flags,
latency, chain-tip agreement and the address-gossip graph."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def load(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def client_family(ua: str) -> str:
    """'/Satoshi:27.1.0/' -> 'Satoshi 27.x'; anything else -> its first token."""
    m = re.match(r"/Satoshi:(\d+)\.", ua or "")
    if m:
        return f"Satoshi {m.group(1)}.x"
    m = re.match(r"/([^:/]+)", ua or "")
    return m.group(1) if m else "(empty)"


def addr_graph(recs: list[dict]):
    """Directed graph: node -> addresses it returned to getaddr.
    Note: this is *address knowledge*, not the connection topology."""
    import networkx as nx

    g = nx.DiGraph()
    for r in recs:
        if not r.get("ok"):
            continue
        src = f"{r['host']}:{r['port']}"
        for net, host, port, *_ in r.get("addrs", []):
            if net in ("ipv4", "ipv6"):
                g.add_edge(src, f"{host}:{port}")
    return g


def analyze(path: Path, figures: Path | None = None) -> str:
    recs = load(path)
    ok = [r for r in recs if r.get("ok")]
    lines = [f"# Crawl summary: {path.name}", "",
             f"- nodes contacted: **{len(recs)}**",
             f"- handshake completed: **{len(ok)}** ({100 * len(ok) / max(len(recs), 1):.1f} %)"]
    if not ok:
        return "\n".join(lines)

    errs = Counter(r.get("error", "ok") for r in recs if not r.get("ok"))
    lines.append("- failures: " + ", ".join(f"{k} {v}" for k, v in errs.most_common()))

    conn = np.array([r["connect_ms"] for r in ok if "connect_ms" in r])
    lines.append(f"- TCP connect time: median {np.median(conn):.0f} ms, p90 {np.percentile(conn, 90):.0f} ms")

    heights = np.array([r["start_height"] for r in ok])
    tip = int(np.percentile(heights, 99))
    behind = int((heights < tip - 6).sum())
    lines.append(f"- best height ~{tip}; {behind} nodes ({100 * behind / len(ok):.1f} %) more than 6 blocks behind")

    def table(title, counter, top=12):
        out = ["", f"## {title}", "", "| value | nodes | share |", "|---|---:|---:|"]
        for k, v in counter.most_common(top):
            out.append(f"| {k} | {v} | {100 * v / len(ok):.1f} % |")
        return out

    lines += table("Client families", Counter(client_family(r["user_agent"]) for r in ok))
    lines += table("Protocol versions", Counter(r["version"] for r in ok))
    lines += table("Service flags", Counter(f for r in ok for f in r.get("services_names", [])))
    nets = Counter()
    for r in ok:
        nets.update(r.get("addr_networks", {}))
    lines += ["", "## Address types gossiped", "", "| network | addresses |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in nets.most_common()]

    if any("addrs" in r for r in ok):
        g = addr_graph(ok)
        indeg = np.array([d for _, d in g.in_degree()])
        lines += ["", "## Address-gossip graph",
                  f"- {g.number_of_nodes()} addresses, {g.number_of_edges()} edges",
                  f"- addresses returned by >= 10 crawled nodes: {(indeg >= 10).sum()}"]

    if figures:
        _plots(ok, figures)
        lines += ["", f"Figures written to `{figures}/`."]
    return "\n".join(lines)


def _plots(ok: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fam = Counter(client_family(r["user_agent"]) for r in ok).most_common(12)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([k for k, _ in fam][::-1], [v for _, v in fam][::-1], color="#0f766e")
    ax.set_title("Reachable nodes by client version", loc="left", fontweight="bold")
    ax.set_xlabel("nodes")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "clients.png", dpi=160)
    plt.close(fig)

    conn = np.sort([r["connect_ms"] for r in ok if "connect_ms" in r])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(conn, np.arange(1, len(conn) + 1) / len(conn), color="#c2410c")
    ax.set_xscale("log")
    ax.set_title("TCP connect latency (CDF)", loc="left", fontweight="bold")
    ax.set_xlabel("ms")
    ax.set_ylabel("fraction of nodes")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "connect_latency.png", dpi=160)
    plt.close(fig)
