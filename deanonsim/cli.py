"""Command-line entry point: ``python -m deanonsim [--quick]``.

Runs all experiments, writes CSVs to ``results/`` and figures to ``figures/``.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import experiments as ex  # noqa: E402

COLORS = {"diffusion": "#c2410c", "dandelion++": "#0f766e"}


def write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_spy(rows, out: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in ex.PROTOCOLS:
        r = [x for x in rows if x["protocol"] == name]
        xs = [x["spy_fraction"] for x in r]
        ax.plot(xs, [x["accuracy"] for x in r], "o-", color=COLORS[name], label=name)
        ax.fill_between(xs, [x["ci_low"] for x in r], [x["ci_high"] for x in r],
                        color=COLORS[name], alpha=0.15)
    _style(ax, "First-spy attack vs. fraction of spy peers", "fraction of peers that are spies",
           "P(source correctly identified)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_supernode(rows, out: Path):
    """First-timestamp estimator under both inbound-timer models. (The
    reporter-centre rows are in the CSV; they track first-timestamp.)"""
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = {"shared": "shared inbound timer (Bitcoin Core)",
              "independent": "independent timer per link"}
    for name in ex.PROTOCOLS:
        for timer, ls in (("shared", "-"), ("independent", "--")):
            r = [x for x in rows if x["protocol"] == name and x["inbound_timer"] == timer
                 and x["estimator"] == "first-timestamp"]
            xs = [x["connections"] for x in r]
            ax.plot(xs, [x["accuracy"] for x in r], "o" + ls, color=COLORS[name],
                    label=f"{name}, {labels[timer]}")
            ax.fill_between(xs, [x["ci_low"] for x in r], [x["ci_high"] for x in r],
                            color=COLORS[name], alpha=0.12)
    ax.set_xscale("log", base=2)
    _style(ax, "Supernode eavesdropper (first-timestamp)", "adversary connections per node",
           "P(source correctly identified)")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_tradeoff(rows, out: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in rows:
        c = COLORS[r["protocol"]]
        ax.errorbar(r["t90_median"], r["accuracy"],
                    yerr=[[r["accuracy"] - r["ci_low"]], [r["ci_high"] - r["accuracy"]]],
                    fmt="o", color=c, capsize=3)
        label = "diffusion" if r["protocol"] == "diffusion" else f"q = {r['q']}"
        ax.annotate(label, (r["t90_median"], r["accuracy"]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8)
    _style(ax, "Privacy vs. latency (10 % spies)", "median time to reach 90 % of nodes (s)",
           "P(source correctly identified)")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="small run for smoke testing")
    ap.add_argument("--n", type=int, default=1000, help="number of nodes")
    ap.add_argument("--trials", type=int, default=400, help="transactions per data point")
    ap.add_argument("--out", type=Path, default=Path("."))
    a = ap.parse_args(argv)
    n, trials = (300, 40) if a.quick else (a.n, a.trials)

    for name, fn, plot in (("spy_fraction", ex.spy_fraction, plot_spy),
                           ("supernode", ex.supernode, plot_supernode),
                           ("privacy_latency", ex.privacy_latency, plot_tradeoff)):
        t = time.time()
        rows = fn(n=n, trials=trials)
        write_csv(rows, a.out / "results" / f"{name}.csv")
        (a.out / "figures").mkdir(parents=True, exist_ok=True)
        plot(rows, a.out / "figures" / f"{name}.svg")
        print(f"{name:16s} {len(rows):3d} rows  {time.time() - t:6.1f}s")


if __name__ == "__main__":
    main()
