"""btcrawl command line.

  python -m btcrawl crawl  [--network mainnet] [--max-nodes N] [--out data/crawl.jsonl]
  python -m btcrawl probe  HOST[:PORT]
  python -m btcrawl analyze data/crawl.jsonl [--figures figures/]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from . import protocol as P
from .crawler import Config, Crawler, parse_hostport, probe, resolve_seeds, shuffle


def main(argv=None):
    ap = argparse.ArgumentParser(prog="btcrawl", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("crawl", help="crawl the reachable network")
    c.add_argument("--network", choices=list(P.MAGIC), default="mainnet")
    c.add_argument("--seed", action="append", default=[], help="HOST[:PORT], repeatable")
    c.add_argument("--no-dns-seeds", action="store_true")
    c.add_argument("--max-nodes", type=int, default=None)
    c.add_argument("--concurrency", type=int, default=64)
    c.add_argument("--no-ipv6", action="store_true")
    c.add_argument("--no-store-addrs", action="store_true", help="smaller output files")
    c.add_argument("--out", type=Path, default=Path("data/crawl.jsonl"))

    p = sub.add_parser("probe", help="handshake with a single node")
    p.add_argument("target")
    p.add_argument("--network", choices=list(P.MAGIC), default="mainnet")

    a = sub.add_parser("analyze", help="summarise a crawl")
    a.add_argument("jsonl", type=Path)
    a.add_argument("--figures", type=Path, default=None)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.cmd == "crawl":
        cfg = Config(network=args.network, concurrency=args.concurrency,
                     max_nodes=args.max_nodes, ipv6=not args.no_ipv6,
                     store_addrs=not args.no_store_addrs)

        async def go():
            seeds = [parse_hostport(s, args.network) for s in args.seed]
            if not args.no_dns_seeds:
                seeds += await resolve_seeds(args.network)
            if not seeds:
                raise SystemExit("no seeds: pass --seed or allow DNS seeds")
            return await Crawler(cfg, args.out).run(shuffle(seeds))

        print(json.dumps(asyncio.run(go()), indent=2))
    elif args.cmd == "probe":
        host, port = parse_hostport(args.target, args.network)
        rec = asyncio.run(probe(host, port, Config(network=args.network)))
        rec.pop("_addrs", None)
        rec.pop("addrs", None)
        print(json.dumps(rec, indent=2))
    elif args.cmd == "analyze":
        from .analyze import analyze
        print(analyze(args.jsonl, args.figures))


if __name__ == "__main__":
    main()
