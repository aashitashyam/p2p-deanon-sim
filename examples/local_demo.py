"""Offline demo: spin up a small fake Bitcoin network on localhost and crawl it.

    python examples/local_demo.py

Each fake node knows a few random others; starting from one seed, the crawler
discovers and handshakes with all of them.
"""
import asyncio
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from btcrawl import protocol as P  # noqa: E402
from btcrawl.analyze import analyze  # noqa: E402
from btcrawl.crawler import Config, Crawler  # noqa: E402
from btcrawl.fakenode import FakeNode  # noqa: E402

UAS = ["/Satoshi:28.0.0/", "/Satoshi:27.1.0/", "/Satoshi:26.0.0/", "/Satoshi:25.1.0/", "/btcd:0.24.2/"]


async def main(n=40):
    rng = random.Random(1)
    nodes = [FakeNode([], user_agent=rng.choice(UAS), height=870000 - rng.randint(0, 3))
             for _ in range(n)]
    ports = [await nd.start() for nd in nodes]
    for nd in nodes:
        nd.addrs = [P.Addr(1700000000, 9, "ipv4", "127.0.0.1", p) for p in rng.sample(ports, 12)]
    out = Path(tempfile.mkdtemp()) / "demo.jsonl"
    cfg = Config(network="regtest", allow_private=True, addr_timeout=2, connect_timeout=1)
    summary = await Crawler(cfg, out).run([("127.0.0.1", ports[0])])
    for nd in nodes:
        await nd.stop()
    print(summary["reachable"], "of", n, "fake nodes discovered and handshaken\n")
    print(analyze(out))


if __name__ == "__main__":
    asyncio.run(main())
