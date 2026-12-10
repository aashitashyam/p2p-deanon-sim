"""Asynchronous Bitcoin network crawler.

For every reachable node the crawler performs one short-lived connection:

    TCP connect -> version -> (their version) -> sendaddrv2 + verack
                -> (their verack) -> getaddr -> collect addr/addrv2 -> close

and records handshake metadata (protocol version, user agent, services, best
height, latency) plus the addresses the node returned. Newly learned public
IPv4/IPv6 addresses are queued and crawled in turn (breadth-first), so the
crawl converges on the set of reachable listening nodes.

Design choices for responsible measurement:
* no transactions, blocks or inventory are requested or announced (relay=False);
* one connection per node, closed after a bounded time;
* bounded global concurrency and an optional hard cap on nodes contacted;
* private, reserved and non-IP (Tor/I2P/CJDNS) addresses are recorded but never contacted.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import protocol as P

log = logging.getLogger("btcrawl")

DNS_SEEDS = {
    "mainnet": [
        "seed.bitcoin.sipa.be", "dnsseed.bluematt.me", "seed.bitcoin.jonasschnelli.ch",
        "seed.btc.petertodd.net", "seed.bitcoin.sprovoost.nl", "dnsseed.emzy.de",
        "seed.bitcoin.wiz.biz",
    ],
    "testnet3": ["testnet-seed.bitcoin.jonasschnelli.ch", "seed.tbtc.petertodd.net",
                 "testnet-seed.bluematt.me"],
    "signet": ["seed.signet.bitcoin.sprovoost.nl"],
    "regtest": [],
}


@dataclass
class Config:
    network: str = "mainnet"
    concurrency: int = 64
    connect_timeout: float = 5.0
    handshake_timeout: float = 10.0
    addr_timeout: float = 15.0        # max wait for getaddr reply
    max_nodes: int | None = None      # stop after contacting this many nodes
    store_addrs: bool = True          # keep the full addr lists in the output
    allow_private: bool = False       # only for local testing
    ipv6: bool = True
    user_agent: str = "/btcrawl:0.1.0/"


# ------------------------------------------------------------------ one node
async def _read_msg(reader: asyncio.StreamReader, network: str) -> P.Message:
    hdr = P.parse_header(await reader.readexactly(P.HEADER_LEN), network)
    payload = await reader.readexactly(hdr.length)
    P.verify_payload(hdr, payload)
    return P.Message(hdr.command, payload)


async def probe(host: str, port: int, cfg: Config) -> dict:
    """Handshake with one node and ask it for addresses. Never raises."""
    rec: dict = {"host": host, "port": port, "ok": False, "ts": int(time.time())}
    t0 = time.perf_counter()
    writer = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port),
                                                cfg.connect_timeout)
        rec["connect_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        writer.write(P.frame("version", P.version_payload(host, port, cfg.user_agent),
                             cfg.network))
        await writer.drain()

        t_hs = time.perf_counter()
        deadline = t_hs + cfg.handshake_timeout
        got_version = got_verack = False
        addrs: list[P.Addr] = []
        getaddr_at = None

        while True:
            now = time.perf_counter()
            limit = deadline if getaddr_at is None else getaddr_at + cfg.addr_timeout
            if now >= limit:
                break
            try:
                msg = await asyncio.wait_for(_read_msg(reader, cfg.network), limit - now)
            except asyncio.TimeoutError:
                break

            if msg.command == "version" and not got_version:
                v = P.parse_version(msg.payload)
                got_version = True
                rec.update(version=v.version, services=v.services,
                           services_names=P.services_names(v.services),
                           user_agent=v.user_agent, start_height=v.start_height,
                           relay=v.relay, peer_time_offset=v.timestamp - int(time.time()))
                # BIP 155: sendaddrv2 must be sent before our verack.
                writer.write(P.frame("sendaddrv2", b"", cfg.network)
                             + P.frame("verack", b"", cfg.network))
                await writer.drain()
            elif msg.command == "verack" and not got_verack:
                got_verack = True
                rec["handshake_ms"] = round((time.perf_counter() - t_hs) * 1000, 1)
                writer.write(P.frame("getaddr", b"", cfg.network))
                await writer.drain()
                getaddr_at = time.perf_counter()
            elif msg.command == "ping":
                writer.write(P.frame("pong", msg.payload, cfg.network))
                await writer.drain()
            elif msg.command in ("addr", "addrv2"):
                batch = (P.parse_addr if msg.command == "addr" else P.parse_addrv2)(msg.payload)
                addrs.extend(batch)
                # The getaddr reply is one large message; small ones are gossip.
                if len(batch) > 10:
                    break

        rec["ok"] = got_version and got_verack
        if not rec["ok"]:
            rec["error"] = "handshake incomplete"
        rec["addr_count"] = len(addrs)
        rec["addr_networks"] = _count(a.network for a in addrs)
        if cfg.store_addrs:
            rec["addrs"] = [[a.network, a.host, a.port, a.timestamp, a.services] for a in addrs]
        rec["_addrs"] = addrs
    except (asyncio.TimeoutError, TimeoutError):
        rec["error"] = "timeout"
    except (OSError, asyncio.IncompleteReadError) as e:
        rec["error"] = type(e).__name__
    except P.ProtocolError as e:
        rec["error"] = f"protocol: {e}"
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
    return rec


def _count(it) -> dict:
    out: dict = {}
    for x in it:
        out[x] = out.get(x, 0) + 1
    return out


# ------------------------------------------------------------------ crawl
def contactable(host: str, cfg: Config) -> bool:
    try:
        a = ipaddress.ip_address(host)
    except ValueError:
        return False
    if a.version == 6 and not cfg.ipv6:
        return False
    return cfg.allow_private or a.is_global


async def resolve_seeds(network: str) -> list[tuple[str, int]]:
    loop = asyncio.get_running_loop()
    port = P.DEFAULT_PORT[network]
    out = set()
    for seed in DNS_SEEDS[network]:
        try:
            infos = await asyncio.wait_for(loop.getaddrinfo(seed, port), 10)
            out.update((i[4][0], port) for i in infos)
        except Exception as e:  # noqa: BLE001
            log.warning("seed %s failed: %s", seed, e)
    return sorted(out)


class Crawler:
    def __init__(self, cfg: Config, out_path: Path):
        self.cfg = cfg
        self.out_path = out_path
        self.queue: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
        self.seen: set[tuple[str, int]] = set()
        self.contacted = 0
        self.reachable = 0
        self.non_ip_seen: set[tuple[str, str]] = set()

    def enqueue(self, host: str, port: int, force: bool = False) -> None:
        key = (host, port)
        if key in self.seen:
            return
        if not force and not contactable(host, self.cfg):
            return
        self.seen.add(key)
        self.queue.put_nowait(key)

    async def _worker(self, fh) -> None:
        while True:
            host, port = await self.queue.get()
            try:
                if self.cfg.max_nodes is not None and self.contacted >= self.cfg.max_nodes:
                    continue
                self.contacted += 1
                rec = await probe(host, port, self.cfg)
                addrs: list[P.Addr] = rec.pop("_addrs", [])
                if rec["ok"]:
                    self.reachable += 1
                for a in addrs:
                    if a.is_ip:
                        self.enqueue(a.host, a.port)
                    else:
                        self.non_ip_seen.add((a.network, a.host))
                fh.write(json.dumps(rec) + "\n")
                if self.contacted % 100 == 0:
                    fh.flush()
                    log.info("contacted %d  reachable %d  queued %d  known %d",
                             self.contacted, self.reachable, self.queue.qsize(), len(self.seen))
            finally:
                self.queue.task_done()

    async def run(self, seeds: list[tuple[str, int]]) -> dict:
        for h, p in seeds:
            self.enqueue(h, p, force=True)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with self.out_path.open("w") as fh:
            workers = [asyncio.create_task(self._worker(fh)) for _ in range(self.cfg.concurrency)]
            await self.queue.join()
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
        summary = {"network": self.cfg.network, "seeds": len(seeds),
                   "contacted": self.contacted, "reachable": self.reachable,
                   "addresses_known": len(self.seen),
                   "non_ip_addresses_seen": len(self.non_ip_seen),
                   "duration_s": round(time.time() - t0, 1), "config": asdict(self.cfg)}
        self.out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
        return summary


def parse_hostport(s: str, network: str) -> tuple[str, int]:
    if s.startswith("["):  # [ipv6]:port
        host, _, port = s[1:].partition("]:")
        return host, int(port or P.DEFAULT_PORT[network])
    if s.count(":") == 1:
        host, port = s.split(":")
        return host, int(port)
    return s, P.DEFAULT_PORT[network]


def shuffle(xs):
    xs = list(xs)
    random.shuffle(xs)
    return xs
