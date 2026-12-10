import asyncio
import io
import json

import pytest

from btcrawl import protocol as P
from btcrawl.analyze import analyze, client_family
from btcrawl.crawler import Config, Crawler, contactable, parse_hostport, probe
from btcrawl.fakenode import FakeNode


def test_verack_frame_matches_known_bytes():
    # Empty payload checksum is the well-known 0x5df6e0e2.
    assert P.frame("verack").hex() == (
        "f9beb4d9" "76657261636b000000000000" "00000000" "5df6e0e2")


@pytest.mark.parametrize("n", [0, 1, 0xFC, 0xFD, 0xFFFF, 0x10000, 0xFFFFFFFF, 0x100000000])
def test_compact_size_roundtrip(n):
    assert P.read_compact_size(io.BytesIO(P.ser_compact_size(n))) == n


def test_version_roundtrip():
    pl = P.version_payload("1.2.3.4", 8333, "/test:1/", 123, relay=False, nonce=7, timestamp=99)
    v = P.parse_version(pl)
    assert (v.version, v.user_agent, v.start_height, v.relay, v.nonce, v.timestamp) == (
        P.PROTOCOL_VERSION, "/test:1/", 123, False, 7, 99)


def test_ip_encoding():
    assert P.ip_from_16(P.ip_to_16("8.8.8.8")) == "8.8.8.8"
    assert P.ip_from_16(P.ip_to_16("2001:db8::1")) == "2001:db8::1"


def test_addr_and_addrv2_roundtrip():
    addrs = [P.Addr(1700000000, 1033, "ipv4", "198.51.100.7", 8333),
             P.Addr(1700000001, 9, "ipv6", "2001:db8::7", 8333)]
    assert P.parse_addr(P.addr_payload(addrs)) == addrs
    tor = P.Addr(1700000002, 9, "torv3", "ab" * 32, 8333)
    assert P.parse_addrv2(P.addrv2_payload(addrs + [tor])) == addrs + [tor]


def test_bad_checksum_and_magic_rejected():
    msg = bytearray(P.frame("ping", P.ping_payload(1)))
    hdr = P.parse_header(bytes(msg[:24]))
    with pytest.raises(P.ProtocolError):
        P.verify_payload(hdr, bytes(msg[24:-1]) + b"\xff")
    with pytest.raises(P.ProtocolError):
        P.parse_header(bytes(msg[:24]), "testnet3")


def test_truncated_payload_raises():
    with pytest.raises(P.ProtocolError):
        P.parse_version(P.version_payload("1.2.3.4", 1)[:30])


def test_contactable_filters():
    cfg = Config()
    assert contactable("8.8.8.8", cfg)
    assert not contactable("10.0.0.1", cfg)
    assert not contactable("127.0.0.1", cfg)
    assert not contactable("not-an-ip", cfg)
    assert contactable("127.0.0.1", Config(allow_private=True))


def test_parse_hostport():
    assert parse_hostport("1.2.3.4", "mainnet") == ("1.2.3.4", 8333)
    assert parse_hostport("1.2.3.4:18444", "mainnet") == ("1.2.3.4", 18444)
    assert parse_hostport("[2001:db8::1]:8333", "mainnet") == ("2001:db8::1", 8333)


def test_client_family():
    assert client_family("/Satoshi:27.1.0/") == "Satoshi 27.x"
    assert client_family("/btcd:0.24.0/") == "btcd"
    assert client_family("") == "(empty)"


def test_probe_against_fake_node():
    async def go():
        node = FakeNode([P.Addr(1700000000, 9, "ipv4", "198.51.100.1", 8333),
                         P.Addr(1700000000, 9, "torv3", "cd" * 32, 8333)] * 6)
        port = await node.start()
        rec = await probe("127.0.0.1", port, Config(network="regtest", addr_timeout=3))
        await node.stop()
        return rec

    rec = asyncio.run(go())
    assert rec["ok"], rec
    assert rec["user_agent"] == "/Satoshi:27.1.0/"
    assert rec["start_height"] == 870000
    assert set(rec["services_names"]) == {"NETWORK", "WITNESS", "NETWORK_LIMITED"}
    assert rec["addr_count"] == 13  # 1 gossiped + 12 from getaddr (addrv2, incl. tor)
    assert rec["addr_networks"] == {"ipv4": 7, "torv3": 6}


def test_crawl_discovers_second_node(tmp_path):
    async def go():
        leaf = FakeNode([], user_agent="/Satoshi:26.0.0/")
        leaf_port = await leaf.start()
        hub = FakeNode([P.Addr(1700000000, 9, "ipv4", "127.0.0.1", leaf_port)] * 11)
        hub_port = await hub.start()
        cfg = Config(network="regtest", allow_private=True, addr_timeout=2, concurrency=4,
                     connect_timeout=1)
        summary = await Crawler(cfg, tmp_path / "c.jsonl").run([("127.0.0.1", hub_port)])
        await hub.stop()
        await leaf.stop()
        return summary, leaf.connections

    summary, leaf_conns = asyncio.run(go())
    assert summary["reachable"] == 2 and leaf_conns == 1
    report = analyze(tmp_path / "c.jsonl", tmp_path / "fig")
    assert "Satoshi 26.x" in report and (tmp_path / "fig" / "clients.png").exists()
    lines = (tmp_path / "c.jsonl").read_text().splitlines()
    recs = [json.loads(line) for line in lines]
    assert all(r["ok"] for r in recs if r["host"] == "127.0.0.1")
    # the gossiped TEST-NET address was tried (allow_private) and failed cleanly
    assert any(r["host"] == "203.0.113.9" and not r["ok"] for r in recs)
