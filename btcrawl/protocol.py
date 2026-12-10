"""Minimal, dependency-free implementation of the Bitcoin P2P wire format.

Only what a measurement crawler needs: message framing, ``version``,
``verack``, ``sendaddrv2`` (BIP 155), ``getaddr``, ``ping``/``pong``, and parsing
of ``version``, ``addr`` and ``addrv2`` replies.

Reference: https://developer.bitcoin.org/reference/p2p_networking.html
"""
from __future__ import annotations

import hashlib
import ipaddress
import io
import os
import struct
import time
from dataclasses import dataclass, field

MAGIC = {
    "mainnet": bytes.fromhex("f9beb4d9"),
    "testnet3": bytes.fromhex("0b110907"),
    "signet": bytes.fromhex("0a03cf40"),
    "regtest": bytes.fromhex("fabfb5da"),
}
DEFAULT_PORT = {"mainnet": 8333, "testnet3": 18333, "signet": 38333, "regtest": 18444}
PROTOCOL_VERSION = 70016
HEADER_LEN = 24
MAX_PAYLOAD = 4_000_000

SERVICE_FLAGS = {
    1 << 0: "NETWORK",
    1 << 2: "BLOOM",
    1 << 3: "WITNESS",
    1 << 6: "COMPACT_FILTERS",
    1 << 10: "NETWORK_LIMITED",
    1 << 11: "P2P_V2",
}

# BIP 155 network IDs -> (name, address length)
BIP155_NETWORKS = {1: ("ipv4", 4), 2: ("ipv6", 16), 3: ("torv2", 10), 4: ("torv3", 32),
                   5: ("i2p", 32), 6: ("cjdns", 16)}


class ProtocolError(Exception):
    pass


# ------------------------------------------------------------------ primitives
def sha256d(b: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(b).digest()).digest()


def checksum(payload: bytes) -> bytes:
    return sha256d(payload)[:4]


def ser_compact_size(n: int) -> bytes:
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def read_compact_size(f: io.BytesIO) -> int:
    b = _read(f, 1)[0]
    if b < 0xFD:
        return b
    size = {0xFD: 2, 0xFE: 4, 0xFF: 8}[b]
    return int.from_bytes(_read(f, size), "little")


def ser_string(s: bytes) -> bytes:
    return ser_compact_size(len(s)) + s


def read_string(f: io.BytesIO) -> bytes:
    return _read(f, read_compact_size(f))


def _read(f: io.BytesIO, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise ProtocolError(f"truncated payload: wanted {n} bytes, got {len(b)}")
    return b


def ip_to_16(ip: str) -> bytes:
    """IPv4 is encoded as an IPv4-mapped IPv6 address."""
    a = ipaddress.ip_address(ip)
    if a.version == 4:
        return b"\x00" * 10 + b"\xff\xff" + a.packed
    return a.packed


def ip_from_16(b: bytes) -> str:
    a = ipaddress.IPv6Address(b)
    return str(a.ipv4_mapped) if a.ipv4_mapped else str(a)


def services_names(services: int) -> list[str]:
    return [name for bit, name in SERVICE_FLAGS.items() if services & bit]


# ------------------------------------------------------------------ framing
def frame(command: str, payload: bytes = b"", network: str = "mainnet") -> bytes:
    cmd = command.encode("ascii")
    if len(cmd) > 12:
        raise ValueError("command too long")
    return (MAGIC[network] + cmd.ljust(12, b"\x00") + struct.pack("<I", len(payload))
            + checksum(payload) + payload)


@dataclass
class Header:
    command: str
    length: int
    checksum: bytes


def parse_header(h: bytes, network: str = "mainnet") -> Header:
    if len(h) != HEADER_LEN:
        raise ProtocolError("short header")
    if h[:4] != MAGIC[network]:
        raise ProtocolError(f"bad magic {h[:4].hex()}")
    command = h[4:16].rstrip(b"\x00").decode("ascii", errors="replace")
    (length,) = struct.unpack("<I", h[16:20])
    if length > MAX_PAYLOAD:
        raise ProtocolError(f"payload too large ({length})")
    return Header(command, length, h[20:24])


def verify_payload(hdr: Header, payload: bytes) -> None:
    if checksum(payload) != hdr.checksum:
        raise ProtocolError(f"bad checksum on {hdr.command}")


# ------------------------------------------------------------------ messages
def _net_addr(ip: str, port: int, services: int = 0) -> bytes:
    return struct.pack("<Q", services) + ip_to_16(ip) + struct.pack(">H", port)


def version_payload(peer_ip: str, peer_port: int, user_agent: str = "/btcrawl:0.1.0/",
                    start_height: int = 0, relay: bool = False,
                    nonce: int | None = None, timestamp: int | None = None) -> bytes:
    """We advertise no services and relay=False: the crawler never asks for
    transactions and announces nothing."""
    return (struct.pack("<iQq", PROTOCOL_VERSION, 0, timestamp or int(time.time()))
            + _net_addr(peer_ip, peer_port)
            + _net_addr("0.0.0.0", 0)
            + struct.pack("<Q", nonce if nonce is not None else int.from_bytes(os.urandom(8), "little"))
            + ser_string(user_agent.encode())
            + struct.pack("<i", start_height)
            + bytes([1 if relay else 0]))


@dataclass
class Version:
    version: int
    services: int
    timestamp: int
    nonce: int
    user_agent: str
    start_height: int
    relay: bool


def parse_version(payload: bytes) -> Version:
    f = io.BytesIO(payload)
    version, services, ts = struct.unpack("<iQq", _read(f, 20))
    _read(f, 26)  # addr_recv
    _read(f, 26)  # addr_from
    (nonce,) = struct.unpack("<Q", _read(f, 8))
    ua = read_string(f).decode("utf-8", errors="replace")
    (height,) = struct.unpack("<i", _read(f, 4))
    rest = f.read(1)
    return Version(version, services, ts, nonce, ua, height, bool(rest[0]) if rest else True)


@dataclass
class Addr:
    timestamp: int
    services: int
    network: str
    host: str
    port: int

    @property
    def is_ip(self) -> bool:
        return self.network in ("ipv4", "ipv6")


def addr_payload(addrs: list[Addr]) -> bytes:
    out = ser_compact_size(len(addrs))
    for a in addrs:
        out += struct.pack("<I", a.timestamp) + _net_addr(a.host, a.port, a.services)
    return out


def parse_addr(payload: bytes) -> list[Addr]:
    f = io.BytesIO(payload)
    n = read_compact_size(f)
    if n > 1000:
        raise ProtocolError("addr message with more than 1000 entries")
    out = []
    for _ in range(n):
        (ts,) = struct.unpack("<I", _read(f, 4))
        (svc,) = struct.unpack("<Q", _read(f, 8))
        host = ip_from_16(_read(f, 16))
        (port,) = struct.unpack(">H", _read(f, 2))
        out.append(Addr(ts, svc, "ipv6" if ":" in host else "ipv4", host, port))
    return out


def addrv2_payload(addrs: list[Addr]) -> bytes:
    ids = {name: nid for nid, (name, _) in BIP155_NETWORKS.items()}
    out = ser_compact_size(len(addrs))
    for a in addrs:
        nid = ids[a.network]
        raw = ipaddress.ip_address(a.host).packed if a.is_ip else bytes.fromhex(a.host)
        out += (struct.pack("<I", a.timestamp) + ser_compact_size(a.services)
                + bytes([nid]) + ser_string(raw) + struct.pack(">H", a.port))
    return out


def parse_addrv2(payload: bytes) -> list[Addr]:
    f = io.BytesIO(payload)
    n = read_compact_size(f)
    if n > 1000:
        raise ProtocolError("addrv2 message with more than 1000 entries")
    out = []
    for _ in range(n):
        (ts,) = struct.unpack("<I", _read(f, 4))
        svc = read_compact_size(f)
        nid = _read(f, 1)[0]
        raw = read_string(f)
        (port,) = struct.unpack(">H", _read(f, 2))
        name, expected = BIP155_NETWORKS.get(nid, (f"unknown-{nid}", None))
        if expected is not None and len(raw) != expected:
            raise ProtocolError(f"bad {name} address length {len(raw)}")
        if name == "ipv4":
            host = str(ipaddress.IPv4Address(raw))
        elif name == "ipv6":
            host = str(ipaddress.IPv6Address(raw))
        else:
            host = raw.hex()  # tor/i2p/cjdns: keep raw key bytes, never contacted
        out.append(Addr(ts, svc, name, host, port))
    return out


def ping_payload(nonce: int | None = None) -> bytes:
    return struct.pack("<Q", nonce if nonce is not None else int.from_bytes(os.urandom(8), "little"))


@dataclass
class Message:
    command: str
    payload: bytes = field(repr=False)
