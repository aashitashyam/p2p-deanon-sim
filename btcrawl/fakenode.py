"""A tiny fake Bitcoin node for offline tests and demos.

It speaks just enough of the protocol to complete a handshake, answer
``getaddr`` with a configurable address list (as ``addrv2`` if the client sent
``sendaddrv2``, else legacy ``addr``) and reply to nothing else.
"""
from __future__ import annotations

import asyncio
import struct
import time

from . import protocol as P


class FakeNode:
    def __init__(self, addrs: list[P.Addr], user_agent: str = "/Satoshi:27.1.0/",
                 height: int = 870000, network: str = "regtest", services: int = 1 | 8 | 1024):
        self.addrs, self.ua, self.height = addrs, user_agent, height
        self.network, self.services = network, services
        self.server: asyncio.base_events.Server | None = None
        self.port = 0
        self.connections = 0

    async def start(self, host: str = "127.0.0.1") -> int:
        self.server = await asyncio.start_server(self._handle, host, 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self.port

    async def stop(self):
        if self.server:
            self.server.close()
            await self.server.wait_closed()

    def _version(self) -> bytes:
        payload = P.version_payload("127.0.0.1", 0, self.ua, self.height, relay=True)
        # patch in our service bits (version_payload advertises none)
        return payload[:4] + struct.pack("<Q", self.services) + payload[12:]

    async def _handle(self, reader, writer):
        self.connections += 1
        wants_v2 = False
        send = lambda cmd, pl=b"": writer.write(P.frame(cmd, pl, self.network))  # noqa: E731
        try:
            while True:
                hdr = P.parse_header(await reader.readexactly(P.HEADER_LEN), self.network)
                payload = await reader.readexactly(hdr.length)
                P.verify_payload(hdr, payload)
                if hdr.command == "version":
                    P.parse_version(payload)
                    send("version", self._version())
                    send("ping", P.ping_payload())
                    await writer.drain()
                elif hdr.command == "sendaddrv2":
                    wants_v2 = True
                elif hdr.command == "verack":
                    send("verack")
                    # a little unsolicited gossip first, like real nodes
                    send("addr", P.addr_payload([P.Addr(int(time.time()), 1, "ipv4", "203.0.113.9", 8333)]))
                    await writer.drain()
                elif hdr.command == "getaddr":
                    pl = P.addrv2_payload(self.addrs) if wants_v2 else P.addr_payload(
                        [a for a in self.addrs if a.is_ip])
                    send("addrv2" if wants_v2 else "addr", pl)
                    await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError, P.ProtocolError):
            pass
        finally:
            writer.close()
