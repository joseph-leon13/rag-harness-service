"""Refuse Python-level outbound connections except loopback and allowed hosts, and record each one.

A tripwire for tests and quality runs, not a firewall. It patches `socket.getaddrinfo` and
`socket.socket.connect`/`connect_ex` for the whole process, so it covers everything that connects
through Python sockets, background threads included: `requests`/urllib3 (DeepEval's PostHog
uploader), httpx and the OpenAI SDK, and asyncio connections. A new telemetry path in a future
library version that uses those fails here instead of leaking.

It does NOT cover:
- UDP datagrams sent on an unconnected socket (`sendto`, `sendmsg`);
- networking done in C below Python's socket module, e.g. grpcio's own resolver and transport;
- sockets created from `_socket` directly;
- child processes.

Where data must not leave, run the job with operating-system egress limits as well, e.g. a
container on an internal network that can reach only the Gateway.
"""

import ipaddress
import socket
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

LOOPBACK_NAMES = frozenset({"localhost", "localhost.localdomain"})


class EgressDenied(OSError):
    """Raised instead of resolving or connecting to a host that is not allowed."""


@dataclass
class EgressLog:
    allowed_hosts: frozenset[str]
    denied: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def deny(self, target: str) -> None:
        with self._lock:
            self.denied.append(target)


def _is_loopback(host: str) -> bool:
    if host.lower() in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_allowed(host: str, log: EgressLog) -> bool:
    return _is_loopback(host) or host.lower() in log.allowed_hosts


@contextmanager
def egress_guard(allowed_hosts: Iterable[str] = ()) -> Iterator[EgressLog]:
    """While active, only loopback and `allowed_hosts` (names or addresses) can be resolved or
    connected to. Everything else raises `EgressDenied` and is recorded in the returned log."""
    log = EgressLog(allowed_hosts=frozenset(h.lower() for h in allowed_hosts))
    original_getaddrinfo = socket.getaddrinfo
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def guarded_getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else str(host)
        if host is not None and not _host_allowed(name, log):
            log.deny(f"resolve {name}")
            raise EgressDenied(f"egress denied: resolving {name}")
        return original_getaddrinfo(host, *args, **kwargs)

    def _check(address) -> None:
        if isinstance(address, tuple) and address:
            host = str(address[0])
            if not _host_allowed(host, log):
                log.deny(f"connect {host}")
                raise EgressDenied(f"egress denied: connecting to {host}")

    def guarded_connect(self, address):
        _check(address)
        return original_connect(self, address)

    def guarded_connect_ex(self, address):
        _check(address)
        return original_connect_ex(self, address)

    socket.getaddrinfo = guarded_getaddrinfo
    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    try:
        yield log
    finally:
        socket.getaddrinfo = original_getaddrinfo
        socket.socket.connect = original_connect
        socket.socket.connect_ex = original_connect_ex
