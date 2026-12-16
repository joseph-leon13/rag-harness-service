"""Refuse Python-level outbound connections except loopback and allowed hosts, and record each one.

A tripwire for tests and quality runs, not a firewall. It patches `socket.getaddrinfo` and
`socket.socket.connect`/`connect_ex` for the whole process, so it covers everything that connects
through Python sockets, background threads included: `requests`/urllib3 (DeepEval's PostHog
uploader), httpx and the OpenAI SDK, and asyncio connections. A new telemetry path in a future
library version that uses those fails here instead of leaking.

An allowed NAME (the Gateway host) is resolved through the guard, and the addresses it resolves to
are allowed for connect() as well, because connect sees the address and not the name. Any other
address stays refused. (A hosted service sharing the Gateway's address would also pass.)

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
    resolved: set[str] = field(default_factory=set)  # addresses an allowed name resolved to
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def deny(self, target: str) -> None:
        with self._lock:
            self.denied.append(target)

    def allow_addresses(self, addresses: Iterable[str]) -> None:
        with self._lock:
            self.resolved.update(addresses)

    def is_resolved(self, host: str) -> bool:
        with self._lock:
            return host.lower() in self.resolved


def _is_loopback(host: str) -> bool:
    if host.lower() in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_allowed(host: str, log: EgressLog) -> bool:
    return _is_loopback(host) or host.lower() in log.allowed_hosts or log.is_resolved(host)


@contextmanager
def egress_guard(allowed_hosts: Iterable[str] = ()) -> Iterator[EgressLog]:
    """While active, only loopback and `allowed_hosts` (names or addresses) can be resolved or
    connected to. When an allowed NAME is resolved, the addresses it resolves to are allowed for
    connect() too (connect sees the address, not the name); every other address stays refused.
    Everything else raises `EgressDenied` and is recorded in the returned log."""
    log = EgressLog(allowed_hosts=frozenset(h.lower() for h in allowed_hosts))
    original_getaddrinfo = socket.getaddrinfo
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def guarded_getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else str(host)
        if host is not None and not _host_allowed(name, log):
            log.deny(f"resolve {name}")
            raise EgressDenied(f"egress denied: resolving {name}")
        result = original_getaddrinfo(host, *args, **kwargs)
        if host is not None and name.lower() in log.allowed_hosts:
            # connect() gets the resolved address, not the name: let those addresses through.
            log.allow_addresses(str(entry[4][0]).lower() for entry in result)
        return result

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
