"""TcpRelay: the supervisor-owned listener behind make-before-break restarts (issue #342)."""

from __future__ import annotations

import socket
import threading
import time

import pytest

from sparkrun.proxy._relay import TcpRelay, free_loopback_port


class _Backend:
    """A loopback server answering each connection with its tag, then echoing."""

    def __init__(self, tag: bytes):
        self.tag = tag
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.accepted = 0
        self._stop = False
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def addr(self) -> tuple[str, int]:
        return ("127.0.0.1", self.port)

    def _serve(self):
        self.sock.settimeout(0.1)
        while not self._stop:
            try:
                conn, _ = self.sock.accept()
            except (TimeoutError, OSError):
                continue
            self.accepted += 1
            threading.Thread(target=self._echo, args=(conn,), daemon=True).start()

    def _echo(self, conn):
        with conn:
            conn.sendall(self.tag)
            while True:
                try:
                    data = conn.recv(4096)
                except OSError:
                    return
                if not data:
                    return
                conn.sendall(data)

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
        self.sock.close()


@pytest.fixture
def backends():
    made = []

    def make(tag):
        backend = _Backend(tag)
        made.append(backend)
        return backend

    yield make
    for backend in made:
        backend.close()


@pytest.fixture
def relay():
    instance = TcpRelay("127.0.0.1", 0)
    yield instance
    instance.close()


def _connect(relay: TcpRelay) -> socket.socket:
    conn = socket.create_connection(("127.0.0.1", relay.port), timeout=5)
    conn.settimeout(5)
    return conn


def _wait(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_forwards_both_directions(relay, backends):
    a = backends(b"A")
    relay.start(a.addr)
    with _connect(relay) as conn:
        assert conn.recv(1) == b"A"
        conn.sendall(b"ping")
        assert conn.recv(4) == b"ping"


def test_switch_routes_new_connections_and_keeps_open_ones(relay, backends):
    """The overlap rule: in-flight work finishes on the old gateway."""
    a, b = backends(b"A"), backends(b"B")
    relay.start(a.addr)
    old = _connect(relay)
    assert old.recv(1) == b"A"
    assert _wait(lambda: relay.connections(a.addr) == 1)

    relay.switch(b.addr)
    with _connect(relay) as new:
        assert new.recv(1) == b"B"
    # The connection opened before the switch still reaches the old backend.
    old.sendall(b"still-a")
    assert old.recv(7) == b"still-a"
    old.close()
    assert _wait(lambda: relay.connections(a.addr) == 0)


def test_unreachable_backend_closes_the_client(relay):
    relay.start(("127.0.0.1", free_loopback_port()))
    with _connect(relay) as conn:
        assert conn.recv(1) == b""


def test_bind_fails_fast_when_port_in_use():
    holder = socket.create_server(("127.0.0.1", 0))
    try:
        relay = TcpRelay("127.0.0.1", holder.getsockname()[1])
        with pytest.raises(OSError):
            relay.bind()
    finally:
        holder.close()


def test_close_stops_accepting(backends):
    a = backends(b"A")
    relay = TcpRelay("127.0.0.1", 0)
    relay.start(a.addr)
    port = relay.port
    relay.close()
    assert not relay.alive
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1)


@pytest.mark.skipif(not socket.has_ipv6, reason="no IPv6")
@pytest.mark.parametrize("host", ["::", "::1"])
def test_binds_ipv6_hosts(host, backends):
    """A v6 bind worked when the gateway bound the port itself and must keep working."""
    a = backends(b"A")
    relay = TcpRelay(host, 0)
    try:
        relay.start(a.addr)
        with socket.create_connection(("::1", relay.port), timeout=5) as conn:
            assert conn.recv(1) == b"A"
    finally:
        relay.close()


def test_resets_reach_the_other_side(relay):
    """A client that resets mid-request must not leave the gateway connection open."""
    import struct

    upstream = socket.create_server(("127.0.0.1", 0))
    upstream.settimeout(5)
    relay.start(("127.0.0.1", upstream.getsockname()[1]))
    client = _connect(relay)
    server_side, _ = upstream.accept()
    server_side.settimeout(5)
    client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    client.close()  # RST
    try:
        assert server_side.recv(1) == b""  # the relay closed its side too
    except ConnectionResetError:
        pass
    finally:
        server_side.close()
        upstream.close()
