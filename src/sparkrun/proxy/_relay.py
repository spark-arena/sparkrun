"""TCP relay that lets a gateway be replaced without closing its port.

A gateway that can only apply a change by restarting (LiteLLM) used to be
stopped before its replacement could bind, so the public port refused
connections for the whole cold start (issue #342).  The supervisor instead
owns the public listener through a :class:`TcpRelay` and runs each gateway on
a private loopback port behind it.  A replacement is started beside the old
gateway, checked on its own port, and only then swapped in; connections the
old gateway is already serving finish there.

The relay is byte-level on purpose: no HTTP parsing, no authentication, no
view of the master key.  Whatever the gateway enforces still applies, and the
relay works for any protocol a gateway speaks.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import threading

logger = logging.getLogger(__name__)

#: Read size for each direction of a relayed connection.
_CHUNK = 64 * 1024

Backend = tuple[str, int]


class TcpRelay:
    """Accept on a public address and forward each connection to the current backend.

    :meth:`bind` claims the listener synchronously, so a port already in use
    fails the caller's start rather than a background thread.  :meth:`start`
    serves it on a dedicated event-loop thread.  :meth:`switch` changes where
    *new* connections go; a connection keeps the backend it was opened to.
    """

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._backend: Backend | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task] = set()
        self._counts: dict[Backend, int] = {}
        self._counts_lock = threading.Lock()
        self._ready = threading.Event()
        self._failure: BaseException | None = None

    # -- Lifecycle -----------------------------------------------------------

    def bind(self) -> None:
        """Claim the public listener.

        Raises:
            OSError: The address is unavailable (typically already in use).
        """
        # create_server sets SO_REUSEADDR on POSIX (so a restart is not refused
        # by connections in TIME_WAIT) and never SO_REUSEPORT, which would let a
        # second listener share the port silently.  It binds IPv4 unless told
        # the family, so resolve it: "::" or a v6-only name must keep working,
        # as it did when the gateway bound the port itself.
        family, address = _listen_address(self.host, self.port)
        dualstack = family == socket.AF_INET6 and address[0] in ("::", "") and socket.has_dualstack_ipv6()
        self._sock = socket.create_server(address, family=family, backlog=512, dualstack_ipv6=dualstack)
        if self.port == 0:
            self.port = self._sock.getsockname()[1]

    def start(self, backend: Backend) -> None:
        """Serve the bound listener, forwarding to *backend*.

        Raises:
            RuntimeError: The relay thread failed to start serving.
        """
        if self._sock is None:
            self.bind()
        self._backend = backend
        self._thread = threading.Thread(target=self._run, name="sparkrun-gateway-relay", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=10)
        if self._failure is not None or not self._ready.is_set():
            raise RuntimeError("Gateway relay failed to start") from self._failure

    def switch(self, backend: Backend) -> None:
        """Send new connections to *backend*; existing ones are left where they are."""
        self._backend = backend
        logger.info("Relay now forwards new connections to %s:%d", *backend)

    @property
    def backend(self) -> Backend | None:
        return self._backend

    def connections(self, backend: Backend) -> int:
        """Connections currently open to *backend*."""
        with self._counts_lock:
            return self._counts.get(backend, 0)

    @property
    def alive(self) -> bool:
        """Whether the relay thread is still serving."""
        return self._thread is not None and self._thread.is_alive() and self._failure is None

    def close(self, timeout: float = 5.0) -> None:
        """Stop accepting, drop open connections, and stop the relay thread."""
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self._shutdown(), loop).result(timeout=timeout)
            except Exception:
                logger.warning("Gateway relay did not shut down cleanly", exc_info=True)
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    # -- Event loop ----------------------------------------------------------

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            self._server = loop.run_until_complete(asyncio.start_server(self._handle, sock=self._sock))
        except BaseException as exc:
            self._failure = exc
            self._ready.set()
            loop.close()
            return
        self._ready.set()
        try:
            loop.run_forever()
        except BaseException as exc:
            self._failure = exc
            logger.error("Gateway relay stopped unexpectedly", exc_info=True)
        finally:
            loop.close()

    async def _shutdown(self) -> None:
        if self._server is not None:
            self._server.close()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _handle(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        backend = self._backend
        try:
            if backend is None:
                return
            try:
                upstream_reader, upstream_writer = await asyncio.open_connection(*backend)
            except OSError as exc:
                logger.warning("Relay could not reach gateway at %s:%d: %s", backend[0], backend[1], exc)
                return
            self._count(backend, 1)
            try:
                await _splice(client_reader, client_writer, upstream_reader, upstream_writer)
            finally:
                self._count(backend, -1)
                _close(upstream_writer)
        finally:
            _close(client_writer)
            if task is not None:
                self._tasks.discard(task)

    def _count(self, backend: Backend, delta: int) -> None:
        with self._counts_lock:
            value = self._counts.get(backend, 0) + delta
            if value:
                self._counts[backend] = value
            else:
                self._counts.pop(backend, None)


async def _splice(client_reader, client_writer, upstream_reader, upstream_writer) -> None:
    """Copy both directions until both end; an error in either ends both.

    A clean EOF only half-closes, so a client that finishes sending still gets
    its response.  A reset or error must reach the other side: a gateway that
    never learns its client is gone keeps generating for nobody, and during a
    handoff keeps the old gateway draining until its timeout.
    """
    directions = {
        asyncio.ensure_future(_pipe(client_reader, upstream_writer)),
        asyncio.ensure_future(_pipe(upstream_reader, client_writer)),
    }
    done, pending = await asyncio.wait(directions, return_when=asyncio.FIRST_EXCEPTION)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    for task in done:
        if not task.cancelled() and task.exception() is not None:
            logger.debug("Relayed connection ended: %s", task.exception())


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy *reader* to *writer* until EOF, then half-close the writer.

    Raises on a reset or I/O error so :func:`_splice` can end the other side.
    """
    while True:
        data = await reader.read(_CHUNK)
        if not data:
            break
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


def _close(writer: asyncio.StreamWriter) -> None:
    try:
        writer.close()
    except (ConnectionError, OSError) as exc:
        logger.debug("Closing relayed connection: %s", exc)


def _listen_address(host: str, port: int) -> tuple[int, tuple]:
    """The address family and bind address for *host*, as a gateway would bind it."""
    if not host:
        return socket.AF_INET, ("", port)
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    family, _, _, _, sockaddr = infos[0]
    return family, sockaddr[:2]


def free_loopback_port() -> int:
    """A loopback port that was free a moment ago.

    Racy by nature (another process may take it before the gateway binds),
    which is why a gateway that exits during startup is retried on a new port.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


__all__ = ["Backend", "TcpRelay", "free_loopback_port"]
