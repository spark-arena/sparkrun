"""Make-before-break gateway restarts behind the supervisor's relay (issue #342).

Real processes throughout: a fake gateway (a small HTTP server that answers
with the first line of its config) runs on a private port behind a real relay,
and restarts arrive through the restart_requested handshake that `proxy sync`
and auto-discover use from other processes.
"""

from __future__ import annotations

import os
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from sparkrun.plugins.litellm.engine import ProxyEngine
from sparkrun.proxy import _supervisor
from sparkrun.proxy._relay import free_loopback_port

FAKE_GATEWAY = textwrap.dedent(
    """\
    import http.server, pathlib, signal, sys, threading, time

    port, config, delay = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    text = pathlib.Path(config).read_text()
    if "reject" in text:
        sys.exit(3)
    tag = (text.strip().splitlines() or [""])[0].encode()
    print("fake gateway serving", tag.decode(), flush=True)
    time.sleep(delay)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path.startswith("/slow"):
                time.sleep(2)
            self.send_response(200)
            self.send_header("Content-Length", str(len(tag)))
            self.end_headers()
            self.wfile.write(tag)

        def log_message(self, *args):
            pass

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = False  # server_close() waits for in-flight requests, like uvicorn

    server = Server(("127.0.0.1", port), Handler)
    signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=server.shutdown).start())
    server.serve_forever()
    server.server_close()
    """
)


@pytest.fixture
def fake_gateway_script(tmp_path):
    path = tmp_path / "fake_gateway.py"
    path.write_text(FAKE_GATEWAY)
    return path


@pytest.fixture
def gateway_cls(fake_gateway_script, relay_handoff, loaded_litellm_plugin, monkeypatch):
    monkeypatch.setattr(_supervisor, "HANDOFF_POLL_INTERVAL", 0.05)

    class FakeGateway(ProxyEngine):
        delay = 0.0

        def _build_command(self, config_path=None, *, bind=None):
            port = bind[1] if bind else self.port
            return [sys.executable, str(fake_gateway_script), str(port), str(config_path or self.config_path), str(self.delay)]

        def _build_env(self):
            return dict(os.environ)

        def handoff_settings(self):
            return {"ready_timeout_s": 20, "drain_timeout_s": 20}

    return FakeGateway


class _Supervised:
    """A foreground supervisor on a thread, with a client view of its port."""

    def __init__(self, cls, state_dir: Path):
        self.port = free_loopback_port()
        self.engine = cls(host="127.0.0.1", port=self.port, master_key=None, state_dir=state_dir)
        self.peer = cls(host="127.0.0.1", port=self.port, master_key=None, state_dir=state_dir)
        self.rc: list[int] = []
        self.thread: threading.Thread | None = None

    def write_config(self, text: str) -> None:
        self.engine.state_dir.mkdir(parents=True, exist_ok=True)
        self.engine.config_path.write_text(text)

    def start(self) -> None:
        self.thread = threading.Thread(
            target=lambda: self.rc.append(self.engine.start(config_path=self.engine.config_path, foreground=True))
        )
        self.thread.start()
        assert _wait(lambda: self.peer.is_running() and self.get() is not None, 30), "gateway never served"

    def get(self, path: str = "/", timeout: float = 5.0) -> str | None:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d%s" % (self.port, path), timeout=timeout) as response:
                return response.read().decode()
        except (urllib.error.URLError, OSError):
            return None

    def request_restart(self, request: str = "r1", timeout: float = 30.0) -> dict:
        self.peer._mark_state(restart_requested=request)
        assert _wait(lambda: (self.peer.get_state() or {}).get("restart_completed") == request, timeout), "restart never completed"
        return self.peer.get_state()

    def stop(self) -> int:
        self.peer.stop()
        self.thread.join(timeout=30)
        assert not self.thread.is_alive(), "supervisor did not exit"
        return self.rc[0]


def _wait(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def supervised(gateway_cls, tmp_path):
    made = []

    def make(config="A\n", delay=0.0):
        gateway_cls.delay = delay
        sup = _Supervised(gateway_cls, tmp_path / "proxy")
        sup.write_config(config)
        made.append(sup)
        return sup

    yield make
    for sup in made:
        if sup.thread is not None and sup.thread.is_alive():
            sup.engine._close_relay()
            try:
                sup.peer.stop()
            except OSError:
                pass
            sup.thread.join(timeout=30)


def test_restart_never_refuses_a_connection(supervised):
    sup = supervised()
    sup.start()
    assert sup.get() == "A"
    old_pid = sup.peer.current_pid()

    failures, answers, done = [], [], threading.Event()

    def hammer():
        while not done.is_set():
            answer = sup.get(timeout=5)
            (answers if answer is not None else failures).append(answer)

    worker = threading.Thread(target=hammer)
    worker.start()
    try:
        sup.write_config("B\n")
        state = sup.request_restart()
        assert _wait(lambda: sup.get() == "B")
    finally:
        done.set()
        worker.join(timeout=10)

    assert failures == []
    assert state["restart_error"] is None
    assert state["pid"] != old_pid and state["handoff"] == "relay"
    assert set(answers) <= {"A", "B"}
    assert sup.stop() == 0


def test_in_flight_request_finishes_on_the_old_gateway(supervised):
    sup = supervised()
    sup.start()
    slow: list[str | None] = []
    request = threading.Thread(target=lambda: slow.append(sup.get("/slow", timeout=15)))
    request.start()
    time.sleep(0.3)  # the slow request is in flight on gateway A

    sup.write_config("B\n")
    sup.request_restart()
    assert sup.get() == "B"
    request.join(timeout=15)
    assert slow == ["A"]
    assert sup.stop() == 0


def test_rejected_config_keeps_the_old_gateway_serving(supervised):
    sup = supervised()
    sup.start()
    old_pid = sup.peer.current_pid()
    previous = {"model_list": [{"model_name": "served-before"}]}
    sup.peer._stash_previous_config(previous)
    sup.write_config("reject\n")

    state = sup.request_restart()

    assert "previous config" in state["restart_error"]
    assert state["pid"] == old_pid
    assert sup.get() == "A"  # never interrupted
    assert yaml.safe_load(sup.engine.config_path.read_text()) == previous
    assert sup.stop() == 0


def test_stop_during_handoff_wins(supervised, gateway_cls):
    sup = supervised()
    sup.start()
    gateway_cls.delay = 3.0  # the replacement is slow to come up
    sup.write_config("B\n")
    sup.peer._mark_state(restart_requested="r1")
    assert _wait(lambda: (sup.peer.get_state() or {}).get("restarting"), 10)

    assert sup.stop() == 0
    assert sup.peer.get_state() is None
    assert sup.get(timeout=1) is None


def test_supervisor_interrupt_closes_the_port(supervised):
    sup = supervised()
    sup.start()
    gateway_pid = sup.peer.current_pid()
    sup.engine._relay.close()  # the relay thread dies; the supervisor still holds it
    sup.thread.join(timeout=30)
    assert sup.rc == [1]
    assert sup.get(timeout=1) is None
    assert _wait(lambda: not _supervisor._alive(gateway_pid), 10)


def test_restart_mode_keeps_the_direct_spawn(gateway_cls, monkeypatch, tmp_path):
    monkeypatch.setenv(_supervisor.HANDOFF_ENV, "restart")
    engine = gateway_cls(host="127.0.0.1", port=free_loopback_port(), master_key=None, state_dir=tmp_path / "proxy")
    assert not engine.handoff_enabled()


def test_gateway_without_the_capability_never_uses_the_relay(relay_handoff):
    class InPlace(_supervisor.GatewaySupervisor):
        gateway_name = "in-place"

    assert not InPlace().handoff_enabled()


@pytest.mark.parametrize(
    "value,expected",
    [(None, True), ("relay", True), ("restart", False), ({"mode": "restart"}, False), ("bogus", True)],
)
def test_handoff_setting(value, expected, gateway_cls, monkeypatch, tmp_path):
    monkeypatch.delenv(_supervisor.HANDOFF_ENV)
    monkeypatch.setattr(gateway_cls, "handoff_settings", lambda self: _supervisor.normalize_handoff_settings(value))
    engine = gateway_cls(state_dir=tmp_path / "proxy")
    assert engine.handoff_enabled() is expected


def test_detached_supervisor_serves_restarts_and_stops(fake_gateway_script, relay_handoff, tmp_path, monkeypatch):
    """Background start: a detached supervisor owns the port across a restart from another process."""
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "relay_fixture_gateway.py").write_text(
        textwrap.dedent(
            f"""\
            import os, sys
            SPARKRUN_PLUGIN_API_VERSION = 1

            def register(v):
                from sparkrun.proxy.gateway import register_gateway
                register_gateway("relay-fixture", feature_flag="gateway.litellm", loader=loader)

            def loader():
                return FakeGateway

            from sparkrun.plugins.litellm.engine import ProxyEngine

            class FakeGateway(ProxyEngine):
                gateway_name = "relay-fixture"

                def _build_command(self, config_path=None, *, bind=None):
                    port = bind[1] if bind else self.port
                    return [sys.executable, {str(fake_gateway_script)!r}, str(port), str(config_path or self.config_path), "0"]

                def _build_env(self):
                    return dict(os.environ)

                def handoff_settings(self):
                    return {{"ready_timeout_s": 20, "drain_timeout_s": 20}}
            """
        )
    )
    cache = tmp_path / "cache"
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump({"features": {"core.external_plugins": True}, "plugins": {"paths": [str(plugin_dir)]}, "cache_dir": str(cache)})
    )
    monkeypatch.setenv("SPARKRUN_CACHE_DIR", str(cache))
    monkeypatch.delenv("SPARKRUN_NO_EXTERNAL_PLUGINS", raising=False)
    monkeypatch.syspath_prepend(str(plugin_dir))
    from relay_fixture_gateway import FakeGateway

    port = free_loopback_port()
    engine = FakeGateway(host="127.0.0.1", port=port, master_key=None, state_dir=cache / "proxy")
    engine.application_config_path = config
    engine.state_dir.mkdir(parents=True)
    engine.config_path.write_text("A\n")

    def get():
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=5) as response:
                return response.read().decode()
        except (urllib.error.URLError, OSError):
            return None

    assert engine.start_detached_supervisor(None) == 0, engine.log_path.read_text()
    supervisor_pid = engine.get_state()["controller"]["pid"]
    try:
        assert get() == "A"
        assert not list(engine.state_dir.glob("supervisor-start-*.json"))  # the spec holds the master key

        # A restart from this (different) process goes through the handshake.
        engine.config_path.write_text("B\n")
        assert engine._restart_proxy() is not None
        assert get() == "B"
        # Each gateway generation logs to a freshly rotated litellm.log (#343);
        # the supervisor keeps its own.
        assert list(engine.state_dir.glob("litellm.*.log"))
        assert engine.supervisor_log_path.exists()
    finally:
        engine.stop()
        assert _wait(lambda: not _supervisor._alive(supervisor_pid), 30), engine.log_path.read_text()
    assert get() is None


def test_request_arriving_mid_handoff_is_served(supervised, gateway_cls):
    """A second restart request during a slow handoff must not be erased."""
    sup = supervised()
    sup.start()
    gateway_cls.delay = 2.0
    sup.write_config("B\n")
    sup.peer._mark_state(restart_requested="first")
    assert _wait(lambda: (sup.peer.get_state() or {}).get("restarting"), 10)
    sup.write_config("C\n")
    sup.peer._mark_state(restart_requested="second")

    assert _wait(lambda: "second" in ((sup.peer.get_state() or {}).get("restart_results") or {}), 30)
    results = sup.peer.get_state()["restart_results"]
    assert results == {"first": None, "second": None}
    assert sup.get() == "C"
    assert sup.stop() == 0


def test_success_after_rejection_clears_the_rejection(supervised):
    sup = supervised()
    sup.start()
    sup.peer._stash_previous_config({"model_list": [{"model_name": "a"}]})
    sup.write_config("reject\n")
    assert sup.request_restart("bad")["restart_error"]
    assert sup.engine._rejected_config_path.exists()

    sup.write_config("C\n")
    assert sup.request_restart("good")["restart_error"] is None
    assert not sup.engine._rejected_config_path.exists()
    assert not sup.engine._previous_config_path.exists()
    assert sup.stop() == 0


def test_interrupt_mid_handoff_leaves_no_gateway(supervised, gateway_cls):
    """Ctrl-C / SIGTERM to the supervisor during a handoff stops the gateway being started too."""
    sup = supervised()
    sup.start()
    old_pid = sup.peer.current_pid()
    gateway_cls.delay = 5.0
    sup.write_config("B\n")
    sup.peer._mark_state(restart_requested="r1")
    assert _wait(lambda: sup.engine._starting is not None, 10)
    starting_pid = sup.engine._starting.pid

    import ctypes

    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(sup.thread.ident), ctypes.py_object(KeyboardInterrupt))
    sup.thread.join(timeout=30)
    assert not sup.thread.is_alive()
    assert _wait(lambda: not _supervisor._alive(starting_pid), 10)
    assert _wait(lambda: not _supervisor._alive(old_pid), 20)
    assert sup.get(timeout=1) is None


def test_requester_waits_for_a_whole_handoff(gateway_cls, tmp_path):
    engine = gateway_cls(state_dir=tmp_path / "proxy")
    assert engine._restart_request_timeout({"handoff": "relay"}) >= 20 * 2
    assert engine._restart_request_timeout({}) == _supervisor.RESTART_EXIT_TIMEOUT + 30
