"""Public metrics contract, real host acquisition, history and wire behavior."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import threading
import time

import pytest

from sparkrun import api
from sparkrun.core.runtime_metrics import (
    RuntimeMetric,
    RuntimeMetricRatio,
    RuntimeMetricsContext,
    RuntimeMetricsFrame,
    RuntimeMetricsHistory,
    RuntimeMetricsResponse,
    RuntimeMetricsSample,
    RuntimeMetricsSpec,
)


def sample(n=0, *, generation="process-1", **counters):
    metrics = [RuntimeMetric("generated_tokens_total", n, "tokens", "counter")]
    metrics.extend(RuntimeMetric(k, v, "count", "counter") for k, v in counters.items())
    return RuntimeMetricsSample("work", "test", "source", generation, 100.0, tuple(metrics))


def values(frame):
    return {m.name: m.value for m in frame.rates}


def test_rates_idle_resets_missing_readings_and_unknown_generation():
    h = RuntimeMetricsHistory()
    assert not h.observe(sample(100), 0, max_gap=6).rates
    assert values(h.observe(sample(140), 2, max_gap=6))["generated_tokens_per_second"] == 20
    assert values(h.observe(sample(140), 4, max_gap=6))["generated_tokens_per_second"] == 0
    assert not h.observe(sample(150, generation="replacement"), 6, max_gap=6).rates
    assert not h.observe(sample(1, generation="replacement"), 8, max_gap=6).rates
    assert not h.observe(sample(10, generation="replacement"), 20, max_gap=6).rates
    assert not h.observe(sample(20, generation=None), 22, max_gap=6).rates
    assert not h.observe(sample(30, generation=None), 24, max_gap=6).rates
    assert h.segment == 5


def test_ratio_units_and_zero_denominator():
    h = RuntimeMetricsHistory((RuntimeMetricRatio("test.drafts_per_round", "accepted_total", "rounds_total", "drafts/round"),))
    h.observe(sample(0, accepted_total=0, rounds_total=0), 0, max_gap=6)
    frame = h.observe(sample(10, accepted_total=12, rounds_total=4), 2, max_gap=6)
    assert values(frame)["test.drafts_per_round"] == 3
    assert "test.drafts_per_round" not in values(h.observe(sample(20, accepted_total=12, rounds_total=4), 4, max_gap=6))


def test_scoped_series_are_not_summed_and_missing_series_does_not_bridge_gap():
    h = RuntimeMetricsHistory()
    start = replace(
        sample(),
        metrics=(
            RuntimeMetric("tokens_total", 10, "tokens", "counter", "rank", 0),
            RuntimeMetric("tokens_total", 20, "tokens", "counter", "rank", 1),
        ),
    )
    h.observe(start, 0, max_gap=6)
    middle = replace(start, metrics=(replace(start.metrics[0], value=12),))
    frame = h.observe(middle, 1, max_gap=6)
    assert len(frame.rates) == 1 and frame.rates[0].rank == 0
    frame = h.observe(replace(start, metrics=tuple(replace(m, value=m.value + 4) for m in start.metrics)), 2, max_gap=6)
    assert len(frame.rates) == 1 and frame.rates[0].rank == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"value": True}, {"value": float("nan")}, {"kind": "counter", "value": 1.1}, {"scope": "rank"}, {"scope": "workload", "rank": 1}],
)
def test_invalid_measurements_are_rejected(kwargs):
    with pytest.raises(ValueError):
        RuntimeMetric(**({"name": "valid", "value": 1, "unit": "count"} | kwargs))


def test_duplicate_series_and_descriptor_changes_fail_without_updating_history():
    h = RuntimeMetricsHistory()
    h.observe(sample(), 0, max_gap=6)
    with pytest.raises(ValueError):
        h.observe(replace(sample(), metrics=sample().metrics * 2), 1, max_gap=6)
    with pytest.raises(ValueError):
        h.observe(replace(sample(), metrics=(RuntimeMetric("generated_tokens_total", 1, "bytes", "counter"),)), 1, max_gap=6)
    assert len(h.points) == 1


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        mode = "ok"
        calls = 0

        def log_message(self, *args):
            pass

        def do_GET(self):
            Handler.calls += 1
            if Handler.mode == "slow":
                time.sleep(0.4)
            self.send_response(302 if Handler.mode == "redirect" else 200)
            if Handler.mode == "redirect":
                self.send_header("Location", "/redirected")
            self.end_headers()
            raw = b"bad" if Handler.mode == "invalid" else b"x" * (4 * 1024 * 1024 + 1) if Handler.mode == "large" else b'{"tokens":7}'
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield http.server_port, Handler
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


def test_real_host_reader_and_local_process_identity(server, tmp_path, monkeypatch):
    from sparkrun.orchestration.runtime_metrics import HostRuntimeMetricsReader
    from sparkrun.transports.session import SshHostSession
    from sparkrun.core.application_profile import get_application_profile
    from sparkrun.core.runtime_metrics import RuntimeMetricsReadError

    pid = tmp_path / "serve.pid"
    pid.write_text(str(os.getpid()))
    pid.with_name(pid.name + ".owner").write_text(get_application_profile().id)
    # Exercise the production local host-session subprocess, not a fake HTTP decoder.
    monkeypatch.setattr("sparkrun.transports.open_cluster_host_session", lambda *a, **k: SshHostSession())
    context = RuntimeMetricsContext("work", "test", ("localhost",), server[0], "serve", "local")
    spec = RuntimeMetricsSpec("/metrics?format=json", lambda p: (RuntimeMetric("tokens_total", p["tokens"], "tokens", "counter"),))
    reader = HostRuntimeMetricsReader(context, spec, kind="local", cluster=None, ssh_kwargs={}, pid_file=str(pid))
    with api.RuntimeMetricsTarget(context, spec, reader) as target:
        first = target.read()
        assert first.state == "ok" and first.sample.generation and first.sample.metrics[0].value == 7
        assert values(target.read())["tokens_per_second"] == 0
        for mode, state in [("invalid", "invalid"), ("redirect", "unavailable"), ("large", "invalid")]:
            server[1].mode = mode
            assert target.read().state == state
        server[1].mode = "slow"
        assert target.read(timeout=0.1).state == "unavailable"
        server[1].mode = "ok"
        assert target.read().state == "ok"
        pid.unlink()
        assert target.read().state == "stopped"
    with pytest.raises(RuntimeMetricsReadError):
        reader.read(timeout=1, cancel=threading.Event())


def test_reader_cancellation_and_target_concurrency():
    started, cancel = threading.Event(), threading.Event()

    class Reader:
        closed = False

        def read(self, **kwargs):
            started.set()
            kwargs["cancel"].wait(2)
            return RuntimeMetricsResponse({}, "source", "process", time.time())

        def close(self):
            self.closed = True

    reader = Reader()
    context = RuntimeMetricsContext("work", "test", ("localhost",), 80, "serve", "test")
    target = api.RuntimeMetricsTarget(context, RuntimeMetricsSpec("/metrics", lambda p: ()), reader)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(target.read, cancel=cancel)
        assert started.wait(1)
        with pytest.raises(RuntimeError, match="overlap"):
            target.read()
        cancel.set()
        assert pending.result().state == "cancelled"
    target.close()
    assert reader.closed


def test_wire_and_public_imports_are_console_free():
    from sparkrun.api._wire import to_wire, validate
    from sparkrun.api._wire_schemas import RUNTIME_METRICS_FRAME_SCHEMA

    frame = RuntimeMetricsFrame("ok", sample(2**63 + 1))
    wire = to_wire(frame)
    validate(wire, RUNTIME_METRICS_FRAME_SCHEMA)
    assert json.loads(json.dumps(wire))["sample"]["metrics"][0]["value"] == 2**63 + 1
    subprocess.run(
        [
            __import__("sys").executable,
            "-c",
            "import sys; from sparkrun.api import runtime_metrics; "
            "from sparkrun.plugins import RuntimeMetricsSpec; assert 'click' not in sys.modules",
        ],
        check=True,
    )


def test_history_is_bounded():
    h = RuntimeMetricsHistory()
    for n in range(1000):
        h.observe(sample(n), n, max_gap=6)
    assert len(h.points) == 121


def test_changed_placement_ends_target_without_reading_previous_endpoint():
    from unittest.mock import Mock

    reader = Mock()
    context = RuntimeMetricsContext("work", "test", ("head", "peer"), 8738, "serve", "test")
    with api.RuntimeMetricsTarget(context, RuntimeMetricsSpec("/metrics", lambda p: ()), reader, placement_check=lambda: False) as target:
        frame = target.read()
        assert frame.state == "stopped" and frame.error_code == "metrics_target_changed"
        reader.read.assert_not_called()
