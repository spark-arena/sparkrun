"""Prometheus payloads, built-in runtime metric specs, and display descriptors."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
import os
from pathlib import Path
import threading

import pytest

from sparkrun import api
from sparkrun.core.prometheus_text import parse_prometheus_text
from sparkrun.core.runtime_metrics import (
    DEFAULT_METRIC_DESCRIPTORS,
    MetricDescriptor,
    RuntimeMetric,
    RuntimeMetricsContext,
    RuntimeMetricsResponse,
    RuntimeMetricsSpec,
    WellKnownMetrics as M,
    effective_descriptors,
)

FIXTURES = Path(__file__).parent / "fixtures" / "prometheus"
CONTEXT = RuntimeMetricsContext("work", "test", ("localhost",), 8000, "serve", "test")


def _fixture(name):
    return (FIXTURES / name).read_text()


def _by_name(metrics):
    return {m.name: m for m in metrics}


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def test_parser_reads_labels_escapes_types_and_drops_non_finite():
    payload = parse_prometheus_text(
        "# HELP x A help line with {braces}\n"
        "# TYPE x counter\n"
        'x{a="1",b="q\\"uote\\\\ and\\nnewline"} 3.5 1700000000000\n'
        "y 2\n"
        "z NaN\n"
        "w +Inf\n"
        'h_bucket{le="+Inf"} 7 # {trace_id="abc"} 1.0\n'
        "# EOF\n"
    )
    assert [s.name for s in payload.samples] == ["x", "y", "z", "w", "h_bucket"]
    assert payload.total("z") is None and payload.total("y") == 2
    x = payload.first("x")
    assert x.value == 3.5 and x.label("a") == "1" and x.label("b") == 'q"uote\\ and\nnewline'
    assert payload.first("h_bucket").label("le") == "+Inf"
    assert payload.type_of("x") == "counter"
    assert payload.first("missing", "y").value == 2
    assert payload.total("missing") is None


@pytest.mark.parametrize("text", ['x{a="1" 2\n', "x\n", "1bad 2\n", "x{a=1} 2\n", "x abc\n"])
def test_parser_rejects_malformed_lines(text):
    with pytest.raises(ValueError):
        parse_prometheus_text(text)


def test_parser_requires_text():
    with pytest.raises(TypeError):
        parse_prometheus_text(b"x 1")


# ---------------------------------------------------------------------------
# Built-in runtime specs
# ---------------------------------------------------------------------------


def _runtime(name):
    from sparkrun.core.bootstrap import get_runtime

    return get_runtime(name)


def _decode(runtime_name, fixture):
    spec = _runtime(runtime_name).runtime_metrics_spec(CONTEXT)
    assert spec is not None and spec.format == "prometheus" and spec.path == "/metrics"
    return spec, _by_name(spec.decode(parse_prometheus_text(_fixture(fixture))))


@pytest.mark.parametrize("runtime_name", ["vllm-distributed", "vllm-ray", "eugr-vllm"])
def test_vllm_v1_maps_onto_well_known_names(v, runtime_name):
    spec, metrics = _decode(runtime_name, "vllm_v1.txt")
    assert metrics[M.ACTIVE_REQUESTS].value == 3.0
    assert metrics[M.PENDING_REQUESTS].value == 1.0
    assert metrics[M.KV_CACHE_USED_FRACTION].value == 0.25
    assert metrics[M.PREFILL_TOKENS_TOTAL].value == 52000 and metrics[M.PREFILL_TOKENS_TOTAL].kind == "counter"
    assert metrics[M.GENERATED_TOKENS_TOTAL].value == 8100
    # Summed across finished_reason labels.
    assert metrics[M.REQUESTS_COMPLETED_TOTAL].value == 42
    assert metrics[M.PREFIX_CACHE_HITS_TOTAL].value == 1000
    assert metrics[M.DRAFT_TOKENS_ACCEPTED_TOTAL].value == 210
    # Histograms and process metrics are not published.
    assert all(not name.startswith(("python_", "vllm:")) for name in metrics)
    assert {r.name for r in spec.ratios} == {"prefix_cache_hit_ratio", "draft_acceptance_ratio"}


def test_vllm_v0_spellings_still_resolve(v):
    _spec, metrics = _decode("vllm-distributed", "vllm_v0.txt")
    assert metrics[M.KV_CACHE_USED_FRACTION].value == 0.5
    assert metrics[M.PREFIX_CACHE_QUERIES_TOTAL].value == 20
    # A series the engine does not emit is absent, never zero.
    assert M.DRAFT_TOKENS_ACCEPTED_TOTAL not in metrics
    assert metrics["vllm.gpu_prefix_cache_hit_rate"].value == 0.4


def test_vllm_data_parallel_rows_add_counts_and_average_fractions(v):
    _spec, metrics = _decode("vllm-distributed", "vllm_dp2.txt")
    assert metrics[M.ACTIVE_REQUESTS].value == 8.0
    assert metrics[M.GENERATED_TOKENS_TOTAL].value == 250
    assert metrics[M.KV_CACHE_USED_FRACTION].value == pytest.approx(0.3)


def test_sglang_maps_and_describes_its_own_gauges(v):
    spec, metrics = _decode("sglang", "sglang.txt")
    assert metrics[M.ACTIVE_REQUESTS].value == 4.0
    assert metrics[M.PENDING_REQUESTS].value == 2.0
    assert metrics[M.KV_CACHE_USED_FRACTION].value == 0.12
    assert metrics[M.REQUESTS_COMPLETED_TOTAL].value == 17
    assert metrics["sglang.cache_hit_rate"].value == 0.75
    described = {d.name: d for d in spec.descriptors}
    assert described["sglang.cache_hit_rate"].format == "fraction"


def test_llama_cpp_maps_onto_well_known_names(v):
    _spec, metrics = _decode("llama-cpp", "llama_cpp.txt")
    assert metrics[M.PREFILL_TOKENS_TOTAL].value == 1234
    assert metrics[M.GENERATED_TOKENS_TOTAL].value == 456
    assert metrics[M.ACTIVE_REQUESTS].value == 1
    assert M.KV_CACHE_USED_FRACTION not in metrics


def test_runtimes_without_a_verified_endpoint_declare_nothing(v):
    for name in ("trtllm", "atlas"):
        assert _runtime(name).runtime_metrics_spec(CONTEXT) is None


def _recipe(runtime, model, **defaults):
    from sparkrun.core.recipe import Recipe

    return Recipe({"model": model, "runtime": runtime, "container": "img", "defaults": {"port": 8000, **defaults}})


def test_structured_sglang_serves_metrics_unless_turned_off(v):
    runtime = _runtime("sglang")
    recipe = _recipe("sglang", "Qwen/Qwen3-1.7B")
    assert runtime.generate_command(recipe, {}, False).endswith("--enable-metrics")
    assert "--enable-metrics" not in runtime.generate_command(recipe, {"enable_metrics": False}, False)
    assert "--enable-metrics" not in runtime.generate_command(_recipe("sglang", "Qwen/Qwen3-1.7B", enable_metrics=False), {}, False)


def test_sglang_template_is_rendered_as_written(v):
    from sparkrun.core.recipe import Recipe

    recipe = Recipe({"model": "m", "runtime": "sglang", "container": "img", "command": "sglang serve --model-path {model} --port 8000"})
    assert "--enable-metrics" not in _runtime("sglang").generate_command(recipe, {}, False)


def test_structured_llama_cpp_serves_metrics_unless_turned_off(v):
    runtime = _runtime("llama-cpp")
    recipe = _recipe("llama-cpp", "Qwen/Qwen3-1.7B-GGUF:Q4_K_M")
    assert "--metrics" in runtime.generate_command(recipe, {}, False).split()
    assert "--metrics" not in runtime.generate_command(recipe, {"metrics": False}, False).split()


def test_metrics_flags_are_known_config_keys(v):
    assert "enable_metrics" in _runtime("sglang").known_config_keys()
    assert "metrics" in _runtime("llama-cpp").known_config_keys()


# ---------------------------------------------------------------------------
# Descriptors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"label": ""},
        {"label": "much-too-long"},
        {"format": "percent"},
        {"priority": -1},
        {"priority": True},
        {"summary": "yes"},
        {"name": "Bad Name"},
    ],
)
def test_invalid_descriptors_are_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        MetricDescriptor(**({"name": "valid", "label": "ok"} | kwargs))


def test_spec_rejects_unknown_format_and_duplicate_descriptors():
    with pytest.raises(ValueError):
        RuntimeMetricsSpec("/metrics", lambda p: (), format="xml")
    with pytest.raises(ValueError):
        RuntimeMetricsSpec("/metrics", lambda p: (), descriptors=(MetricDescriptor("a", "a"), MetricDescriptor("a", "b")))


def test_spec_descriptors_override_defaults_and_order_by_priority():
    mine = MetricDescriptor(M.ACTIVE_REQUESTS, "running", "count", 500)
    extra = MetricDescriptor("example.widgets", "wdg", "count", 1)
    merged = effective_descriptors(RuntimeMetricsSpec("/m", lambda p: (), descriptors=(mine, extra)))
    names = [d.name for d in merged]
    assert names[0] == "example.widgets"
    assert {d.name: d for d in merged}[M.ACTIVE_REQUESTS].label == "running"
    assert len(merged) == len(DEFAULT_METRIC_DESCRIPTORS) + 1
    assert [d.priority for d in merged] == sorted(d.priority for d in merged)


class _Reader:
    def __init__(self, payload):
        self.payload = payload

    def read(self, **kwargs):
        return RuntimeMetricsResponse(self.payload, "source", "process", 100.0)

    def close(self):
        pass


def test_frames_carry_descriptors_on_success_and_failure():
    spec = RuntimeMetricsSpec("/m", lambda p: (), descriptors=(MetricDescriptor("example.widgets", "wdg"),))
    with api.RuntimeMetricsTarget(CONTEXT, spec, _Reader({})) as target:
        ok = target.read()
        assert ok.state == "ok" and "example.widgets" in {d.name for d in ok.descriptors}
    with api.RuntimeMetricsTarget(CONTEXT, None, None) as target:
        failed = target.read()
        assert failed.state == "unsupported" and failed.descriptors == effective_descriptors(None)


def test_prometheus_target_parses_control_side_and_rejects_non_text():
    seen = []

    def decode(payload):
        seen.append(type(payload).__name__)
        return (RuntimeMetric(M.GENERATED_TOKENS_TOTAL, int(payload.total("gen_total")), "tokens", "counter"),)

    spec = RuntimeMetricsSpec("/metrics", decode, format="prometheus")
    with api.RuntimeMetricsTarget(CONTEXT, spec, _Reader("gen_total 5\n")) as target:
        assert target.read().sample.metrics[0].value == 5
    assert seen == ["PrometheusPayload"]
    with api.RuntimeMetricsTarget(CONTEXT, spec, _Reader({"not": "text"})) as target:
        assert target.read().state == "invalid"
    with api.RuntimeMetricsTarget(CONTEXT, spec, _Reader("x{broken 1\n")) as target:
        assert target.read().state == "invalid"


def test_descriptors_reach_the_wire():
    from sparkrun.api._wire import to_wire, validate
    from sparkrun.api._wire_schemas import RUNTIME_METRICS_FRAME_SCHEMA

    with api.RuntimeMetricsTarget(CONTEXT, RuntimeMetricsSpec("/m", lambda p: ()), _Reader({})) as target:
        wire = to_wire(target.read())
    validate(wire, RUNTIME_METRICS_FRAME_SCHEMA)
    assert {"name": "active_requests", "label": "jobs", "format": "count", "priority": 10, "summary": True} in wire["descriptors"]


# ---------------------------------------------------------------------------
# Host reader: text payloads and terminal HTTP answers
# ---------------------------------------------------------------------------


@pytest.fixture
def text_server():
    class Handler(BaseHTTPRequestHandler):
        status = 200
        body = b"gen_total 9\n"
        accept = None

        def log_message(self, *args):
            pass

        def do_GET(self):
            Handler.accept = self.headers.get("Accept")
            self.send_response(Handler.status)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(Handler.body)

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield http.server_port, Handler
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


def test_host_reader_returns_prometheus_text_and_stops_on_404_and_401(text_server, tmp_path, monkeypatch):
    from sparkrun.core.application_profile import get_application_profile
    from sparkrun.orchestration.runtime_metrics import HostRuntimeMetricsReader
    from sparkrun.transports.session import SshHostSession

    port, handler = text_server
    pid = tmp_path / "serve.pid"
    pid.write_text(str(os.getpid()))
    pid.with_name(pid.name + ".owner").write_text(get_application_profile().id)
    monkeypatch.setattr("sparkrun.transports.open_cluster_host_session", lambda *a, **k: SshHostSession())
    context = RuntimeMetricsContext("work", "test", ("localhost",), port, "serve", "local")
    spec = RuntimeMetricsSpec(
        "/metrics",
        lambda p: (RuntimeMetric("gen_total", int(p.total("gen_total")), "tokens", "counter"),),
        format="prometheus",
    )
    reader = HostRuntimeMetricsReader(context, spec, kind="local", cluster=None, ssh_kwargs={}, pid_file=str(pid))
    with api.RuntimeMetricsTarget(context, spec, reader) as target:
        frame = target.read()
        assert frame.state == "ok" and frame.sample.metrics[0].value == 9
        assert handler.accept.startswith("text/plain")
        handler.status = 404
        frame = target.read()
        assert (frame.state, frame.error_code) == ("unsupported", "metrics_endpoint_not_found")
        handler.status = 401
        frame = target.read()
        assert (frame.state, frame.error_code) == ("unsupported", "metrics_auth_required")
        handler.status, handler.body = 200, b"\xff\xfe not utf-8"
        assert target.read().state == "invalid"


def test_non_finite_rows_make_the_series_absent_not_a_smaller_sum():
    from sparkrun.runtimes._prometheus_metrics import SeriesMapping, decode_series

    payload = parse_prometheus_text('gen{engine="0"} 100\ngen{engine="1"} NaN\nok 3\n')
    assert payload.total("gen") is None
    table = (SeriesMapping("generated_tokens_total", "tokens", "counter", ("gen",)), SeriesMapping("ok_total", "x", "counter", ("ok",)))
    assert [m.name for m in decode_series(payload, table)] == ["ok_total"]
    assert not any(math.isnan(m.value) for m in decode_series(payload, table))


def test_whitespace_before_labels_is_tolerated():
    payload = parse_prometheus_text('a {x="1"} 1\nb\t  {y="2"} 2\n')
    assert payload.first("a").label("x") == "1" and payload.first("b").value == 2
