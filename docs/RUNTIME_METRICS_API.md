# Runtime metrics API

Available in the Sparkrun 0.4.4 alpha development branch. Runtime metrics describe inference service activity;
host telemetry and occupancy remain available through `open_live_monitor`.

```python
from sparkrun import api

with api.open_runtime_metrics_target(workload_id, cluster="quad68", sctx=sctx) as target:
    for frame in target.watch(interval=2, cancel=cancel):
        if frame.sample is not None:
            consume(frame.sample.metrics, frame.rates)
        else:
            show_collection_state(frame.state, frame.sample_age)
```

`runtime_metrics` performs one reading and closes its target. Counter-derived
rates require repeated reads on one target; the first reading contains only
counters and gauges. `open_runtime_metrics_target` accepts a workload ID or a
recipe, plus the cluster/host/override targeting arguments used by the log API.
It uses recorded placement and executor settings, including the serving port.
Launches record the actual resolved port, including an implicit default or an
automatically assigned port, separately from the requested recipe overrides.
An unknown port is unsupported; collection does not guess port 8000. Recorded
placement/endpoint changes end the target with `metrics_target_changed`; reopen
it to resolve the replacement.

Targets are closeable context managers. Reads on one target cannot overlap.
`watch` yields immediately, then samples without catch-up bursts. Close the
iterator and target when finished. Cancellation closes active transport work
without stopping inference. `history()` returns up to 256 frames from the
last 120 seconds. Targets hold their own state; runtime singletons hold none.

## Measurements and freshness

`RuntimeMetric` declares a name, value, unit, counter/gauge kind, scope and
optional rank/host/labels. Counters are nonnegative integers, and all numeric
values are finite. Missing metrics are absent. A workload-scoped measurement
is already a service total; clients must not sum it across TP hosts.

`RuntimeMetricsFrame.state` is `ok`, `unsupported`, `unavailable`, `invalid`,
`stopped`, or `cancelled`. A failed reading has no current sample. It retains
the last-success timestamp and sample age so a frontend can label stale
information rather than display a false zero. Collection failure does not by
itself establish inference failure. Unsupported/stopped end a watch; transient
unavailable/invalid readings can recover. Cancellation ends iteration normally.

Core computes rates over a rolling window of roughly two seconds using
monotonic time. Source/process changes, counter decreases and long gaps reset
the baseline and increment `segment`. A new segment begins with unknown rates.
Equal counters in successive successful readings produce zero rates. Standalone
reads use a six-second gap limit; watches use three times their interval. Without
an established process generation, raw metrics remain available but derived
rates are suppressed. Charts should not connect separate segments or gaps.

## Runtime and executor extensions

Runtime plugins override `RuntimePlugin.runtime_metrics_spec(context)`:

```python
from sparkrun.plugins import RuntimeMetric, RuntimeMetricsSpec

def decode(payload):
    return (RuntimeMetric("generated_tokens_total", payload["generated_tokens"], "tokens", "counter"),)

def runtime_metrics_spec(self, context):
    return RuntimeMetricsSpec("/metrics?format=json", decode)
```

`context` contains the workload ID, runtime, ordered hosts, recorded port,
container/source name, executor name and bind host. A missing declaration means
unsupported. The decoder is pure and returns a tuple of validated metrics.
Use `RuntimeMetricRatio` declarations for ratios of counter deltas; zero
denominators produce an absent ratio. Ratio units must describe the quantity,
such as drafts/round rather than a percentage.

### Payload formats

`RuntimeMetricsSpec(format="json")` (the default) hands the decoder the parsed
JSON document. `format="prometheus"` reads the text exposition format: the host
reader returns the bytes unparsed and core parses them on the control machine
into a `PrometheusPayload` (rows of `PromSample(name, labels, value)`, with
`series()`, `first()`, `total()` and `type_of()` helpers). Non-finite rows are kept,
and `total()` returns `None` for a series containing one, so a decoder never
publishes a counter sum that silently lost an engine. A malformed line fails the
reading as `invalid`.

```python
from sparkrun.plugins import RuntimeMetric, RuntimeMetricsSpec, WellKnownMetrics

def decode(payload):
    generated = payload.total("engine:generation_tokens_total")
    if generated is None:
        return ()
    return (RuntimeMetric(WellKnownMetrics.GENERATED_TOKENS_TOTAL, int(generated), "tokens", "counter"),)

def runtime_metrics_spec(self, context):
    return RuntimeMetricsSpec("/metrics", decode, format="prometheus")
```

An endpoint that answers 404 (metrics not enabled) or 401/403 (protected by an
API key; the reader sends no credentials) ends the target as `unsupported`
with `metrics_endpoint_not_found` / `metrics_auth_required` rather than being
polled every interval.

### Well-known names and descriptors

Map engine series onto the shared names in `WellKnownMetrics` so every
frontend can present any runtime without knowing it: `active_requests`,
`pending_requests`, `requests_completed_total`, `requests_failed_total`,
`prefill_tokens_total`, `generated_tokens_total`, `kv_cache_used_fraction`
(0..1), `kv_total_pages` / `kv_free_pages` / `kv_cached_pages`,
`prefix_cache_hits_total` / `prefix_cache_queries_total`,
`draft_tokens_accepted_total` / `draft_tokens_proposed_total`, and
`first_response_median_seconds`. `WellKnownMetrics.PREFIX_CACHE_HIT_RATIO`
and `DRAFT_ACCEPTANCE_RATIO` are ready-made ratio declarations.

A runtime-specific quantity keeps its own dotted name and declares how it
should be shown:

```python
from sparkrun.plugins import MetricDescriptor, RuntimeMetricsSpec

def runtime_metrics_spec(self, context):
    return RuntimeMetricsSpec(
        "/metrics?format=json",
        decode,
        descriptors=(MetricDescriptor("example.engram_hit_fraction", "e-hit", "fraction", 65),),
    )
```

`label` is at most 8 characters; `format` is one of `number`, `count`, `rate`,
`fraction`, `seconds`, `bytes` (semantic, not a style); lower `priority`
shows first; `summary=False` keeps a metric out of compact views. Core
supplies descriptors for the well-known names (and their derived rates); a
spec's own descriptor for the same name wins. Every frame, including failed
ones, carries the effective `descriptors`. A metric without a descriptor is
still delivered and shown by name in detail views.

### Built-in runtimes

| Runtime | Endpoint | Enabled by |
|---------|----------|------------|
| vLLM (`vllm-distributed`, `vllm-ray`, `eugr-vllm`) | `/metrics` | always on |
| SGLang | `/metrics` | `--enable-metrics`; on by default for recipes without `command:` (`-o enable_metrics=false` to disable) |
| llama.cpp | `/metrics` | `--metrics`; on by default for recipes without `command:` (`-o metrics=false` to disable) |

A `command:` template is rendered as written, so it serves metrics only if it
includes the flag. TRT-LLM, Atlas and other runtimes declare no spec yet.

Executors can implement `open_runtime_metrics_reader(context, spec, *, cluster,
ssh_kwargs)`. A reader implements `read(timeout=..., cancel=...)` and `close()`;
it returns `RuntimeMetricsResponse` with JSON payload, opaque source identity,
process generation and UTC observation time. Exported contracts are available
from `sparkrun.plugins`, with `RUNTIME_METRICS_API_VERSION = 1`.

The bundled Linux Docker and local readers issue a bounded GET from the workload host through
its scoped transport. They support host endpoints, including loopback, and
Docker published ports. Provider executors must supply their own reader.
No Python/curl dependency is added to serving images. Requests disallow redirects,
cap responses at 4 MiB, and default to a five-second total read deadline.
Docker generation includes the tracked serving PID/start time, not just the
sleeping container supervisor. Identity is checked before and after acquisition.

## CLI and daemon

`sparkrun metrics WORKLOAD_ID --watch --cluster quad68` renders measurements;
`--json` emits one frame per line. One-shot reads show totals/gauges, while
watching provides rates after a second sample.

The read-scoped daemon operation `workloads.metrics` returns the same frame.
`GET /v1/streams/runtime-metrics?workload_id=...&cluster=quad68&interval=2`
streams an initial bounded history and subsequent frames over SSE. Equivalent
subscriptions share one sampler, and the final disconnect closes it. Slow
clients receive the latest frame without an unbounded pending queue.

Flare uses rank zero's aggregate metrics once per service. Its adapter preserves
accepted drafts/round and planned draft depth as separate ratios. Per-host GPU
telemetry and per-rank native logs remain independent sources of diagnostics.
