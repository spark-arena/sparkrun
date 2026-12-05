"""Framework-free runtime metric contracts and bounded counter histories."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import re
from typing import Callable, Protocol
from urllib.parse import urlsplit

RUNTIME_METRICS_API_VERSION = 1


@dataclass(frozen=True)
class RuntimeMetric:
    name: str
    value: int | float
    unit: str
    kind: str = "gauge"
    scope: str = "workload"
    rank: int | None = None
    host: str | None = None
    labels: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9_.]{0,127}", self.name) or not isinstance(self.unit, str) or not 0 < len(self.unit) <= 64:
            raise ValueError("Invalid metric name or unit")
        if self.kind not in {"counter", "gauge"} or self.scope not in {"workload", "rank", "host"}:
            raise ValueError("Invalid metric kind or scope")
        if type(self.value) not in (int, float) or (type(self.value) is float and not math.isfinite(self.value)):
            raise ValueError("Metric values must be finite numbers")
        if self.kind == "counter" and (type(self.value) is not int or self.value < 0):
            raise ValueError("Counters must be nonnegative integers")
        if self.rank is not None and (type(self.rank) is not int or self.rank < 0):
            raise ValueError("Invalid metric rank")
        if self.scope == "workload" and (self.rank is not None or self.host is not None):
            raise ValueError("Workload totals cannot be attributed to one rank or host")
        if self.scope == "rank" and self.rank is None or self.scope == "host" and not self.host:
            raise ValueError("Scoped metrics require an identity")
        if self.host is not None and (not isinstance(self.host, str) or len(self.host) > 512):
            raise ValueError("Invalid metric host")
        if not isinstance(self.labels, tuple) or len(self.labels) > 16:
            raise ValueError("Metric labels must be a bounded tuple")
        for pair in self.labels:
            if not isinstance(pair, tuple) or len(pair) != 2 or any(not isinstance(v, str) or len(v) > 256 for v in pair):
                raise ValueError("Metric labels must be text pairs")
        if len({k for k, _ in self.labels}) != len(self.labels):
            raise ValueError("Duplicate metric label")
        object.__setattr__(self, "labels", tuple(sorted(self.labels)))

    @property
    def key(self):
        return self.name, self.scope, self.rank, self.host, self.labels


@dataclass(frozen=True)
class RuntimeMetricRatio:
    name: str
    numerator: str
    denominator: str
    unit: str


@dataclass(frozen=True)
class RuntimeMetricsSpec:
    path: str
    decode: Callable[[object], tuple[RuntimeMetric, ...]] = field(repr=False, compare=False)
    ratios: tuple[RuntimeMetricRatio, ...] = ()

    def __post_init__(self):
        parsed = urlsplit(self.path)
        if not self.path.startswith("/") or self.path.startswith("//") or parsed.scheme or parsed.netloc or parsed.fragment:
            raise ValueError("Metrics path must be relative to the serving endpoint")
        if len(self.path) > 2048 or any(ord(c) < 32 for c in self.path) or not callable(self.decode):
            raise ValueError("Invalid metrics specification")
        if not isinstance(self.ratios, tuple) or len(self.ratios) > 32:
            raise ValueError("Invalid metric ratios")
        for ratio in self.ratios:
            if not isinstance(ratio, RuntimeMetricRatio):
                raise TypeError("Expected RuntimeMetricRatio")
            RuntimeMetric(ratio.name, 0, ratio.unit)
        if len({r.name for r in self.ratios}) != len(self.ratios):
            raise ValueError("Duplicate ratio name")


@dataclass(frozen=True)
class RuntimeMetricsContext:
    workload_id: str
    runtime: str
    hosts: tuple[str, ...]
    port: int | None
    container: str
    executor: str
    bind_host: str = "127.0.0.1"

    def __post_init__(self):
        if not isinstance(self.hosts, tuple) or any(not isinstance(host, str) or not host for host in self.hosts):
            raise ValueError("Metrics placement must be an ordered host tuple")
        if self.port is not None and (type(self.port) is not int or not 1 <= self.port <= 65535):
            raise ValueError("Invalid metrics serving port")
        if not isinstance(self.bind_host, str) or not re.fullmatch(r"[A-Za-z0-9_.:\[\]-]+", self.bind_host):
            raise ValueError("Invalid metrics bind host")


@dataclass(frozen=True)
class RuntimeMetricsResponse:
    payload: object
    source_id: str
    generation: str | None
    observed_at: float


class RuntimeMetricsReadError(RuntimeError):
    def __init__(self, state: str, code: str, message: str):
        if state not in {"unsupported", "unavailable", "invalid", "stopped", "cancelled"}:
            raise ValueError("Invalid metrics read state")
        self.state, self.code = state, code
        super().__init__(message[:1024])


class RuntimeMetricsReader(Protocol):
    def read(self, *, timeout: float, cancel) -> RuntimeMetricsResponse: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class RuntimeMetricsSample:
    workload_id: str
    runtime: str
    source_id: str
    generation: str | None
    observed_at: float
    metrics: tuple[RuntimeMetric, ...]


@dataclass(frozen=True)
class RuntimeMetricsFrame:
    state: str
    sample: RuntimeMetricsSample | None = None
    rates: tuple[RuntimeMetric, ...] = ()
    last_success_at: float | None = None
    sample_age: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    segment: int = 0


class RuntimeMetricsHistory:
    """Per-target state; no aggregation across scopes or series identities."""

    def __init__(self, ratios=()):
        self.ratios = ratios
        self.points = deque(maxlen=256)
        self._window = deque(maxlen=256)
        self._identity = None
        self._descriptors = {}
        self.segment = 0

    def observe(self, sample: RuntimeMetricsSample, now: float, *, max_gap: float):
        if len(sample.metrics) > 512:
            raise ValueError("Too many runtime metrics")
        current = {}
        for metric in sample.metrics:
            if not isinstance(metric, RuntimeMetric) or metric.key in current:
                raise ValueError("Invalid or duplicate runtime metric")
            descriptor = metric.unit, metric.kind
            if metric.name in self._descriptors and self._descriptors[metric.name] != descriptor:
                raise ValueError("Metric unit or kind changed")
            current[metric.key] = metric
        identity = sample.source_id, sample.generation
        reset = identity != self._identity
        if self._window:
            then, previous = self._window[-1]
            reset |= now <= then or now - then > max_gap
            reset |= any(k in previous and m.kind == "counter" and m.value < previous[k].value for k, m in current.items())
        if reset:
            self._window.clear()
            self.segment += 1
        self._identity = identity
        for metric in current.values():
            self._descriptors[metric.name] = metric.unit, metric.kind
        while len(self._window) > 1 and now - self._window[1][0] >= 2:
            self._window.popleft()
        rates = []
        if self._window and sample.generation is not None:
            then, previous = self._window[0]
            elapsed = now - then
            deltas = {}
            for key, metric in current.items():
                before = previous.get(key)
                if metric.kind != "counter" or before is None or elapsed <= 0:
                    continue
                # A missing series in any intervening reading starts a fresh baseline.
                if any(key not in row for _, row in self._window):
                    continue
                delta = metric.value - before.value
                if delta < 0:
                    continue
                deltas[key] = delta
                name = metric.name.removesuffix("_total") + "_per_second"
                rates.append(
                    RuntimeMetric(
                        name,
                        delta / elapsed,
                        metric.unit + "/second",
                        scope=metric.scope,
                        rank=metric.rank,
                        host=metric.host,
                        labels=metric.labels,
                    )
                )
            for ratio in self.ratios:
                for key, value in deltas.items():
                    if key[0] != ratio.numerator:
                        continue
                    denominator = deltas.get((ratio.denominator, *key[1:]), 0)
                    if denominator > 0:
                        metric = current[key]
                        rates.append(
                            RuntimeMetric(
                                ratio.name,
                                value / denominator,
                                ratio.unit,
                                scope=metric.scope,
                                rank=metric.rank,
                                host=metric.host,
                                labels=metric.labels,
                            )
                        )
        self._window.append((now, current))
        frame = RuntimeMetricsFrame("ok", sample, tuple(rates), sample.observed_at, 0.0, segment=self.segment)
        self.points.append((now, frame))
        while self.points and now - self.points[0][0] > 120:
            self.points.popleft()
        return frame
