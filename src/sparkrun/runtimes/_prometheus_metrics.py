"""Shared decoding of engine Prometheus ``/metrics`` onto well-known names.

vLLM, SGLang and llama.cpp each expose the text exposition format with their
own series names. A runtime declares a table mapping well-known names
(:class:`~sparkrun.core.runtime_metrics.WellKnownMetrics`) onto the series it
emits; :func:`prometheus_metrics_spec` turns the table into a
:class:`~sparkrun.core.runtime_metrics.RuntimeMetricsSpec`.

Each entry lists accepted series spellings newest first: engines rename series
between releases (vLLM V1 renamed ``gpu_cache_usage_perc`` to
``kv_cache_usage_perc``), and a decoder that knew only one spelling would
report the metric as absent on the other. A series the server does not emit is
absent from the sample, never zero; so is one with a non-finite row.

Rows of one series are combined across label sets (model name, engine index,
data-parallel rank): counts and counters add up, fractions average. A
single-engine server has one row per series, so this is that row's value.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sparkrun.core.prometheus_text import PrometheusPayload
    from sparkrun.core.runtime_metrics import MetricDescriptor, RuntimeMetric, RuntimeMetricRatio, RuntimeMetricsSpec

METRICS_PATH = "/metrics"


@dataclass(frozen=True)
class SeriesMapping:
    """One published metric and the engine series it is read from."""

    name: str
    unit: str
    kind: str  # "counter" | "gauge"
    series: tuple[str, ...]
    combine: str = "sum"  # "sum" | "mean"


def decode_series(payload: PrometheusPayload, table: tuple[SeriesMapping, ...]) -> tuple[RuntimeMetric, ...]:
    """Map *payload* through *table*; series the engine does not emit are skipped."""
    from sparkrun.core.runtime_metrics import RuntimeMetric

    metrics = []
    for entry in table:
        rows = ()
        for spelling in entry.series:
            rows = tuple(row for row in payload.samples if row.name == spelling)
            if rows:
                break
        if not rows:
            continue
        if not all(math.isfinite(row.value) for row in rows):
            # A sum missing one engine's row would read as a counter reset.
            continue
        total = sum(row.value for row in rows)
        value = total / len(rows) if entry.combine == "mean" else total
        if entry.kind == "counter":
            # Exposition prints counters as floats ("1234.0"); the contract
            # requires nonnegative integers.
            if value < 0:
                continue
            metrics.append(RuntimeMetric(entry.name, int(round(value)), entry.unit, "counter"))
        else:
            metrics.append(RuntimeMetric(entry.name, float(value), entry.unit, "gauge"))
    return tuple(metrics)


def prometheus_metrics_spec(
    table: tuple[SeriesMapping, ...],
    *,
    ratios: tuple[RuntimeMetricRatio, ...] = (),
    descriptors: tuple[MetricDescriptor, ...] = (),
    path: str = METRICS_PATH,
) -> RuntimeMetricsSpec:
    """Build a Prometheus-format spec that decodes through *table*."""
    from sparkrun.core.runtime_metrics import RuntimeMetricsSpec

    def decode(payload):
        return decode_series(payload, table)

    return RuntimeMetricsSpec(path, decode, ratios, format="prometheus", descriptors=descriptors)
