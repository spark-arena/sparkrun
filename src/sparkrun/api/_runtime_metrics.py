"""Resolve and read existing workloads through public runtime metric contracts."""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Callable, Generator, TYPE_CHECKING, Any

from sparkrun.core.runtime_metrics import (
    RuntimeMetricsContext,
    RuntimeMetricsFrame,
    RuntimeMetricsHistory,
    RuntimeMetricsReadError,
    RuntimeMetricsSample,
    RuntimeMetricsSpec,
    RuntimeMetricsReader,
    effective_descriptors,
)


if TYPE_CHECKING:
    from sparkrun.core.context import SparkrunContext
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.recipe import Recipe


def _positive(name, value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + " must be positive and finite")


def _decode_payload(spec: RuntimeMetricsSpec, payload: object) -> object:
    """Hand the decoder its declared payload shape; parsing stays control-side."""
    if spec.format == "prometheus":
        from sparkrun.core.prometheus_text import parse_prometheus_text

        if not isinstance(payload, str):
            raise ValueError("Prometheus metrics must arrive as text")
        return parse_prometheus_text(payload)
    return payload


class RuntimeMetricsTarget:
    """Operation-local, closeable reader. Reads on one target cannot overlap."""

    def __init__(
        self,
        context: RuntimeMetricsContext,
        spec: RuntimeMetricsSpec | None,
        reader: RuntimeMetricsReader | None,
        *,
        cancel: threading.Event | None = None,
        placement_check: Callable[[], bool] | None = None,
    ):
        self.context = context
        self._spec, self._reader = spec, reader
        self._placement_check = placement_check
        self._cancel = cancel or threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._history = RuntimeMetricsHistory(spec.ratios if spec else (), effective_descriptors(spec))
        self._last_success_at = None
        self._last_success_mono = None

    @property
    def supported(self) -> bool:
        return self._spec is not None and self._reader is not None

    @property
    def workload_id(self) -> str:
        return self.context.workload_id

    def history(self) -> tuple[RuntimeMetricsFrame, ...]:
        now = time.monotonic()
        return tuple(frame for observed, frame in self._history.points if now - observed <= 120)

    def _failure(self, state, code, message):
        age = None if self._last_success_mono is None else max(0, time.monotonic() - self._last_success_mono)
        frame = RuntimeMetricsFrame(
            state,
            last_success_at=self._last_success_at,
            sample_age=age,
            error_code=code,
            error_message=message[:1024],
            segment=self._history.segment,
            descriptors=self._history.descriptors,
        )
        self._history.points.append((time.monotonic(), frame))
        return frame

    def _read(self, timeout, cancel, max_gap) -> RuntimeMetricsFrame:
        if self._closed or cancel.is_set():
            return self._failure("cancelled", "cancelled", "Metrics target closed or cancelled")
        if not self.supported:
            return self._failure("unsupported", "metrics_unsupported", "Runtime or executor does not provide metrics")
        assert self._reader is not None and self._spec is not None
        try:
            if self._placement_check is not None and not self._placement_check():
                return self._failure("stopped", "metrics_target_changed", "Workload placement changed; reopen the metrics target")
            response = self._reader.read(timeout=timeout, cancel=cancel)
            if cancel.is_set() or self._closed:
                return self._failure("cancelled", "cancelled", "Metrics reading cancelled")
            values = self._spec.decode(_decode_payload(self._spec, response.payload))
            if not isinstance(values, tuple):
                raise ValueError("Metrics decoder must return a tuple")
            if not isinstance(response.source_id, str) or not response.source_id or not math.isfinite(response.observed_at):
                raise ValueError("Invalid metrics source or timestamp")
            sample = RuntimeMetricsSample(
                self.context.workload_id, self.context.runtime, response.source_id, response.generation, response.observed_at, values
            )
            now = time.monotonic()
            frame = self._history.observe(sample, now, max_gap=max_gap)
            self._last_success_at, self._last_success_mono = sample.observed_at, now
            return frame
        except RuntimeMetricsReadError as error:
            return self._failure(error.state, error.code, str(error))
        except (ValueError, TypeError, KeyError, OverflowError):
            return self._failure("invalid", "invalid_metrics", "Runtime returned invalid metrics")
        except Exception:
            if cancel.is_set() or self._closed:
                return self._failure("cancelled", "cancelled", "Metrics reading cancelled")
            return self._failure("unavailable", "metrics_read_failed", "Could not read runtime metrics")

    def read(self, *, timeout: float = 5.0, cancel: threading.Event | None = None) -> RuntimeMetricsFrame:
        _positive("timeout", timeout)
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Metrics reads on one target cannot overlap")
        try:
            return self._read(timeout, cancel or self._cancel, 6.0)
        finally:
            self._lock.release()

    def watch(
        self, *, interval: float = 2.0, timeout: float = 5.0, cancel: threading.Event | None = None
    ) -> Generator[RuntimeMetricsFrame, None, None]:
        _positive("interval", interval)
        _positive("timeout", timeout)
        cancel = cancel or self._cancel
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Metrics reads on one target cannot overlap")
        try:
            while not cancel.is_set() and not self._closed:
                started = time.monotonic()
                frame = self._read(timeout, cancel, interval * 3)
                if frame.state == "cancelled":
                    return
                yield frame
                if frame.state in {"unsupported", "stopped"}:
                    return
                if cancel.wait(max(0, interval - (time.monotonic() - started))):
                    return
        finally:
            self._lock.release()
            self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            if self._reader is not None:
                self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_runtime_metrics_target(
    workload_id: str | None = None,
    *,
    recipe: str | Recipe | None = None,
    hosts: list[str] | tuple[str, ...] | None = None,
    overrides: dict[str, Any] | None = None,
    cluster: str | ClusterDefinition | None = None,
    cache_dir: str | None = None,
    sctx: SparkrunContext | None = None,
    cancel: threading.Event | None = None,
) -> RuntimeMetricsTarget:
    """Resolve a workload once. Does not prompt, launch inference, or print."""
    from sparkrun.api._context import resolve_sctx
    from sparkrun.api._workload import open_workload

    sctx = resolve_sctx(sctx)
    access = open_workload(
        workload_id,
        recipe=recipe,
        hosts=hosts,
        overrides=overrides,
        cluster=cluster,
        cache_dir=cache_dir,
        operation="Runtime metrics",
        sctx=sctx,
    )
    metadata = access.meta or {}
    port = metadata.get("port")
    if port is None and recipe is not None:
        from sparkrun.api._resolve import resolve_recipe

        resolved = resolve_recipe(recipe, sctx=sctx, overrides=overrides)
        port = resolved.build_config_chain(overrides or {}).get("port")
    if port is not None and (type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("Invalid recorded serving port")
    # The runtime/executor owns naming, exactly as on the logs path.
    sources = access.runtime.log_sources(access.cluster_id, access.hosts, is_solo=len(access.hosts) <= 1)
    context = RuntimeMetricsContext(
        access.cluster_id,
        access.runtime.runtime_name,
        tuple(access.hosts),
        port,
        sources[0].container if sources else "",
        access.executor.executor_name,
        metadata.get("serving_bind_host", "127.0.0.1"),
    )
    spec = access.runtime.runtime_metrics_spec(context)
    reader = None
    if spec is not None and port is not None and context.hosts:
        reader = access.executor.open_runtime_metrics_reader(context, spec, cluster=access.cluster, ssh_kwargs=access.ssh_kwargs)
    cancel = cancel or getattr(getattr(sctx, "operation", None), "cancel", None)
    placement_check = None
    if access.meta is not None:
        from sparkrun.orchestration.job_metadata import load_job_metadata

        fields = ("hosts", "port", "serving_bind_host", "executor", "executor_config", "executor_destination_key", "ssh_user", "cluster")
        original = json.dumps({key: metadata.get(key) for key in fields}, sort_keys=True)

        def placement_matches():
            current = load_job_metadata(access.cluster_id, cache_dir=access.cache_dir, sctx=sctx)
            return current is not None and json.dumps({key: current.get(key) for key in fields}, sort_keys=True) == original

        placement_check = placement_matches

    return RuntimeMetricsTarget(context, spec, reader, cancel=cancel, placement_check=placement_check)


def runtime_metrics(
    workload_id: str | None = None,
    *,
    recipe: str | Recipe | None = None,
    hosts: list[str] | tuple[str, ...] | None = None,
    overrides: dict[str, Any] | None = None,
    cluster: str | ClusterDefinition | None = None,
    cache_dir: str | None = None,
    sctx: SparkrunContext | None = None,
    timeout: float = 5.0,
    cancel: threading.Event | None = None,
) -> RuntimeMetricsFrame:
    """One reading; counter-derived rates require repeated reads on a target."""
    _positive("timeout", timeout)
    with open_runtime_metrics_target(
        workload_id, recipe=recipe, hosts=hosts, overrides=overrides, cluster=cluster, cache_dir=cache_dir, sctx=sctx, cancel=cancel
    ) as target:
        return target.read(timeout=timeout, cancel=cancel)
