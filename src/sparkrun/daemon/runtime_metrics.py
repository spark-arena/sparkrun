"""Reference-counted runtime sampling, with one latest frame per workload target."""

from contextlib import contextmanager
import hashlib
import json
import threading

from sparkrun.api._wire import to_wire
from sparkrun.core.runtime_metrics import RuntimeMetricsFrame


class RuntimeMetricsSubscription:
    def __init__(self, arguments, sctx):
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.history = ()
        self.references = 0
        self.thread = threading.Thread(target=self._run, args=(dict(arguments), sctx), name="runtime-metrics-stream", daemon=True)
        self.thread.start()

    def _run(self, arguments, sctx):
        from sparkrun.api import open_runtime_metrics_target
        from sparkrun.core.operation import OperationState, operation_scope

        interval = arguments.pop("interval", 2)
        try:
            with operation_scope(sctx, state=OperationState(cancel=self.cancel, via_daemon=True)):
                with open_runtime_metrics_target(**arguments, sctx=sctx, cancel=self.cancel) as target:
                    iterator = target.watch(interval=interval, cancel=self.cancel)
                    try:
                        for frame in iterator:
                            with self.lock:
                                self.latest = to_wire(frame)
                                self.history = tuple(to_wire(row) for row in target.history())
                    finally:
                        iterator.close()
        except Exception:
            with self.lock:
                self.latest = to_wire(
                    RuntimeMetricsFrame(
                        "unavailable", error_code="metrics_resolution_failed", error_message="Could not resolve or read runtime metrics"
                    )
                )

    def frame(self):
        with self.lock:
            return {"type": "runtime_metrics", "frame": self.latest}

    def history_snapshot(self):
        with self.lock:
            return {"type": "runtime_metrics_history", "frames": list(self.history)}

    def close(self):
        self.cancel.set()
        self.thread.join(timeout=15)


class RuntimeMetricsHub:
    def __init__(self, *, max_sessions=128):
        self.max_sessions = max_sessions
        self.lock = threading.Lock()
        self.entries = {}

    @contextmanager
    def subscribe(self, arguments, sctx):
        # Include all effective connection/provider settings and application identity.
        # Credentials influence the private key but never enter frames or catalog DTOs.
        settings = {
            "config": sctx.config.effective_data,
            "arguments": arguments,
            "application": sctx.application_identity,
            "config_path": str(sctx.config.config_path),
        }
        key = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
        with self.lock:
            entry = self.entries.get(key)
            if entry is None:
                if len(self.entries) >= self.max_sessions:
                    raise ValueError("Runtime metrics subscription limit reached")
                entry = self.entries[key] = RuntimeMetricsSubscription(arguments, sctx)
            entry.references += 1
        try:
            yield entry
        finally:
            with self.lock:
                entry.references -= 1
                remove = entry.references == 0
                if remove:
                    self.entries.pop(key, None)
            if remove:
                entry.close()

    def close(self):
        with self.lock:
            entries = tuple(self.entries.values())
            self.entries.clear()
        for entry in entries:
            entry.close()
