"""Host transport for runtime metrics; parsing belongs to the runtime plugin."""

from __future__ import annotations

import json
from pathlib import Path
import threading

from sparkrun.core.runtime_metrics import RuntimeMetricsReadError, RuntimeMetricsResponse


class HostRuntimeMetricsReader:
    def __init__(self, context, spec, *, kind, cluster, ssh_kwargs, pid_file=None):
        from sparkrun.transports import open_cluster_host_session
        from sparkrun.core.application_profile import get_application_profile

        self._session = open_cluster_host_session(cluster, ssh_kwargs=ssh_kwargs)
        self._host = context.hosts[0]
        self._settings = {
            "kind": kind,
            "container": context.container,
            "port": context.port,
            "bind_host": context.bind_host,
            "path": spec.path,
            "format": spec.format,
            "pid_file": pid_file,
            "owner": get_application_profile().id,
        }
        self._source = Path(__file__).with_name("_runtime_metrics_host.py").read_text()
        self._closed = threading.Event()

    def read(self, *, timeout, cancel):
        stopped = threading.Event()

        def cancellation():
            while not stopped.wait(0.05):
                if cancel.is_set():
                    self.close()
                    return

        if self._closed.is_set() or cancel.is_set():
            raise RuntimeMetricsReadError("cancelled", "cancelled", "Metrics reader closed or cancelled")
        watcher = threading.Thread(target=cancellation, name="runtime-metrics-cancel", daemon=True)
        watcher.start()
        try:
            result = self._session.execute(
                self._host, ["python3", "-c", self._source, json.dumps({**self._settings, "timeout": timeout})], timeout=timeout
            )
            if cancel.is_set():
                raise RuntimeMetricsReadError("cancelled", "cancelled", "Metrics reading cancelled")
            if result.returncode:
                raise RuntimeMetricsReadError("unavailable", "host_reader_failed", "Host metrics reader failed")
            value = json.loads(result.stdout)
            if "error" in value:
                error = value["error"]
                raise RuntimeMetricsReadError(error["state"], error["code"], "Runtime metrics: " + error["code"])
            return RuntimeMetricsResponse(**value)
        finally:
            stopped.set()
            watcher.join()

    def close(self):
        if not self._closed.is_set():
            self._closed.set()
            self._session.close()
