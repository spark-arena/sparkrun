"""Durable confirmation responses and shared daemon metrics lifecycle."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import time
from types import SimpleNamespace

import pytest

from test_daemon import binding as binding, operation


def test_daemon_confirmation_uses_existing_input_protocol_and_preserves_disclosure(binding):
    from sparkrun.api import ConfirmationRequest, request_confirmation
    from sparkrun.core.operation import operation_scope
    from sparkrun.daemon.jobs import JobStore
    from sparkrun.daemon.worker import Worker

    store = JobStore(binding.directory)
    identifier = store.submit(operation(), {}, "alice", "", {})
    claim = store.claim()
    store.register_worker(identifier, claim["nonce"], {"process": {}})
    store.authorize(identifier, claim["nonce"])
    worker = Worker(binding, identifier)
    request = ConfirmationRequest("flare", "publisher_trust", "Trust publisher?", details=(("Fingerprint", "abc"),))

    def ask():
        with operation_scope(state=worker.operation):
            return request_confirmation(request)

    with ThreadPoolExecutor() as pool:
        future = pool.submit(ask)
        end = time.monotonic() + 2
        while not store.get(identifier)["prompt"] and time.monotonic() < end:
            time.sleep(0.01)
        prompt = store.get(identifier)["prompt"]
        assert prompt["confirmation"]["kind"] == "publisher_trust"
        assert prompt["confirmation"]["details"] == [["Fingerprint", "abc"]]
        assert prompt["prompt_id"] == request.request_id
        with pytest.raises(ValueError, match="boolean"):
            worker.control({"nonce": worker.nonce, "action": "input", "prompt_id": request.request_id, "value": "yes"})
        worker.control({"nonce": worker.nonce, "action": "input", "prompt_id": request.request_id, "value": True})
        assert future.result(timeout=2).accepted
        with pytest.raises(ValueError, match="differently"):
            worker.control({"nonce": worker.nonce, "action": "input", "prompt_id": request.request_id, "value": False})


def test_daemon_confirmation_timeout_never_uses_an_approving_default(binding):
    from sparkrun.api import ConfirmationRequest
    from sparkrun.daemon.jobs import JobStore
    from sparkrun.daemon.worker import Worker

    store = JobStore(binding.directory)
    identifier = store.submit(operation(), {}, "alice", "", {})
    claim = store.claim()
    store.register_worker(identifier, claim["nonce"], {"process": {}})
    store.authorize(identifier, claim["nonce"])
    worker = Worker(binding, identifier)
    with pytest.raises(TimeoutError):
        worker.confirmation(ConfirmationRequest("test", "confirmation", "Continue?", default=True, timeout=0.01))
    assert store.get(identifier)["prompt"] is None


def test_equivalent_metrics_subscriptions_share_one_sampler_and_close_last_reader(monkeypatch):
    from sparkrun import api
    from sparkrun.core.runtime_metrics import RuntimeMetricsFrame
    from sparkrun.daemon.runtime_metrics import RuntimeMetricsHub

    opened, closed = [], []

    class Target:
        def watch(self, *, interval, cancel):
            yield RuntimeMetricsFrame("unsupported")
            cancel.wait(2)

        def history(self):
            return ()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            closed.append(True)

    def open_target(**kwargs):
        opened.append(kwargs)
        return Target()

    monkeypatch.setattr(api, "open_runtime_metrics_target", open_target)
    context = SimpleNamespace(
        config=SimpleNamespace(effective_data={}, config_path="/test/config"), application_identity="test", operation=None
    )
    hub = RuntimeMetricsHub()
    with ExitStack() as stack:
        one = stack.enter_context(hub.subscribe({"workload_id": "a"}, context))
        two = stack.enter_context(hub.subscribe({"workload_id": "a"}, context))
        assert one is two and len(hub.entries) == 1
        end = time.monotonic() + 2
        while one.frame()["frame"] is None and time.monotonic() < end:
            time.sleep(0.01)
        assert one.frame()["frame"]["state"] == "unsupported"
        assert len(opened) == 1
    assert not one.thread.is_alive() and len(closed) == 1
    assert not hub.entries
