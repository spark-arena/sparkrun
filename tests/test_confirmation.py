"""Frontend-independent decisions, thread bridging and durable daemon prompts."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading
import time
from types import SimpleNamespace

import pytest

from sparkrun.api import (
    ConfirmationBroker,
    ConfirmationRequest,
    ConfirmationRequired,
    ConfirmationResponse,
    confirmation_scope,
    request_confirmation,
)


def request(**kwargs):
    return ConfirmationRequest("flare", "publisher_trust", "Trust this publisher?", details=(("Fingerprint", "abc"),), **kwargs)


def test_no_handler_is_silent_and_fails_closed(capsys):
    with pytest.raises(ConfirmationRequired) as failure:
        request_confirmation(request(default=True))
    assert failure.value.request.kind == "publisher_trust"
    assert capsys.readouterr() == ("", "")


def test_callback_response_is_strict_and_scope_is_restored():
    req = request()
    with confirmation_scope(lambda r: ConfirmationResponse(r.request_id, True)):
        assert request_confirmation(req).accepted
        with confirmation_scope(lambda r: ConfirmationResponse(r.request_id, False)):
            assert not request_confirmation(req).accepted
        assert request_confirmation(req).accepted
    with pytest.raises(ConfirmationRequired):
        request_confirmation(req)
    for answer in (True, "yes", ConfirmationResponse("wrong-id", True)):
        with confirmation_scope(lambda r, answer=answer: answer), pytest.raises(ValueError):
            request_confirmation(req)


def test_broker_can_respond_from_ui_thread_and_cancel_or_expire():
    cancel = threading.Event()
    broker = ConfirmationBroker(cancel=cancel)
    context = SimpleNamespace(confirmation_handler=None, operation=None)
    with confirmation_scope(broker, sctx=context), ThreadPoolExecutor(max_workers=2) as pool:
        req = request()
        answer = pool.submit(request_confirmation, req, sctx=context)
        end = time.monotonic() + 2
        while not broker.pending() and time.monotonic() < end:
            time.sleep(0.005)
        assert broker.pending() == (req,)
        with pytest.raises(ValueError):
            broker.respond(req.request_id, "yes")
        broker.respond(req.request_id, True)
        assert answer.result(timeout=1).accepted
        with pytest.raises(ValueError):
            broker.respond(req.request_id, True)
        with pytest.raises(TimeoutError):
            pool.submit(request_confirmation, request(timeout=0.02), sctx=context).result(timeout=1)
        pending = pool.submit(request_confirmation, request(), sctx=context)
        cancel.set()
        with pytest.raises(InterruptedError):
            pending.result(timeout=1)
    broker.close()
    assert context.confirmation_handler is None


def test_cancellation_after_callback_cannot_grant_approval():
    from sparkrun.core.operation import OperationState

    state = OperationState()

    def answer(req):
        state.cancel.set()
        return ConfirmationResponse(req.request_id, True)

    context = SimpleNamespace(operation=state, confirmation_handler=answer)
    with pytest.raises(InterruptedError):
        request_confirmation(request(), sctx=context)


def test_request_validation_and_wire():
    from sparkrun.api._wire import error_body, to_wire

    for kwargs in ({"default": 1}, {"timeout": 0}, {"details": (("key", object()),)}):
        with pytest.raises(ValueError):
            replace(request(), **kwargs)
    req = request()
    body = error_body(ConfirmationRequired(req))
    assert body["error"]["attrs"]["request"] == to_wire(req)


def test_confirmation_binding_does_not_shift_existing_context_positional_arguments():
    import inspect
    from sparkrun.core.context import SparkrunContext

    parameters = inspect.signature(SparkrunContext).parameters
    positional = [name for name, value in parameters.items() if value.kind == value.POSITIONAL_OR_KEYWORD]
    assert positional == ["variables", "config", "verbose", "progress", "events", "operation", "timing"]
    assert parameters["confirmation_handler"].kind == inspect.Parameter.KEYWORD_ONLY


def test_broker_observes_operation_cancellation_without_a_separate_ui_event():
    from sparkrun.core.operation import OperationState

    broker, state = ConfirmationBroker(), OperationState()
    context = SimpleNamespace(operation=state, confirmation_handler=broker)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(request_confirmation, request(), sctx=context)
        end = time.monotonic() + 1
        while not broker.pending() and time.monotonic() < end:
            time.sleep(0.005)
        state.cancel.set()
        with pytest.raises(InterruptedError):
            future.result(timeout=1)
    broker.close()


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX terminal input adapter")
def test_cli_adapter_reads_terminal_response_and_enforces_deadline(monkeypatch):
    import os
    import sys
    from sparkrun.cli._confirmation import confirm_request

    master, slave = os.openpty()
    try:
        with os.fdopen(slave) as input_stream:
            monkeypatch.setattr(sys, "stdin", input_stream)
            context = SimpleNamespace(operation=None, confirmation_handler=confirm_request)
            with ThreadPoolExecutor() as pool:
                future = pool.submit(request_confirmation, request(timeout=1), sctx=context)
                os.write(master, b"y\n")
                assert future.result(timeout=1).accepted
            with pytest.raises(TimeoutError):
                request_confirmation(request(timeout=0.02), sctx=context)
    finally:
        os.close(master)
