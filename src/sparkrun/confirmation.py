"""Frontend-independent, explicit confirmation requests and responses (API v1)."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
import threading
import time
import uuid
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from sparkrun.core.operation import OperationState

CONFIRMATION_API_VERSION = 1


@dataclass(frozen=True)
class ConfirmationRequest:
    source: str
    kind: str
    message: str
    title: str = "Confirmation required"
    details: tuple[tuple[str, str], ...] = ()
    default: bool = False
    timeout: float = 300.0
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self):
        for name in ("source", "kind", "title", "message", "request_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or len(value) > (16384 if name == "message" else 512):
                raise ValueError("Invalid confirmation " + name)
        if type(self.default) is not bool or type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Confirmation requires a boolean default and finite positive timeout")
        if not isinstance(self.details, tuple) or len(self.details) > 32:
            raise ValueError("Confirmation details must be a bounded tuple")
        for pair in self.details:
            if not isinstance(pair, tuple) or len(pair) != 2 or any(not isinstance(v, str) or len(v) > 4096 for v in pair):
                raise ValueError("Confirmation details must be text pairs")


@dataclass(frozen=True)
class ConfirmationResponse:
    request_id: str
    accepted: bool

    def __post_init__(self):
        if not isinstance(self.request_id, str) or not self.request_id or type(self.accepted) is not bool:
            raise ValueError("Confirmation responses require a request ID and boolean answer")


class ConfirmationRequired(RuntimeError):
    """No frontend supplied a handler; approval was not granted."""

    code = "confirmation_required"

    def __init__(self, request):
        self.request = request
        super().__init__(request.message + " (a confirmation handler is required)")


ConfirmationHandler = Callable[[ConfirmationRequest], ConfirmationResponse]
_ACTIVE_STATE: ContextVar[OperationState | None] = ContextVar("sparkrun_confirmation_state", default=None)
_HANDLER: ContextVar[ConfirmationHandler | None] = ContextVar("sparkrun_confirmation_handler", default=None)


@contextmanager
def confirmation_scope(handler: ConfirmationHandler, *, sctx=None):
    """Bind a handler for API work; passing sctx also binds custom worker threads.

    Handlers run synchronously, must honor cancellation/deadlines, and must
    return the matching response. Exceptions propagate; they never grant consent.
    The caller must finish its worker threads before leaving this scope.
    """
    if not callable(handler):
        raise TypeError("Confirmation handler must be callable")
    token = _HANDLER.set(handler)
    previous = getattr(sctx, "confirmation_handler", None)
    if sctx is not None:
        sctx.confirmation_handler = handler
    try:
        yield
    finally:
        if sctx is not None:
            sctx.confirmation_handler = previous
        _HANDLER.reset(token)


def request_confirmation(request: ConfirmationRequest, *, sctx=None) -> ConfirmationResponse:
    """Ask a bound frontend; absent handlers fail closed without terminal I/O."""
    from sparkrun.core.operation import CURRENT

    if not isinstance(request, ConfirmationRequest):
        raise TypeError("Expected ConfirmationRequest")
    state = getattr(sctx, "operation", None) or CURRENT.get()
    handler = getattr(sctx, "confirmation_handler", None) or getattr(state, "confirmation_handler", None) or _HANDLER.get()
    if state is not None:
        state.check()
    if handler is None:
        raise ConfirmationRequired(request)
    started = time.monotonic()
    with state._confirmation_lock if state is not None else nullcontext():
        if state is not None:
            state.check()
        if time.monotonic() - started >= request.timeout:
            raise TimeoutError("Confirmation expired")
        token = _ACTIVE_STATE.set(state)
        try:
            response = handler(request)
        finally:
            _ACTIVE_STATE.reset(token)
        if state is not None:
            state.check()
        if time.monotonic() - started >= request.timeout:
            raise TimeoutError("Confirmation expired")
        if not isinstance(response, ConfirmationResponse) or response.request_id != request.request_id:
            raise ValueError("Confirmation handler returned an invalid or mismatched response")
        return response


class ConfirmationBroker:
    """Thread-safe request/response bridge for interactive UI frontends.

    Use the broker as a confirmation_scope handler in the operation thread.
    A UI reads pending() and calls respond(id, accepted). Closing the broker,
    cancellation or timeout wakes waiting operations without approving anything.
    """

    def __init__(self, *, cancel=None):
        self._cancel = cancel or threading.Event()
        self._condition = threading.Condition()
        self._pending = {}
        self._answers = {}
        self._closed = False

    def __call__(self, request: ConfirmationRequest) -> ConfirmationResponse:
        deadline = time.monotonic() + request.timeout
        with self._condition:
            if self._closed or self._cancel.is_set():
                raise InterruptedError("Confirmation cancelled")
            if request.request_id in self._pending or len(self._pending) >= 128:
                raise ValueError("Duplicate or excessive pending confirmations")
            self._pending[request.request_id] = (request, deadline)
            self._condition.notify_all()
            try:
                while request.request_id not in self._answers:
                    state = _ACTIVE_STATE.get()
                    if state is not None:
                        state.check()
                    if self._closed or self._cancel.is_set():
                        raise InterruptedError("Confirmation cancelled")
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("Confirmation expired")
                    self._condition.wait(min(left, 0.1))
                return ConfirmationResponse(request.request_id, self._answers.pop(request.request_id))
            finally:
                self._pending.pop(request.request_id, None)
                self._answers.pop(request.request_id, None)

    def pending(self) -> tuple[ConfirmationRequest, ...]:
        with self._condition:
            now = time.monotonic()
            return tuple(request for request, deadline in self._pending.values() if deadline > now)

    def respond(self, request_id: str, accepted: bool) -> None:
        if type(accepted) is not bool:
            raise ValueError("Confirmation answer must be boolean")
        with self._condition:
            item = self._pending.get(request_id)
            if self._closed or self._cancel.is_set() or item is None or item[1] <= time.monotonic():
                raise ValueError("Confirmation is no longer pending")
            if request_id in self._answers:
                raise ValueError("Confirmation was already answered")
            self._answers[request_id] = accepted
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()


__all__ = [
    "CONFIRMATION_API_VERSION",
    "ConfirmationBroker",
    "ConfirmationHandler",
    "ConfirmationRequest",
    "ConfirmationRequired",
    "ConfirmationResponse",
    "confirmation_scope",
    "request_confirmation",
]
