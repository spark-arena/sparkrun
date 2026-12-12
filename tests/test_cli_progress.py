"""Terminal progress owns presentation without changing operation feedback."""

from io import StringIO
import logging
from types import SimpleNamespace

import click
import pytest
from rich.console import Console

from sparkrun.core.operation import OperationState, operation_scope
from sparkrun.feedback import get_feedback
from sparkrun.utils.cli_progress import ProgressDisplay


@pytest.fixture
def output(monkeypatch):
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [handler])
    monkeypatch.setattr(root, "level", 25)
    root.setLevel(25)  # Also invalidate logging's cached effective levels.
    monkeypatch.setenv("TERM", "xterm")
    return stream, handler


def counter(reporter, message, current, total=100, **fields):
    reporter.progress(
        message,
        stage="download",
        current=current,
        total=total,
        total_kind="exact" if total is not None else "unknown",
        unit="bytes",
        **fields,
    )


def test_plain_output_throttles_duplicates_but_keeps_events_and_warnings(output):
    stream, handler = output
    now = [0.0]
    events = []
    with ProgressDisplay(console=Console(file=stream), clock=lambda: now[0]) as display:
        with operation_scope(state=OperationState(events=events.append, observers=[display])):
            reporter = get_feedback("download.example")
            counter(reporter, "starting download", 0)
            now[0] = 1
            counter(reporter, "frequent update", 10)
            reporter.warning("still show warnings")
            now[0] = 11
            counter(reporter, "later update", 80)
            reporter.progress("download complete", status="succeeded", stage="finish")
    assert stream.getvalue().splitlines() == ["starting download", "still show warnings", "later update", "download complete"]
    assert [e["message"] for e in events] == [
        "starting download",
        "frequent update",
        "still show warnings",
        "later update",
        "download complete",
    ]
    assert not handler.filters


def test_interactive_display_has_separate_rows_and_real_transfer_eta(output):
    stream, _ = output
    now = [0.0]
    with ProgressDisplay(console=Console(file=stream, force_terminal=True, width=160), clock=lambda: now[0]) as display:
        with operation_scope(state=OperationState(observers=[display])):
            first, second = get_feedback("example").child(host="a"), get_feedback("example").child(host="b")
            counter(first, "rank a", 800, 1000, metrics={"transferred_bytes": 0})
            counter(second, "rank b", 0, 1000)
            now[0] = 10
            counter(first, "rank a", 900, 1000, metrics={"transferred_bytes": 100})
            assert len(display._activities) == 2
            task = next(t for t in display._progress.tasks if t.description == "rank a")
            assert task.fields["speed_override"] == 10
            assert task.fields["eta_override"] == 10
            # A cache hit changes logical position, not measured network throughput.
            counter(first, "rank a", 950, 1000, metrics={"transferred_bytes": 100})
            assert task.fields["speed_override"] == 10
            assert task.fields["eta_override"] == 5
            first.progress("rank a failed", status="failed", stage="finish")
            assert task.completed == 950  # Failure must never fill the bar.
            assert len(display._activities) == 1
            second.progress("rank b complete", status="succeeded", stage="finish")
            assert not display._live
    assert "rank a failed" in stream.getvalue()


@pytest.mark.parametrize("kind", ["unknown", "upper_bound"])
def test_uncertain_total_has_no_percentage_or_eta(output, kind):
    stream, _ = output
    with ProgressDisplay(console=Console(file=stream)) as display:
        with operation_scope(state=OperationState(observers=[display])):
            get_feedback("example").progress(
                "Receiving", current=25, total=100 if kind == "upper_bound" else None, total_kind=kind, unit="bytes"
            )
        assert display._progress.tasks[0].total is None


def test_hashing_resets_speed_and_does_not_finish_transfer(output):
    stream, _ = output
    with ProgressDisplay(console=Console(file=stream)) as display:
        with operation_scope(state=OperationState(observers=[display])):
            reporter = get_feedback("example")
            counter(reporter, "download", 50)
            reporter.progress(
                "verifying", stage="verify_download", current=100, total_kind="unknown", unit="bytes", metrics={"transferred_bytes": 50}
            )
            task = display._progress.tasks[0]
            assert task.total is None and task.fields["eta_override"] is None
            assert len(display._activities) == 1
            reporter.progress("verified", stage="finish", status="succeeded")
            assert not display._activities


def test_live_errors_are_visible_and_interruption_restores_logging(output):
    stream, handler = output
    display = ProgressDisplay(console=Console(file=stream, force_terminal=True, width=140))
    with pytest.raises(KeyboardInterrupt), display, operation_scope(state=OperationState(observers=[display])):
        counter(get_feedback("example"), "downloading", 1)
        logging.getLogger("other").error("real error")
        raise KeyboardInterrupt
    assert "real error" in stream.getvalue()
    assert not handler.filters and not display._live and not display._entered


def test_confirmation_can_suspend_and_resume_live_output(output):
    stream, _ = output
    with ProgressDisplay(console=Console(file=stream, force_terminal=True)) as display:
        with operation_scope(state=OperationState(observers=[display])):
            reporter = get_feedback("example")
            counter(reporter, "download", 1)
            with display.suspend():
                assert not display._live
                counter(reporter, "download", 2)
                assert not display._live
            counter(reporter, "download", 3)
            assert display._live


@pytest.mark.parametrize("verbose", [-1, 0, 2])
def test_cli_owns_observer_and_restores_it_on_context_close(monkeypatch, output, verbose):
    from sparkrun.cli import _common

    stream, _ = output
    sctx = SimpleNamespace(operation=None, events=None, variables=None, config=None, progress=None, verbose=False)
    original = ProgressDisplay
    if verbose < 0:
        logging.getLogger().setLevel(logging.WARNING)
    monkeypatch.setattr(_common, "_initialize_application", lambda *args: sctx)
    monkeypatch.setattr("sparkrun.utils.cli_progress.ProgressDisplay", lambda **kw: original(console=Console(file=stream), **kw))
    ctx = click.Context(click.Command("test"), obj={"verbose": verbose})
    with ctx:
        assert _common._get_context(ctx) is sctx
        assert _common._get_context(ctx) is sctx
        assert len(sctx.operation.observers) == 1
        assert sctx.operation.observers[0]._entered == (verbose == 0)
        with operation_scope(sctx):
            counter(get_feedback("example"), "visible download", 1)
    assert not sctx.operation.observers
    assert ("visible download" in stream.getvalue()) == (verbose >= 0)


def test_library_context_does_not_activate_terminal_rendering(monkeypatch, v):
    from sparkrun.application import initialize

    monkeypatch.setattr(ProgressDisplay, "__enter__", lambda self: pytest.fail("API initialized a terminal display"))
    sctx = initialize(variables=v)
    seen = []
    sctx.events = seen.append
    with operation_scope(sctx):
        counter(get_feedback("api.example"), "download", 1)
    assert len(seen) == 1 and seen[0]["current"] == 1
    assert not sctx.operation.observers
