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


@pytest.mark.parametrize("status", ["succeeded", "failed", "skipped"])
@pytest.mark.parametrize("level", ["progress", "error"])
def test_parent_completion_retires_child_bar_but_keeps_model_download(output, status, level):
    stream, _ = output
    seen = []
    with ProgressDisplay(console=Console(file=stream, force_terminal=True, width=140)) as display:
        with operation_scope(state=OperationState(events=seen.append, observers=[display])):
            parent = get_feedback("image-transfer")
            registry = parent.child()
            model = get_feedback("model-download")
            registry.progress("registry download", current=68, unit="bytes", stage="registry")
            counter(model, "model download", 50)
            assert len(display._activities) == 2
            parent.report("image transfer finished", status=status, level=level)
            assert len(display._activities) == 1
            assert display._progress.tasks[0].description == "model download"
            assert display._live
            # A delayed child update must not resurrect the completed transfer.
            registry.progress("late registry update", current=69, unit="bytes", stage="registry")
            assert len(display._activities) == 1
            model.progress("model verified", status="succeeded")
            assert not display._live
    assert "image transfer finished" in stream.getvalue()
    assert len(seen) == 5  # Display cleanup must not invent child outcomes.


def test_completion_follows_nested_parent_links_and_preserves_siblings(output):
    stream, _ = output
    with ProgressDisplay(console=Console(file=stream)) as display:
        with operation_scope(state=OperationState(observers=[display])):
            parent = get_feedback("transfer")
            intermediate = parent.child()
            intermediate.report("preparing", level="info")  # No visible bar.
            leaf = intermediate.child()
            sibling = parent.child()
            counter(leaf, "nested transfer", 10)
            counter(sibling, "sibling transfer", 20)
            intermediate.progress("nested work finished", status="succeeded")
            assert [t.description for t in display._progress.tasks] == ["sibling transfer"]
            parent.progress("all finished", status="succeeded")
            assert not display._activities


def test_parent_completion_is_scoped_to_its_operation(output):
    stream, _ = output
    with ProgressDisplay(console=Console(file=stream)) as display:
        with operation_scope(state=OperationState(id="first", observers=[display])):
            first = get_feedback("transfer").child(activity_id="parent")
            counter(first.child(activity_id="receiver"), "first operation", 10)
        with operation_scope(state=OperationState(id="second", observers=[display])):
            second = get_feedback("transfer").child(activity_id="parent")
            counter(second.child(activity_id="receiver"), "second operation", 20)
        first.progress("first finished", status="succeeded")
        assert [t.description for t in display._progress.tasks] == ["second operation"]
        second.progress("second finished", status="succeeded")
        assert not display._activities


def test_oci_relay_registry_bar_is_gone_before_model_download(output):
    from sparkrun.plugins.oci_relay.progress import Progress

    stream, _ = output
    seen = []
    with ProgressDisplay(console=Console(file=stream, force_terminal=True, width=150)) as display:
        with operation_scope(state=OperationState(events=seen.append, observers=[display])):
            relay = Progress("example/image", interval=0)
            relay.bind({"a": "10.24.68.102", "b": "10.24.68.103"})
            try:
                relay.event({"registry_metrics": {"upstream_blob_bytes": 68 * 2**30 // 10}})
                for identity in ("a", "b"):
                    relay.event(
                        {
                            "receiver_progress": {
                                identity: {
                                    "sequence": 1,
                                    "phase": "transferring",
                                    "inventory_ready": True,
                                    "received_bytes": 68,
                                    "expected_bytes": 100,
                                }
                            }
                        }
                    )
                    relay.outcome(identity, {"progress": {"wire_bytes": 68}, "reused_layers": 13}, True)
                relay.phase("cleaning up transfer resources")
            finally:
                relay.close(True, False)
            assert not display._activities and not display._live
            model = get_feedback("model-download")
            counter(model, "Model download on 10.24.68.102", 67)
            assert len(display._activities) == 1
            assert display._progress.tasks[0].description == "Model download on 10.24.68.102"
            assert not any(t.description.startswith("OCI Relay") for t in display._progress.tasks)
    assert any(e.get("stage") == "complete" and e.get("status") == "succeeded" for e in seen)


@pytest.mark.parametrize("interactive", [False, True])
def test_opaque_phase_after_byte_progress_keeps_stage_and_heartbeat_visible(output, interactive):
    stream, _ = output
    events = []
    with ProgressDisplay(console=Console(file=stream, force_terminal=interactive, width=160)) as display:
        with operation_scope(state=OperationState(events=events.append, observers=[display])):
            reporter = get_feedback("publication")
            counter(reporter, "Checking publication bytes", 50)
            task = display._progress.tasks[0]
            reporter.progress("Uploading or reusing model blobs", stage="upload")
            assert not display._activities and not display._live
            assert not display._closed  # A phase transition is not a terminal result.
            assert task.completed == 50
            reporter.progress("Uploading model blobs: still running", stage="heartbeat")
            counter(reporter, "Checking upload response", 10)
            assert len(display._activities) == 1
    assert "Uploading or reusing model blobs" in stream.getvalue()
    assert "Uploading model blobs: still running" in stream.getvalue()
    assert len(events) == 4  # Presentation must not invent completion feedback.


def test_new_counter_phase_prints_immediately_even_inside_plain_throttle_interval(output):
    stream, _ = output
    now = [0.0]
    with ProgressDisplay(console=Console(file=stream), clock=lambda: now[0]) as display:
        with operation_scope(state=OperationState(observers=[display])):
            reporter = get_feedback("publication")
            counter(reporter, "Hashing source", 99)
            now[0] = 1
            reporter.progress("Preparing upload metadata", stage="upload_metadata", current=0, total=100, total_kind="exact", unit="bytes")
    assert stream.getvalue().splitlines() == ["Hashing source", "Preparing upload metadata"]
