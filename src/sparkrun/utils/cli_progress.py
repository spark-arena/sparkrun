"""Shared terminal rendering for structured feedback; never enabled by API calls.

Use as a context manager and attach ``display`` as an operation observer. Rich
is imported only when the display is enabled. Non-terminals get throttled text
on stderr, leaving stdout available for command results and JSON.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
import math
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console
    from rich.progress import Progress, TaskID


@dataclass
class _Activity:
    task: TaskID
    stage: str | None
    current: float
    total: float | None
    last_print: float
    samples: deque = field(default_factory=deque)


class _ProgressLogFilter(logging.Filter):
    def __init__(self, display, handler):
        super().__init__()
        self.display, self.handler = display, handler

    def filter(self, record):
        display = self.display
        with display._lock:
            payload = getattr(record, "sparkrun_feedback_event", None)
            if record.levelno < logging.WARNING and payload and display._event_key(payload) in display._handled:
                return False
            if display._live and not display._suspended:
                display.console.print(self.handler.format(record), markup=False, highlight=False)
                return False
        return True


class ProgressDisplay:
    """Render feedback counters as live bars or occasional plain-text updates.

    ``console`` can be supplied by another terminal entry point or a test.
    Unknown/upper-bound totals have no percentage or ETA. Status, not reaching
    the byte total, determines success. Logging filters apply only to handlers
    writing to the same stream as this display and are removed on exit.
    """

    def __init__(self, *, console=None, enabled=True, plain_interval=10.0, clock=time.monotonic):
        self.console: Console | None = console
        self.enabled = enabled
        self.plain_interval = plain_interval
        self.clock = clock
        self._lock = threading.RLock()
        self._activities = {}
        self._parents = {}
        self._closed = set()
        self._handled = set()
        self._recent = deque()
        self._filters = []
        self._progress: Progress | None = None
        self._live = False
        self._entered = False
        self._suspended = False

    def __enter__(self):
        if not self.enabled or self._entered:
            return self
        from rich.console import Console
        from rich.filesize import decimal
        from rich.progress import (
            BarColumn,
            DownloadColumn,
            Progress,
            ProgressColumn,
            SpinnerColumn,
            TextColumn,
            TimeRemainingColumn,
            TransferSpeedColumn,
        )
        from rich.text import Text

        class RateColumn(TransferSpeedColumn):
            def render(self, task):
                if "speed_override" not in task.fields:
                    return super().render(task)
                speed = task.fields["speed_override"]
                return Text(decimal(speed) + "/s" if speed else "—")

        class ETAColumn(TimeRemainingColumn):
            def render(self, task):
                if "speed_override" not in task.fields:
                    return super().render(task)
                eta = task.fields.get("eta_override")
                if eta is None:
                    return Text("--:--")
                seconds = max(0, math.ceil(eta))
                return Text("%d:%02d:%02d" % (seconds // 3600, seconds // 60 % 60, seconds % 60))

        class PercentageColumn(ProgressColumn):
            def render(self, task):
                return Text("%3.0f%%" % task.percentage if task.total is not None else " — ")

        self.console = self.console or Console(stderr=True)
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}", markup=False),
            BarColumn(),
            PercentageColumn(),
            DownloadColumn(binary_units=True),
            RateColumn(),
            ETAColumn(),
            console=self.console,
            transient=True,
            auto_refresh=True,
            refresh_per_second=4,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self._entered = True
        for handler in logging.getLogger().handlers:
            if (
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
                and handler.stream is self.console.file
            ):
                filtering = _ProgressLogFilter(self, handler)
                handler.addFilter(filtering)
                self._filters.append((handler, filtering))
        return self

    @staticmethod
    def _event_key(event):
        return event.get("activity_id"), event.get("timestamp")

    def _remember(self, event):
        key = self._event_key(event)
        self._handled.add(key)
        self._recent.append(key)
        if len(self._recent) > 512:
            self._handled.discard(self._recent.popleft())

    def _finish(self, key, event):
        """Retire a completed activity's display subtree, not its siblings.

        A parent need not own a byte bar (OCI Relay's transfer parent does
        not). Retiring a child row does not manufacture a verified outcome
        for that child; the producer's events remain the authoritative record.
        """
        progress, console = self._progress, self.console
        if progress is None or console is None:
            return
        closing = {key}
        while children := {child for child, parent in self._parents.items() if parent in closing} - closing:
            closing.update(children)
        own_row = key in self._activities
        for activity_key in closing:
            activity = self._activities.pop(activity_key, None)
            if activity is not None:
                progress.remove_task(activity.task)
            self._parents.pop(activity_key, None)
        self._closed.update(closing)
        if not self._activities and self._live:
            progress.stop()
            self._live = False
        if own_row and event.get("level", "progress") == "progress":
            if not self._suspended:
                console.print(event.get("message", "Finished"), markup=False, highlight=False)
            self._remember(event)

    def __call__(self, event):
        if not self._entered or event.get("type") != "feedback":
            return
        with self._lock:
            progress, console = self._progress, self.console
            if progress is None or console is None:
                return
            key = event.get("operation_id"), event.get("activity_id")
            parent_id = event.get("parent_id")
            parent = (key[0], parent_id) if parent_id else None
            level = event.get("level", "progress")
            if key in self._closed or parent in self._closed:
                # Delayed counters/heartbeats must not resurrect a closed row.
                self._closed.add(key)
                if level == "progress":
                    self._remember(event)
                return
            if key not in self._parents or parent is not None:
                self._parents[key] = parent
            if event.get("status") in {"succeeded", "failed", "skipped"}:
                self._finish(key, event)
                return
            if level != "progress":
                return
            activity = self._activities.get(key)
            current = event.get("current")
            counted = event.get("unit") == "bytes" and type(current) in (int, float) and math.isfinite(current) and current >= 0
            stage = event.get("stage")
            if not counted:
                if activity is None:
                    return
                if stage != "heartbeat" and stage != activity.stage:
                    # A byte bar must not swallow a later opaque phase or its heartbeat logs.
                    progress.remove_task(activity.task)
                    del self._activities[key]
                    if not self._activities and self._live:
                        progress.stop()
                        self._live = False
                    return
            if stage == "heartbeat":
                self._remember(event)
                return
            total = event.get("total") if event.get("total_kind") == "exact" else None
            if total is not None and (type(total) not in (int, float) or not math.isfinite(total) or total < 0):
                total = None
            message = event.get("message", "Working")
            metrics = event.get("metrics") or {}
            description = metrics.get("progress_label") or message
            now = self.clock()
            if activity is None:
                task = progress.add_task(description, total=total, completed=current)
                activity = _Activity(task, stage, current, total, float("-inf"))
                self._activities[key] = activity
            elif counted:
                # A new phase or a restarted transfer needs fresh speed samples.
                if stage != activity.stage or current < activity.current or total != activity.total:
                    if total is None and activity.total is not None:
                        # Rich's reset(total=None) retains the previous total.
                        progress.remove_task(activity.task)
                        activity.task = progress.add_task(description, total=None, completed=current)
                    else:
                        progress.reset(activity.task, total=total, completed=current)
                    activity.samples.clear()
                    activity.last_print = float("-inf")
                else:
                    progress.update(activity.task, total=total, completed=current)
                activity.current, activity.total, activity.stage = current, total, stage
            transferred = metrics.get("transferred_bytes")
            if (
                counted
                and isinstance(transferred, (int, float))
                and not isinstance(transferred, bool)
                and math.isfinite(transferred)
                and transferred >= 0
            ):
                if activity.samples and transferred < activity.samples[-1][1]:
                    activity.samples.clear()
                activity.samples.append((now, transferred))
                while len(activity.samples) > 2 and now - activity.samples[1][0] > 30:
                    activity.samples.popleft()
                first_time, first_bytes = activity.samples[0]
                speed = (transferred - first_bytes) / (now - first_time) if now > first_time else None
                eta = max(0, total - current) / speed if total is not None and speed else None
                progress.update(activity.task, speed_override=speed, eta_override=eta)
            progress.update(activity.task, description=description)
            interactive = console.is_terminal and not console.is_dumb_terminal
            if interactive and not self._suspended:
                if not self._live:
                    progress.start()
                    self._live = True
            elif not self._suspended and now - activity.last_print >= self.plain_interval:
                console.print(message, markup=False, highlight=False)
                activity.last_print = now
            self._remember(event)

    @contextmanager
    def suspend(self):
        """Leave prompts readable while retaining current activity state."""
        with self._lock:
            self._suspended = True
            if self._live and self._progress is not None:
                self._progress.stop()
                self._live = False
        try:
            yield
        finally:
            with self._lock:
                self._suspended = False

    def __exit__(self, *exc):
        with self._lock:
            try:
                if self._live and self._progress is not None:
                    self._progress.stop()
            finally:
                self._live = False
                self._entered = False
                for handler, filtering in self._filters:
                    handler.removeFilter(filtering)
                self._filters.clear()
                self._activities.clear()
                self._parents.clear()
                self._closed.clear()
                self._handled.clear()
                self._recent.clear()
