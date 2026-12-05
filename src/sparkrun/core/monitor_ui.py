"""Optional interactive monitor UI supplied by a loaded plugin.

Registration stays console-free. Core resolves the target and owns the live
session; the callback runs a UI synchronously using that session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from sparkrun.core.registration import enlist_registry_state, register_unique

if TYPE_CHECKING:
    from sparkrun.api import LiveMonitorSession
    from sparkrun.core.context import SparkrunContext


@dataclass(frozen=True)
class MonitorUIContext:
    """Resolved interactive monitor target and core-owned live session.

    The callback must return when its UI exits. Core closes ``session`` on
    return or failure; the UI must not open a second monitoring session.
    """

    session: LiveMonitorSession
    hosts: tuple[str, ...]
    interval: int
    cache_dir: str
    cluster: str | None
    sctx: SparkrunContext


_MONITOR_UI: dict[str, Callable[[MonitorUIContext], None]] = {}
enlist_registry_state(globals(), "_MONITOR_UI")


def register_monitor_ui(callback: Callable[[MonitorUIContext], None]) -> None:
    """Supply the interactive UI for ``sparkrun cluster monitor``.

    Call from the plugin's ``register(v)`` hook. Import UI dependencies inside
    the callback, so registration does not import Click or Textual. Only one
    provider may register: an equal callback is a no-op; a different callback
    raises ``PluginConflictError``. Failed plugin loading rolls registration
    back. Plain-text, JSON, and dry-run modes never invoke this callback.
    """
    if not callable(callback):
        raise TypeError("Monitor UI requires a callable")
    register_unique(_MONITOR_UI, "interactive", callback, description="Monitor UI")


def registered_monitor_ui() -> Callable[[MonitorUIContext], None] | None:
    """Return the plugin UI, or None to use the built-in UI."""
    return _MONITOR_UI.get("interactive")
