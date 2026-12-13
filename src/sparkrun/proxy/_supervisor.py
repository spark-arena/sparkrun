"""Process and state-file machinery shared by every gateway implementation.

A *gateway* is a long-lived local process sparkrun spawns, records, and later
stops.  That part is identical whether the process is ``uvx litellm`` or some
other server; only the argv and the config format differ.  This module holds
the common half so two implementations cannot drift.

The state file matters most.  ``<cache>/proxy/state.yaml`` is written by
whichever gateway started, and read back by management paths that must act on
*what is running* rather than on what is currently configured — including
:func:`sparkrun.api.proxy._ops._running_engine`, which reads the file in order
to decide which engine to construct.  Two implementations writing that format
independently would eventually disagree about it, and the symptom would be a
proxy nobody can stop.

:class:`GatewayState` is the read-only half, split out so a caller that only
needs "what is running" — the auto-discover daemon, a status probe — can ask
without constructing a nameless supervisor whose :attr:`gateway_name` is blank.

The file carries the master key, so it is written 0600 inside a 0700 directory,
mirroring ``arena.auth.save_refresh_token``.
"""

from __future__ import annotations

import logging
import math
import os
import re
import signal
import stat
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from contextlib import contextmanager

from sparkrun.proxy.contracts import ProxyModel, GatewayOperationError, GatewayQueryError
from sparkrun.utils.fs import open_private_write, atomic_private_write, file_lock
from sparkrun.core.application_profile import get_application_profile
from sparkrun.utils.process import process_exists

logger = logging.getLogger(__name__)

#: How long a restart waits for a signalled gateway to actually exit.
RESTART_EXIT_TIMEOUT = 15.0

#: Grace period after spawn before deciding the process survived startup.
RESTART_STARTUP_GRACE = 2.0

#: How long a foreground supervisor waits for a managed restart to record its
#: replacement.  The restarter waits up to :data:`RESTART_EXIT_TIMEOUT` for the
#: old process (plus a SIGKILL grace) and then :data:`RESTART_STARTUP_GRACE`
#: for the new one, so anything shorter would misreport a slow restart as a
#: crash.
REPLACEMENT_WAIT_TIMEOUT = RESTART_EXIT_TIMEOUT + 5.0 + RESTART_STARTUP_GRACE + 10.0

#: Set by a service manager on ``proxy start --foreground`` as
#: ``<kind>:<scope>:<unit>`` (e.g. ``systemd:system:sparkrun-proxy.service``).
#: Recorded in the state file so management commands can route through the
#: unit instead of signalling a process the service manager owns.  Inherited by
#: the auto-discover daemon, so a managed restart records it too.
SUPERVISOR_ENV = "SPARKRUN_PROXY_SUPERVISOR"

#: Maximum number of rotated log files kept per log stream.  Every change to
#: the served model set restarts the gateway, so an outage with endpoints
#: flapping rotates once per change; a small count would push the evidence of
#: the outage out within it.  The byte budget below is the real bound.
ROTATED_LOG_KEEP = 20

#: Total byte budget for rotated log files per log stream (50 MiB).
ROTATED_LOG_MAX_BYTES = 50 * 1024 * 1024


def _rotate_outgoing_log(
    log_path: Path,
    *,
    keep: int = ROTATED_LOG_KEEP,
    max_bytes: int | None = ROTATED_LOG_MAX_BYTES,
) -> Path | None:
    """Rename a non-empty outgoing log to ``<name>.<YYYYmmdd-HHMMSS>.log`` and prune old ones.

    Rotation is best-effort: an ``OSError`` (e.g. a file still held open on
    Windows or a permission error) is logged and ignored so log rotation never
    blocks gateway or auto-discover startup.
    """
    try:
        st = log_path.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_size == 0:
        return None

    stem = log_path.stem
    suffix = log_path.suffix
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    pattern = re.compile(rf"^{re.escape(stem)}\.(\d{{8}}-\d{{6}})(?:\.(\d+))?{re.escape(suffix)}$")

    # Continue past the highest sequence already used this second rather than
    # taking the first free name: once pruning removes a low sequence, reusing
    # it would sort the newest log as the oldest one.
    same_stamp_seqs: list[int] = []
    try:
        for entry in log_path.parent.iterdir():
            match = pattern.match(entry.name)
            if match is not None and match.group(1) == stamp:
                same_stamp_seqs.append(int(match.group(2) or 0))
    except OSError:
        pass

    if same_stamp_seqs:
        seq = max(same_stamp_seqs) + 1
        target = log_path.with_name(f"{stem}.{stamp}.{seq}{suffix}")
    else:
        seq = 0
        target = log_path.with_name(f"{stem}.{stamp}{suffix}")
    while os.path.lexists(target):
        seq += 1
        target = log_path.with_name(f"{stem}.{stamp}.{seq}{suffix}")

    try:
        log_path.rename(target)
    except OSError as exc:
        logger.warning("Failed to rotate log %s: %s", log_path, exc)
        return None

    rotated: list[tuple[tuple[str, int], Path]] = []
    try:
        entries = list(log_path.parent.iterdir())
    except OSError:
        return target
    for entry in entries:
        match = pattern.match(entry.name)
        if match is not None:
            rotated.append(((match.group(1), int(match.group(2) or 0)), entry))

    rotated.sort(key=lambda item: item[0], reverse=True)
    # The log just rotated is kept first whatever its name sorts as: a clock
    # stepped backwards would otherwise prune it as the oldest.
    rotated.sort(key=lambda item: item[1] != target)
    kept_count = 0
    kept_bytes = 0
    for _, candidate in rotated:
        try:
            cst = candidate.lstat()
        except OSError:
            continue
        if not stat.S_ISREG(cst.st_mode):
            continue
        within_count = kept_count < keep
        within_budget = max_bytes is None or kept_count == 0 or (kept_bytes + cst.st_size <= max_bytes)
        if within_count and within_budget:
            kept_count += 1
            kept_bytes += cst.st_size
        else:
            try:
                candidate.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("Failed to prune rotated log %s: %s", candidate, exc)

    return target


def supervisor_from_env(environ: dict[str, str] | None = None) -> dict[str, str] | None:
    """Parse :data:`SUPERVISOR_ENV` into a state-file record, or None.

    A malformed value is ignored rather than recorded: a wrong record would
    send ``proxy stop`` to a unit that does not exist.
    """
    value = (os.environ if environ is None else environ).get(SUPERVISOR_ENV, "").strip()
    if not value:
        return None
    parts = value.split(":", 2)
    if len(parts) != 3 or not all(parts):
        logger.warning("Ignoring malformed %s=%r (expected <kind>:<scope>:<unit>)", SUPERVISOR_ENV, value)
        return None
    kind, scope, unit = parts
    return {"kind": kind, "scope": scope, "unit": unit}


def supervisor_value(record: dict) -> str:
    """The :data:`SUPERVISOR_ENV` value a state-file record was parsed from."""
    return "%s:%s:%s" % (record.get("kind"), record.get("scope"), record.get("unit"))


def exit_status(rc: int | None) -> int:
    """Map a ``Popen.returncode`` to a process exit status.

    Death by signal *n* is reported by ``Popen`` as ``-n``; a shell (and
    systemd) reports it as ``128 + n``.  Returning the negative value from a
    CLI would turn into ``256 - n``, which names nothing.
    """
    if rc is None:
        return 1
    if rc < 0:
        return 128 - rc
    return rc


def _restrict_file_permissions(path: Path) -> None:
    """Best-effort chmod 0600 (no-op where the platform lacks POSIX modes)."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        logger.debug("Could not restrict permissions on %s", path, exc_info=True)


def _restrict_dir_permissions(path: Path) -> None:
    """Best-effort chmod 0700."""
    try:
        os.chmod(path, 0o700)
    except OSError:
        logger.debug("Could not restrict permissions on %s", path, exc_info=True)


def _is_zombie(pid: int) -> bool:
    """True when *pid* has exited but has not been reaped yet (Linux).

    A zombie still answers ``os.kill(pid, 0)``, so without this check a
    dead-but-unreaped gateway reads as "still running" forever.
    """
    try:
        with open("/proc/%d/stat" % pid) as f:
            stat = f.read()
    except OSError:
        return False
    # The comm field is parenthesised and may contain spaces; state is the
    # first field after the closing paren.
    close = stat.rfind(")")
    if close == -1:
        return False
    fields = stat[close + 1 :].split()
    return bool(fields) and fields[0] == "Z"


def _wait_for_exit(pid: int, timeout: float) -> bool:
    """Poll until *pid* is gone. Returns True if it exited within *timeout*.

    Handles the case where the gateway is a child of this process — reaping
    it so it does not linger as a zombie that ``os.kill(pid, 0)`` reports
    as alive.  A gateway spawned by an earlier CLI invocation is not our
    child, and ``waitpid`` simply reports that.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            if sys.platform != "win32" and os.waitpid(pid, os.WNOHANG)[0] == pid:
                return True
        except ChildProcessError:
            pass  # not our child — the normal daemonized case
        except OSError:
            pass

        if not process_exists(pid, inaccessible=True):
            return True

        if _is_zombie(pid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


@contextmanager
def _signals_deferred():
    """Ignore SIGINT/SIGTERM while the foreground shuts down in order.

    Stopping the gateway can take :data:`RESTART_EXIT_TIMEOUT` plus a SIGKILL
    grace; a second Ctrl-C (or a repeated SIGTERM) used to abort the cleanup
    halfway, leaving state behind and possibly the daemon running.  Only the
    main thread may change handlers, so elsewhere this is a no-op.
    """
    import threading

    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _boot_id() -> str | None:
    """This boot's identity (Linux), or None where unavailable."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


#: How long a relay-fronted replacement may take to answer its health path
#: (covers uvx resolving the pinned package and LiteLLM's import + startup).
HANDOFF_READY_TIMEOUT = 180.0

#: How long the old gateway may keep serving its in-flight requests after a
#: handoff before it is killed.  Generous because a long generation streams
#: for minutes; overridable per gateway (``drain_timeout_s``).
HANDOFF_DRAIN_TIMEOUT = 300.0

#: Interval between health polls while a gateway starts.
HANDOFF_POLL_INTERVAL = 0.5

#: Recent restart-request results kept in the state record, so a requester
#: whose answer was followed by another request's still finds it.
RESTART_RESULTS_KEPT = 8

#: The restart_requested handshake survives a replacement's commit: a request
#: that arrived mid-restart must still be served.
_RESTART_HANDSHAKE_KEYS = ("restart_requested", "restart_completed", "restart_error", "restart_results")

#: Environment override for every gateway's handoff mode (``relay`` /
#: ``restart``), above ``gateways.<name>.handoff``.
HANDOFF_ENV = "SPARKRUN_GATEWAY_HANDOFF"

#: How long a starting supervisor waits for the public port to come free
#: (a supervisor being replaced may spend RESTART_EXIT_TIMEOUT stopping a
#: gateway before it releases it).
RELAY_BIND_WAIT = 30.0


def _handoff_mode(settings: dict[str, Any]) -> str:
    """``relay`` (default) or ``restart``, from a gateway's ``handoff`` setting."""
    mode = str(settings.get("mode") or "relay").strip().lower()
    if mode not in ("relay", "restart"):
        logger.warning("Unknown gateway handoff mode %r; using relay", mode)
        return "relay"
    return mode


def _handoff_timeout(settings: dict[str, Any], key: str, default: float) -> float:
    value = settings.get(key)
    if value is None:
        return default
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        logger.warning("Ignoring invalid gateway handoff %s=%r", key, value)
        return default
    return seconds if seconds > 0 else default


def _stop_process(proc: subprocess.Popen, timeout: float | None = None) -> None:
    """SIGTERM a process we spawned, SIGKILL after *timeout*; never a raw PID.

    Going through the ``Popen`` (not ``os.kill``) means a process another
    thread already reaped is never signalled by a recycled PID.
    """
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=RESTART_EXIT_TIMEOUT if timeout is None else timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.error("Gateway PID %d survived SIGKILL", proc.pid)
    except OSError as exc:
        logger.warning("Could not stop PID %d: %s", proc.pid, exc)


def _log_tail(path: Path, size: int = 2000) -> str:
    try:
        return "--- %s ---\n%s\n" % (path.name, path.read_text()[-size:])
    except OSError:
        return ""


def normalize_handoff_settings(value: Any) -> dict[str, Any]:
    """Read a ``gateways.<name>.handoff`` value: a mode string or a mapping."""
    if value is None:
        return {}
    if isinstance(value, str):
        return {"mode": value}
    if isinstance(value, dict):
        return dict(value)
    logger.warning("Ignoring gateway handoff setting of type %s", type(value).__name__)
    return {}


def _restart_pending(state: dict | None) -> bool:
    """Whether *state* records a managed restart that is still going to resolve.

    The restart owns such a record until it commits or aborts.  One whose
    restarter died (Ctrl-C during the exit wait) is not going to start
    anything, so it no longer counts.
    """
    if not state or not state.get("restarting") or _from_previous_boot(state):
        return False
    restarter = state.get("restarter")
    if restarter:
        from sparkrun.core.process_identity import alive

        return alive(restarter)
    return True


#: Default for ``_commit_replacement(instance=)``: the caller is not a restart
#: that began from a known record.
_NOT_A_RESTART = object()


def _from_previous_boot(state: dict) -> bool:
    """True when *state* was written before the current boot.

    ``state.yaml`` lives on disk, so it survives a power loss or kernel crash.
    After a reboot its PID is routinely reused by an unrelated process, which
    ``kill(pid, 0)`` reports as alive: the boot-started proxy unit would then
    refuse to start ("already running") and ``proxy stop`` would signal a
    stranger.  A record from another boot names no process of ours.
    """
    recorded = state.get("boot_id")
    current = _boot_id()
    return bool(recorded and current and recorded != current)


def _alive(pid: int | None) -> bool:
    """True for a running (not merely unreaped) process."""
    return pid is not None and process_exists(pid) and not _is_zombie(pid)


def _state_pid(state: dict) -> int | None:
    value = state.get("pid")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class GatewayState:
    """Read-only view of the shared gateway state file.

    Answers "what is running" without naming an implementation.  Split from
    :class:`GatewaySupervisor` so the auto-discover daemon and other probes do
    not have to instantiate a supervisor with an empty :attr:`gateway_name`
    just to read a PID.
    """

    def __init__(self, state_dir: Path | None = None) -> None:
        if state_dir is None:
            from sparkrun.core.config import resolve_sparkrun_cache_dir

            state_dir = resolve_sparkrun_cache_dir() / "proxy"
        self.state_dir = state_dir
        self.state_file = state_dir / "state.yaml"

    def get_state(self) -> dict[str, Any] | None:
        """Read full gateway state. Returns None if not found or unreadable."""
        if not self.state_file.exists():
            return None
        try:
            with open(self.state_file) as f:
                state = yaml.safe_load(f)
                return state if isinstance(state, dict) and state.get("distribution", "sparkrun") == get_application_profile().id else None
        except Exception:
            return None

    def claim_state_directory(self) -> None:
        """Reserve the directory for this application before any gateway writes.

        A durable atomic claim also protects config/log files after a gateway
        stops, and prevents two different applications claiming an empty shared
        directory concurrently. Legacy unlabelled state belongs to Sparkrun.
        Reads remain passive; callers must claim before preparing or starting.
        """
        owner = get_application_profile().id
        claim = self.state_dir / ".distribution"

        def check_existing():
            try:
                existing = claim.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                existing = None
            if existing is not None and existing != owner:
                raise GatewayOperationError(
                    "Gateway directory %s belongs to application %r; choose a separate cache directory" % (self.state_dir, existing)
                )
            try:
                state = yaml.safe_load(self.state_file.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return
            except (OSError, yaml.YAMLError) as exc:
                raise GatewayOperationError("Cannot safely read gateway state in %s" % self.state_dir) from exc
            if not isinstance(state, dict):
                raise GatewayOperationError("Invalid gateway state in %s; refusing to overwrite it" % self.state_dir)
            if state.get("distribution", "sparkrun") != owner:
                raise GatewayOperationError(
                    "Gateway state in %s belongs to another application; choose a separate cache directory" % self.state_dir
                )

        check_existing()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _restrict_dir_permissions(self.state_dir)
        atomic_private_write(claim, owner + "\n", overwrite=False)
        check_existing()

    def _read_pid(self) -> int | None:
        """Read the gateway PID from the state file."""
        if not self.state_file.exists():
            return None
        try:
            state = self.get_state()
            if not state or "pid" not in state or _from_previous_boot(state):
                return None
            pid = int(state["pid"])
            if state.get("process"):
                from sparkrun.core.process_identity import alive

                if state["process"].get("pid") != pid or not alive(state["process"]):
                    return None
            return pid
        except Exception:
            return None

    def _read_autodiscover_pid(self) -> int | None:
        """Read the auto-discover PID from the state file."""
        state = self.get_state()
        if state and "autodiscover_pid" in state and not _from_previous_boot(state):
            try:
                return int(state["autodiscover_pid"])
            except (TypeError, ValueError):
                logger.warning("Ignoring malformed autodiscover_pid %r in %s", state["autodiscover_pid"], self.state_file)
        return None

    def current_pid(self) -> int | None:
        """PID recorded in the state file, or None."""
        return self._read_pid()

    def recorded_gateway(self) -> str | None:
        """Name of the gateway implementation that wrote this state, if any."""
        state = self.get_state() or {}
        name = state.get("gateway")
        return str(name) if name else None

    @contextmanager
    def _state_lock(self):
        """Serialize state transactions on POSIX and Windows."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.state_dir / ".state.lock"):
            yield


class GatewaySupervisor(GatewayState):
    """Spawn / record / stop one local gateway process.

    Subclasses supply :attr:`gateway_name` (recorded in the state file so
    management paths bind to the running implementation) and :attr:`log_name`,
    and are responsible for building the argv and environment they pass to
    :meth:`_launch_background`.
    """

    #: Selector this implementation answers to (``proxy.gateway`` in proxy.yaml).
    gateway_name = ""

    #: Filename for the process's captured stdout/stderr inside ``state_dir``.
    log_name = "gateway.log"

    #: Whether sparkrun's auto-discover daemon may run alongside this gateway.
    #: False for gateways that own desired state themselves — two components
    #: with independent opinions about what should be running will fight.
    supports_autodiscover = True

    #: Set by a restart whose replacement only came up on the previous config,
    #: so the change it was applying did not land.
    restart_rolled_back = False

    #: Whether this gateway applies changes by restarting and can therefore be
    #: fronted by the supervisor's relay, so a restart never closes the public
    #: port (issue #342).  A gateway declaring it implements
    #: :meth:`_handoff_command` and sets :attr:`handoff_health_path`.  False
    #: for gateways that reconcile in place and bind the port themselves.
    restart_handoff = False

    #: Path polled on a relay-fronted gateway's private port; a 2xx means it
    #: has finished starting and may receive traffic.
    handoff_health_path: str | None = None

    #: The sparkrun configuration the starting command used, handed to a
    #: detached supervisor so it resolves the same application.
    application_config_path: str | Path | None = None

    #: Bind settings every gateway carries; subclass ``__init__`` sets them.
    host = ""
    port = 0
    host_configured = False

    #: Whether this gateway is driven by ``proxy.yaml`` as a whole and wants
    #: the config object (plus session context) at construction.  Declared as
    #: a capability rather than branched on by name, so the API layer stays
    #: free of per-gateway special cases (``_engine_class`` remains the one
    #: place a name resolves to an implementation).
    #:
    #: Load-bearing on the *management* paths, which resolve their engine from
    #: the state file: without the config a reconcile computes an **empty**
    #: desired state, so ``proxy alias add`` would silently delete every
    #: deployment it was not explicitly told about.
    wants_proxy_config = False

    def __init__(self, state_dir: Path | None = None) -> None:
        super().__init__(state_dir)
        self._autodiscover_config_path = self.state_dir / "autodiscover.yaml"
        # Handle for a process this instance spawned, so a later restart can
        # reap it.  None when the running gateway belongs to another process
        # (the usual case for the CLI talking to a daemonized gateway).
        self._proc: subprocess.Popen | None = None
        # Set only in the process supervising a relay-fronted gateway.
        self._relay: Any = None
        self._handoff_backend_port: int | None = None
        self._draining: list[subprocess.Popen] = []
        # A gateway being started behind the relay, so an interrupted start or
        # handoff stops it instead of orphaning it on its private port.
        self._starting: subprocess.Popen | None = None
        # Detached supervisor only: each gateway generation gets its own
        # rotated log instead of inheriting one stream for the supervisor's life.
        self._gateway_log_files = False

    # -- Configuration ------------------------------------------------------

    def prepare_config(self, endpoints: list, aliases: dict[str, str], *, write: bool = True) -> tuple[Path | None, set[str], set[str]]:
        """Generate — and unless *write* is False, persist — this gateway's config.

        Config generation belongs to the implementation because what a
        gateway's config *is* differs: a rendering of the endpoints sparkrun
        discovered, or a list of desired bindings the gateway resolves itself.
        Computing it in the API layer for one gateway and adapting for the rest
        is exactly the branch this seam exists to avoid.

        Args:
            endpoints: Healthy discovered endpoints.  Meaningful only for
                gateways sparkrun points at what it found; a binding-driven
                gateway ignores them.
            aliases: ``proxy.yaml`` alias -> model-group mapping.
            write: When False, compute everything but touch no files.  A dry
                run still reports which aliases *would* apply, and answering
                that from the same code that renders the real config is what
                keeps the preview honest. Start also previews before stopping
                a previous process, then calls again with write=True only
                after that process exits. Preview must not persist snapshots
                or update a live gateway.

        Returns:
            ``(config_path, aliases_applied, aliases_pending)``; the path is
            ``None`` when *write* is False or the gateway uses no config file.
        """
        raise NotImplementedError

    @property
    def data_plane_authenticated(self) -> bool:
        """Whether reaching the inference port requires a credential.

        Drives the wording of :meth:`_warn_insecure_bind`, and defaults to
        **False** because that is the safe assumption: a gateway that does
        authenticate says so, rather than every gateway being trusted to have
        opted out of the warning by accident.
        """
        return False

    def _restart_proxy(self) -> int | None:
        """Replace the gateway inside its supervisor; implementations own launch."""
        raise NotImplementedError("This gateway does not support supervised restart")

    def _warn_insecure_bind(self) -> None:
        """Warn loudly when binding every interface without an explicit choice.

        Legacy compatibility: with no bind host configured, the proxy keeps the
        historical ``0.0.0.0`` default so existing deployments do not break.
        That exposes every served model to the whole network, so it is said out
        loud on each start — an exposure nobody chose is exactly the one that
        needs announcing.  An explicit bind host silences it, including an
        explicit ``0.0.0.0``.
        """
        if self.host_configured:
            return
        if self.host not in ("0.0.0.0", "::"):
            return

        if self.data_plane_authenticated:
            logger.warning(
                "\n"
                "============================================================\n"
                "  sparkrun proxy: binding %s:%d (ALL network interfaces)\n"
                "  Authentication IS enabled (master key set), but every\n"
                "  discovered inference backend is reachable network-wide.\n"
                "  To restrict exposure, bind to localhost instead:\n"
                "      sparkrun proxy start --host 127.0.0.1\n"
                "  (the chosen bind host is persisted to proxy.yaml)\n"
                "============================================================",
                self.host,
                self.port,
            )
        else:
            logger.warning(
                "\n"
                "============================================================\n"
                "  SECURITY WARNING: sparkrun proxy is binding %s:%d\n"
                "  (ALL network interfaces) with NO authentication.\n"
                "  Every discovered inference backend is exposed UNAUTHENTICATED\n"
                "  to the entire network.\n"
                "\n"
                "  To secure the proxy and silence this warning:\n"
                "    * bind to localhost:   sparkrun proxy start --host 127.0.0.1\n"
                "    * require a token:     sparkrun proxy start --master-key <secret>\n"
                "  (both settings are persisted to proxy.yaml for future runs)\n"
                "============================================================",
                self.host,
                self.port,
            )

    # -- Model management ---------------------------------------------------
    #
    # The surface behind ``sparkrun proxy alias`` / ``sync`` / ``models``.
    # These live on the base class rather than only on the engine that happens
    # to implement them because ``api.proxy`` resolves an engine from the
    # *state file* — so calling a LiteLLM-only method against some other
    # running gateway would be an ``AttributeError`` at the point of use, which
    # is both a worse error and one that surfaces far from its cause.  A
    # gateway that genuinely cannot do one of these says so here, naming itself.

    def discovery_warnings(self) -> tuple[str, ...]:
        """Safe diagnostics for imported deployments needing a routing decision."""
        return ()

    def sync_models(self, endpoints: list, aliases: dict[str, str] | None = None) -> tuple[int, int]:
        """Make the gateway serve exactly *endpoints* (plus *aliases*).

        Returns:
            ``(added, removed)`` model entries relative to the previous config.
        """
        raise NotImplementedError("gateway %r cannot synchronize its model list" % self.gateway_name)

    def sync_aliases(self, aliases: dict[str, str]) -> tuple[int, int]:
        """Apply *aliases* to the gateway, leaving its model set alone.

        Returns:
            ``(added, removed)`` alias entries.
        """
        raise NotImplementedError("gateway %r cannot synchronize aliases" % self.gateway_name)

    def query_models(self) -> tuple[ProxyModel, ...]:
        """Return typed model rows, or raise GatewayQueryError if unavailable."""
        raise GatewayQueryError("gateway %r cannot report its served models" % self.gateway_name)

    def register_loaded_model(
        self,
        recipe: str,
        overrides: dict[str, Any] | None = None,
        cluster: str | None = None,
    ) -> tuple[int, int] | None:
        """Register one successfully-loaded recipe with the gateway.

        ``None`` means the gateway is discovery-driven and the caller should
        perform its ordinary endpoint sync.  A catalog-driven gateway overrides
        this to persist the route needed to adopt the warm endpoint now and
        activate the same workload again after it goes cold.
        """
        return None

    def unregister_loaded_model(self, recipe: str) -> tuple[int, int] | None:
        """Remove a recipe loaded through the proxy command.

        ``None`` has the same discovery-driven meaning as
        :meth:`register_loaded_model`.
        """
        return None

    # -- Process lifecycle --------------------------------------------------

    @property
    def log_path(self) -> Path:
        return self.state_dir / self.log_name

    @property
    def supervisor_log_path(self) -> Path:
        """The detached supervisor's own output (the gateway's is :attr:`log_path`)."""
        return self.state_dir / "supervisor.log"

    def _launch_background(self, cmd: list[str], env: dict[str, str]) -> int | None:
        """Spawn the gateway detached and confirm it survived startup.

        Returns:
            The new PID, or None if the process exited during the grace period.
        """
        self.claim_state_directory()
        # Redirect output to log file so startup errors are visible
        log_path = self.log_path
        _rotate_outgoing_log(log_path)
        log_file = open(log_path, "w")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
        except OSError:
            log_file.close()
            logger.error("Failed to spawn gateway process", exc_info=True)
            return None

        # Wait briefly and verify the process survived startup
        try:
            time.sleep(RESTART_STARTUP_GRACE)
            poll = proc.poll()
            if poll is not None:
                # Process already exited — show error
                try:
                    tail = log_path.read_text()[-2000:]
                except OSError:
                    tail = ""
                logger.error(
                    "Gateway exited immediately (code %d). Log tail:\n%s",
                    poll,
                    tail,
                )
                return None

            self._proc = proc
            return proc.pid
        finally:
            # The child already holds its own duplicate of this fd (Popen
            # dup2'd it before exec), so closing our copy here never affects
            # it — only the long-lived daemon's own fd table, which otherwise
            # leaks one handle per restart.
            log_file.close()

    def _await_exit(self, pid: int, timeout: float) -> bool:
        """Wait for gateway *pid* to exit, reaping it when it is our child.

        A process we spawned stays a zombie until reaped, and
        ``os.kill(pid, 0)`` *succeeds* on a zombie — so PID polling alone
        would burn the whole timeout and then escalate to SIGKILL against a
        process that already exited.  The auto-discover daemon spawns every
        replacement gateway itself, so from its second restart onward this is
        the normal path, not an edge case.
        """
        proc = self._proc
        if proc is not None and proc.pid == pid:
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                return False
            self._proc = None
            return True
        return _wait_for_exit(pid, timeout)

    # -- Make-before-break restarts (relay handoff) --------------------------

    def handoff_settings(self) -> dict[str, Any]:
        """Operator settings for the relay handoff (``gateways.<name>.handoff``).

        Accepts ``relay`` / ``restart`` or a mapping with ``mode``,
        ``ready_timeout_s`` and ``drain_timeout_s``.  Gateways read their own
        settings namespace; the base has none.
        """
        return {}

    def handoff_enabled(self) -> bool:
        """Whether this gateway runs behind the supervisor's relay.

        :data:`HANDOFF_ENV` beats ``proxy.yaml``; it reaches child processes
        (the detached supervisor, a daemon worker), which a setting read in one
        process would not.
        """
        if not self.restart_handoff:
            return False
        override = os.environ.get(HANDOFF_ENV, "").strip()
        settings = {"mode": override} if override else self.handoff_settings()
        return _handoff_mode(settings) == "relay"

    def _handoff_command(self, port: int) -> list[str] | None:
        """Argv that serves this gateway on ``127.0.0.1:<port>``; None when unavailable."""
        raise NotImplementedError("%s declares restart_handoff without _handoff_command" % type(self).__name__)

    def _handoff_env(self) -> dict[str, str]:
        """Environment for a relay-fronted gateway (the caller's by default)."""
        return dict(os.environ)

    def _handoff_rejected(self) -> None:
        """Hook: a replacement never became ready and the old gateway keeps serving.

        A gateway whose config was rewritten for the change restores what the
        old gateway is running, so the files on disk keep describing it.
        """

    def _handoff_committed(self) -> None:
        """Hook: a replacement is serving; drop bookkeeping kept for a rollback."""

    def _spawn_backend(self, port: int) -> subprocess.Popen | None:
        cmd = self._handoff_command(port)
        if cmd is None:
            return None
        log_file = None
        try:
            if self._gateway_log_files:
                # Rotated per generation, as each restart did before the relay
                # (#343): one file for the supervisor's life would grow forever.
                _rotate_outgoing_log(self.log_path)
                log_file = open(self.log_path, "w")
            # Otherwise output goes wherever the supervisor's does (the journal
            # under a unit, the terminal for --foreground).
            return subprocess.Popen(cmd, env=self._handoff_env(), stdout=log_file, stderr=subprocess.STDOUT if log_file else None)
        except OSError:
            logger.error("Failed to spawn gateway process", exc_info=True)
            return None
        finally:
            if log_file is not None:
                log_file.close()

    def _await_backend_ready(self, proc: subprocess.Popen, port: int, timeout: float, *, abort=None) -> bool:
        """Poll the gateway's health path on its private port until it answers.

        False when it exits, the timeout passes, or *abort* returns True.
        """
        import urllib.error
        import urllib.request

        url = "http://127.0.0.1:%d%s" % (port, self.handoff_health_path or "/")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                logger.error("Gateway exited during startup (code %s)", proc.returncode)
                return False
            if abort is not None and abort():
                return False
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    if 200 <= response.status < 300:
                        return True
            except (urllib.error.URLError, OSError, ValueError) as exc:
                # Not listening yet: startup is exactly what this waits out.
                logger.debug("Gateway on port %d not ready yet: %s", port, exc)
            time.sleep(HANDOFF_POLL_INTERVAL)
        logger.error("Gateway did not answer %s within %.0fs", url, timeout)
        return False

    def _start_relay_backend(self, *, abort=None) -> tuple[subprocess.Popen, int] | None:
        """Start a gateway on a fresh private port and wait until it is ready.

        A gateway that exits during startup is retried once on another port,
        since the free-port pick is racy by nature.
        """
        from sparkrun.proxy._relay import free_loopback_port

        timeout = _handoff_timeout(self.handoff_settings(), "ready_timeout_s", HANDOFF_READY_TIMEOUT)
        for attempt in range(2):
            port = free_loopback_port()
            proc = self._spawn_backend(port)
            if proc is None:
                return None
            self._starting = proc
            try:
                ready = self._await_backend_ready(proc, port, timeout, abort=abort)
            except BaseException:
                _stop_process(proc)
                raise
            finally:
                self._starting = None
            if ready:
                return proc, port
            exited = proc.poll() is not None
            _stop_process(proc)
            if not exited or attempt or (abort is not None and abort()):
                return None
            logger.warning("Retrying gateway startup on another private port")
        return None

    def _start_behind_relay(self) -> subprocess.Popen | None:
        """Bind the public port, then start the first gateway behind it.

        Returns the gateway process, or None (nothing left running).
        """
        from sparkrun.proxy._relay import TcpRelay

        relay = TcpRelay(self.host, self.port)
        # A supervisor being replaced (`proxy start --restart`) releases the
        # port during its shutdown, just after its gateway has exited.
        deadline = time.monotonic() + RELAY_BIND_WAIT
        while True:
            try:
                relay.bind()
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    logger.error("Cannot listen on %s:%d: %s", self.host, self.port, exc)
                    return None
                time.sleep(HANDOFF_POLL_INTERVAL)
        started = self._start_relay_backend()
        if started is None:
            relay.close()
            return None
        proc, port = started
        try:
            relay.start(("127.0.0.1", port))
        except RuntimeError:
            logger.error("Gateway relay failed to start", exc_info=True)
            _stop_process(proc)
            relay.close()
            return None
        self._relay = relay
        self._handoff_backend_port = port
        self._proc = proc
        logger.info("Gateway serving on %s:%d through the relay (private port %d)", self.host, self.port, port)
        return proc

    def _handoff_restart(self) -> int | None:
        """Replace the relay-fronted gateway without closing the public port.

        Runs in the supervising process.  The replacement starts beside the
        old gateway and is checked on its private port; only once it answers
        is it recorded and given new connections.  The old one then drains:
        what it is already serving finishes there.  A replacement that never
        answers is discarded and the old gateway simply keeps serving.

        Returns:
            The serving gateway's PID (the old one when the change was
            rejected, with :attr:`restart_rolled_back` set), or None when a
            stop arrived.
        """
        from sparkrun.core.process_identity import process_identity

        self.restart_rolled_back = False
        state = self.get_state() or {}
        instance = state.get("instance_id")
        old = self._proc
        serving_port = self._handoff_backend_port
        self._mark_state(restarting=True, restarter=process_identity())

        def stopped() -> bool:
            from sparkrun.core.operation import CURRENT

            operation = CURRENT.get()
            if operation is not None and operation.cancel.is_set():
                return True  # the daemon cancelled the service running this supervisor
            current = self.get_state()
            return bool(current and current.get("stop_requested"))

        try:
            started = self._start_relay_backend(abort=stopped)
        except BaseException:
            # Interrupted mid-handoff: the old gateway still serves, and a
            # `restarting` record would make cleanup leave it behind.
            self._mark_state(restarting=False)
            raise
        if started is None:
            self._mark_state(restarting=False)
            if stopped():
                logger.info("Proxy stop requested during restart; not switching to a replacement")
                return None
            logger.error("Replacement gateway never became ready; the previous one keeps serving")
            self._handoff_rejected()
            self.restart_rolled_back = True
            return old.pid if old is not None else None

        proc, port = started
        self._handoff_backend_port = port
        if not self._commit_replacement(proc.pid, self._read_autodiscover_pid(), state.get("supervisor") or "env", instance=instance):
            logger.info("Proxy stop requested during restart; stopping replacement PID %d", proc.pid)
            _stop_process(proc)
            self._handoff_backend_port = serving_port
            self._mark_state(restarting=False)
            return None
        self._relay.switch(("127.0.0.1", port))
        self._proc = proc
        if old is not None:
            self._drain(old)
        self._handoff_committed()
        logger.info("Proxy restarted (PID %d) on %s:%d without closing the port", proc.pid, self.host, self.port)
        return proc.pid

    def _drain(self, proc: subprocess.Popen) -> None:
        """Stop *proc* gracefully on a background thread, bounded by the drain timeout.

        SIGTERM makes uvicorn stop accepting and finish the responses it is
        sending; idle keep-alive connections close and their clients
        reconnect, through the relay, to the new gateway.
        """
        timeout = _handoff_timeout(self.handoff_settings(), "drain_timeout_s", HANDOFF_DRAIN_TIMEOUT)
        self._draining.append(proc)

        def drain() -> None:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    logger.warning("Old gateway PID %d still busy after %.0fs; killing it", proc.pid, timeout)
                    proc.kill()
                    proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.warning("Could not stop old gateway PID %d: %s", proc.pid, exc)
            finally:
                if proc in self._draining:
                    self._draining.remove(proc)

        import threading

        threading.Thread(target=drain, name="sparkrun-gateway-drain", daemon=True).start()

    def _complete_restart_request(self, request: str, error: str | None) -> None:
        """Answer restart *request*, keeping any request that arrived meanwhile.

        A second request can land while the first is still being served (a
        handoff takes as long as the new gateway's startup).  Clearing the
        field unconditionally erased it, and its config change, already on
        disk, was then never served: every later sweep saw disk == desired.
        """
        with self._state_lock():
            state = self.get_state()
            if state is None:
                return
            if state.get("restart_requested") == request:
                state["restart_requested"] = None
            state["restart_completed"] = request
            state["restart_error"] = error
            results = dict(state.get("restart_results") or {})
            results[request] = error
            state["restart_results"] = dict(list(results.items())[-RESTART_RESULTS_KEPT:])
            atomic_private_write(self.state_file, yaml.safe_dump(state, default_flow_style=False))

    def _supervisor_spec(self) -> dict[str, Any]:
        """Constructor arguments that rebuild this engine in a detached supervisor."""
        raise NotImplementedError("%s declares restart_handoff without _supervisor_spec" % type(self).__name__)

    def start_detached_supervisor(self, autodiscover_kwargs: dict | None) -> int:
        """Background start for a relay-fronted gateway.

        The relay must outlive this command, so a detached supervisor
        (``python -m sparkrun.proxy.supervise``) runs the foreground path, and
        this waits until it has recorded a serving gateway.  Its output, and
        every gateway generation's, goes to the rotated gateway log.

        Returns:
            0 once the gateway serves, 1 when the supervisor exits first.
        """
        import json

        from sparkrun.core.application_profile import child_environment
        from sparkrun.utils.fs import atomic_private_write

        spec_path = self.state_dir / ("supervisor-start-%s.json" % uuid.uuid4().hex)
        spec = {
            "gateway": self.gateway_name,
            "engine": self._supervisor_spec(),
            "autodiscover": {k: str(v) if isinstance(v, Path) else v for k, v in (autodiscover_kwargs or {}).items()},
        }
        # Holds the master key: owner-only, and the child deletes it on read.
        atomic_private_write(spec_path, json.dumps(spec))
        app_config = self.application_config_path or (autodiscover_kwargs or {}).get("application_config_path")
        env = {**os.environ, **child_environment(config_path=app_config)}
        env.pop(SUPERVISOR_ENV, None)
        # The decision is this process's; a child re-reading settings could
        # reach a different one and never run the relay this waits for.
        env[HANDOFF_ENV] = "relay"
        log_path = self.supervisor_log_path
        _rotate_outgoing_log(log_path)
        with open(log_path, "w") as log_file:
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "sparkrun.proxy.supervise", str(spec_path)],
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=env,
                )
            except OSError:
                spec_path.unlink(missing_ok=True)
                logger.error("Failed to spawn the gateway supervisor", exc_info=True)
                return 1
        self._proc = None
        timeout = _handoff_timeout(self.handoff_settings(), "ready_timeout_s", HANDOFF_READY_TIMEOUT) * 2 + 30
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.get_state() or {}
            controller = state.get("controller") or {}
            if controller.get("pid") == proc.pid and state.get("service_ready") and self.is_running():
                logger.info("Proxy started (PID %s) on %s:%d, supervised by PID %d", state.get("pid"), self.host, self.port, proc.pid)
                logger.info("Log: %s (supervisor: %s)", self.log_path, log_path)
                return 0
            if proc.poll() is not None:
                spec_path.unlink(missing_ok=True)
                tail = "".join(_log_tail(path) for path in (log_path, self.log_path))
                logger.error("Gateway supervisor exited during startup (code %s). Log tail:\n%s", proc.returncode, tail)
                return 1
            time.sleep(HANDOFF_POLL_INTERVAL)
        logger.error("Gateway supervisor PID %d recorded no gateway within %.0fs; stopping it", proc.pid, timeout)
        _stop_process(proc)
        spec_path.unlink(missing_ok=True)
        return 1

    def _close_relay(self) -> None:
        """Stop accepting on the public port and stop every draining gateway."""
        relay, self._relay = self._relay, None
        if relay is not None:
            relay.close()
        for proc in [*self._draining, self._starting]:
            if proc is not None:
                _stop_process(proc)

    # -- Foreground supervision ---------------------------------------------

    def supervise_foreground(self, proc: subprocess.Popen) -> int:
        """Block while the gateway runs, following it across managed restarts.

        The gateway is not always our child for its whole life: a gateway
        whose config changes is replaced by the auto-discover daemon
        (``ProxyEngine._restart_proxy``), and the replacement is the daemon's
        child.  Waiting on *proc* alone returned at the first such restart,
        and the cleanup that followed stopped the daemon and erased the
        replacement's state — leaving a gateway nothing could see or stop, or,
        under a service manager, restarting the whole service on every model
        change.  So when the watched process exits, the state file decides:

        - a replacement was (or is being) recorded: follow it;
        - ``stop_requested``: a deliberate stop, exit 0;
        - anything else: a crash, exit non-zero (so ``Restart=on-failure``
          fires).

        ``KeyboardInterrupt`` (Ctrl-C, or SIGTERM via the CLI's termination
        handlers — what ``systemctl stop`` sends) shuts down in order: the
        daemon first, so it cannot respawn the gateway, then the gateway.

        Returns:
            The exit status for the foreground command.
        """
        from sparkrun.core.coordination import release_reservations

        # The gateway is up; what follows only watches it. Startup ran under
        # the caller's host reservation, which must not outlive it: the unit
        # runs this for the proxy's whole life, and every `run` on the
        # cluster's hosts was refused with ResourceBusy meanwhile.
        release_reservations()
        if getattr(self, "_discovery_control", False) or self._relay is not None:
            # Everything a start does is behind us (the gateway serves,
            # auto-discover is running): what a detached start waits for.
            self._mark_state(service_ready=True)
        supervised = {proc.pid}
        watched = proc.pid
        child: subprocess.Popen | None = proc
        our_supervisor = supervisor_from_env()
        rc: int | None = None
        status = 1
        interrupted = False
        try:
            while True:
                if getattr(self, "_discovery_control", False) or self._relay is not None:
                    from sparkrun.core.operation import CURRENT

                    operation = CURRENT.get()
                    if operation and operation.cancel.is_set():
                        raise KeyboardInterrupt
                    state = self.get_state() or {}
                    if state.get("restart_requested") and not state.get("stop_requested"):
                        request = state["restart_requested"]
                        try:
                            replacement = self._restart_proxy()
                            if not replacement:
                                error = "Gateway restart failed"
                            elif self.restart_rolled_back:
                                error = "Gateway failed to start with the new config; the previous config is being served"
                            else:
                                error = None
                            self._complete_restart_request(request, error)
                            if replacement:
                                watched = replacement
                                supervised.add(replacement)
                                child = self._proc
                        except Exception:
                            logger.error("Gateway restart failed", exc_info=True)
                            self._complete_restart_request(request, "Gateway restart failed")
                    if self._relay is not None and not self._relay.alive:
                        # A supervisor holding the port but forwarding nothing
                        # is worse than one that exits and gets restarted.
                        logger.error("Gateway relay stopped; shutting down")
                        interrupted = True
                        status = 1
                        break
                    if child is not None:
                        try:
                            rc = child.wait(timeout=0.2)
                        except subprocess.TimeoutExpired:
                            continue
                    elif _alive(watched):
                        time.sleep(0.2)
                        continue
                    child = None
                elif child is not None:
                    rc = child.wait()
                    child = None
                else:
                    # Not our child (the daemon spawned it): poll.
                    _wait_for_exit(watched, math.inf)
                    rc = None
                outcome, replacement = self._classify_exit(watched, our_supervisor)
                if outcome == "follow" and replacement is not None:
                    logger.info("Gateway restarted (PID %d -> %d); following", watched, replacement)
                    watched = replacement
                    supervised.add(replacement)
                    continue
                if outcome == "stopped":
                    logger.info("Gateway stopped on request")
                    status = 0
                else:
                    status = exit_status(rc) or 1
                    logger.error("Gateway PID %d exited unexpectedly (status %d)", watched, status)
                break
        except KeyboardInterrupt:
            interrupted = True
            status = 0
        finally:
            with _signals_deferred():
                self._finish_foreground(supervised, watched, child, terminate=interrupted)
        return status

    def _classify_exit(self, pid: int, our_supervisor: dict | None) -> tuple[str, int | None]:
        """Decide why watched *pid* exited: ``follow`` / ``stopped`` / ``crashed``."""
        deadline: float | None = None
        while True:
            state = self.get_state()
            if state is None:
                if self.state_file.exists():
                    # The file is there but unreadable (permissions, EIO, a
                    # truncated/corrupt write) or belongs to another
                    # application — never the shape a deliberate stop leaves,
                    # which unlinks the file via _clear_state.  Reading this
                    # as a clean stop would make `Restart=on-failure` never
                    # fire for a transient read error.
                    logger.error("Gateway state file %s is unreadable; treating exit as a crash", self.state_file)
                    return "crashed", None
                # Cleared by a stop (a failed restart records restart_failed
                # instead, so this is never a crash).
                return "stopped", None
            recorded = _state_pid(state)
            if recorded is not None and recorded != pid:
                # A new record. Follow it when it is our managed restart, not a
                # start someone else made after stopping us.
                if (deadline is not None or state.get("supervisor") == our_supervisor) and _alive(recorded):
                    return "follow", recorded
                # Our own restart's replacement died as soon as it was recorded.
                return ("crashed" if deadline is not None else "stopped"), None
            if state.get("restart_failed"):
                return "crashed", None
            if state.get("stop_requested"):
                # A restart never commits over a recorded stop, so waiting
                # out `restarting` here only turns the stop into a crash.
                return "stopped", None
            if state.get("restarting"):
                now = time.monotonic()
                if deadline is None:
                    deadline = now + REPLACEMENT_WAIT_TIMEOUT
                elif now >= deadline:
                    logger.error("Managed restart of PID %d recorded no replacement within %.0fs", pid, REPLACEMENT_WAIT_TIMEOUT)
                    return "crashed", None
                time.sleep(0.2)
                continue
            if state.get("stop_requested"):
                return "stopped", None
            return "crashed", None

    def _finish_foreground(self, supervised: set[int], watched: int, child: subprocess.Popen | None, *, terminate: bool) -> None:
        """Stop the sidecar, optionally the gateway, and clear state we own.

        State naming a PID we never supervised belongs to whoever started it
        after us and is left alone (the ``_stop_and_wait`` rule).
        """
        state = self.get_state()
        ours = state is not None and _state_pid(state) in supervised
        if ours:
            self.stop_autodiscover()
        # The public port goes first, so nothing new is accepted for a gateway
        # that is about to go away; gateways still draining go with it.
        self._close_relay()
        if terminate and _alive(watched):
            self._terminate_gateway(watched, child)
        if ours and _state_pid(self.get_state() or {}) in supervised:
            # A restart still in flight owns the record and clears it itself;
            # deleting it here would read to that restart as removed from
            # outside, and it would start a gateway the user just stopped.
            self._clear_state(unless_restarting=True)

    def _terminate_gateway(self, pid: int, child: subprocess.Popen | None) -> None:
        """SIGTERM *pid*, escalating to SIGKILL after :data:`RESTART_EXIT_TIMEOUT`."""
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        if child is not None and child.pid == pid:
            try:
                child.wait(timeout=RESTART_EXIT_TIMEOUT)
                return
            except subprocess.TimeoutExpired:
                pass
        elif _wait_for_exit(pid, RESTART_EXIT_TIMEOUT):
            return
        logger.warning("Gateway PID %d did not exit within %.0fs; sending SIGKILL", pid, RESTART_EXIT_TIMEOUT)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        if child is not None and child.pid == pid:
            child.wait()
        else:
            _wait_for_exit(pid, 5.0)

    # -- Auto-discovery sidecar --------------------------------------------

    def start_autodiscover(
        self,
        proxy_pid: int,
        interval: int = 30,
        removal_grace_sweeps: int = 2,
        host_list: list[str] | None = None,
        ssh_kwargs: dict | None = None,
        cache_dir: str | None = None,
        application_config_path: str | Path | None = None,
        cluster: str | None = None,
        backend: str = "process",
        scope_source: str = "session",
        initial_endpoints: list[dict] | None = None,
    ) -> int | None:
        """Spawn the gateway-neutral endpoint-discovery sidecar.

        The child resolves the gateway recorded in :attr:`state_file` on each
        reconciliation through :func:`sparkrun.api.proxy.sync`; it does not
        instantiate a particular gateway implementation itself.  That is also
        why the config it is handed no longer carries the master key: the
        credential belongs to whichever engine the state file names.

        Returns:
            PID of the auto-discover process, or ``None`` on failure.
        """
        self.claim_state_directory()
        from sparkrun.core.application_profile import child_environment
        from sparkrun.core.config import resolve_config_path

        from sparkrun.proxy.discovery_service import DiscoverySession

        application_config_path = application_config_path or resolve_config_path()
        child_env = child_environment(config_path=application_config_path)
        cfg: dict[str, Any] = {
            "proxy_pid": proxy_pid,
            "gateway": self.gateway_name,
            "state_dir": str(self.state_dir),
            "interval": interval,
            "removal_grace_sweeps": removal_grace_sweeps,
        }
        if host_list:
            cfg["host_list"] = host_list
        if ssh_kwargs is not None:
            cfg["ssh_kwargs"] = ssh_kwargs
        if cache_dir:
            cfg["cache_dir"] = cache_dir
        if cluster:
            # Re-resolved by the daemon so its sweeps reach the hosts through
            # the cluster's executor/transport, not just its SSH user.
            cfg["cluster"] = cluster

        self.state_dir.mkdir(parents=True, exist_ok=True)
        _restrict_dir_permissions(self.state_dir)
        # The config names hosts and SSH parameters, so create it owner-only
        # (no default-umask window) and refuse to follow a symlink at the target.
        fd = open_private_write(self._autodiscover_config_path)
        with os.fdopen(fd, "w") as stream:
            yaml.safe_dump(cfg, stream, default_flow_style=False)
        _restrict_file_permissions(self._autodiscover_config_path)

        cfg.update(
            backend=backend,
            scope_source=scope_source,
            initial_endpoints=initial_endpoints or [],
            instance_id=(self.get_state() or {}).get("instance_id"),
            application_config_path=str(application_config_path),
        )
        session = DiscoverySession(self.state_dir)
        record = session.prepare(cfg)
        cfg["generation"] = record["generation"]
        atomic_private_write(self._autodiscover_config_path, yaml.safe_dump(cfg))
        if backend == "daemon":
            from sparkrun.core.config import SparkrunConfig
            from sparkrun.daemon.state import Binding
            from sparkrun.daemon.client import Client
            from sparkrun.daemon.management import ensure_daemon

            binding = Binding.from_config(SparkrunConfig(application_config_path))
            try:
                ensure_daemon(binding)
                Client(binding=binding).call("proxy.discovery.ensure", {"generation": record["generation"]})
            except BaseException:
                session.stop(generation=record["generation"])
                raise
            self._discovery_control = True
            from sparkrun.core.process_identity import process_identity

            self._mark_state(controller=process_identity())
            return None

        log_path = self.state_dir / "autodiscover.log"
        _rotate_outgoing_log(log_path)
        log_file = open(log_path, "w")
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "sparkrun.proxy.autodiscover", str(self._autodiscover_config_path)],
                env={**os.environ, **child_env},
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except Exception:
            session.stop(generation=record["generation"])
            logger.warning("Failed to start auto-discover process", exc_info=True)
            return None
        finally:
            log_file.close()

        logger.info(
            "Auto-discover started (PID %d), gateway=%s, interval=%ds, log=%s",
            proc.pid,
            self.gateway_name,
            interval,
            log_path,
        )
        return proc.pid

    def stop_autodiscover(self) -> None:
        """Stop the background auto-discovery process if running."""
        from sparkrun.proxy.discovery_service import DiscoverySession
        from sparkrun.core.process_identity import alive

        record = DiscoverySession(self.state_dir).stop()
        if record and record["descriptor"]["backend"] == "daemon":
            from sparkrun.core.config import SparkrunConfig
            from sparkrun.daemon.state import Binding
            from sparkrun.daemon.jobs import JobStore
            from sparkrun.daemon.proxy import cancel_job

            config = SparkrunConfig(record["descriptor"]["application_config_path"])
            cancel_job(JobStore.from_config(Binding.from_config(config).directory, config), record["job_id"])
            return
        if record and record["process"] and not alive(record["process"]):
            return
        autodiscover_pid = (record["process"] or {}).get("pid") if record else self._read_autodiscover_pid()
        if autodiscover_pid is None:
            return
        try:
            os.kill(autodiscover_pid, signal.SIGTERM)
            logger.info("Sent SIGTERM to auto-discover PID %d", autodiscover_pid)
        except ProcessLookupError:
            logger.debug("Auto-discover PID %d already gone", autodiscover_pid)
        except PermissionError:
            logger.warning("Permission denied stopping auto-discover PID %d", autodiscover_pid)
        self._autodiscover_config_path.unlink(missing_ok=True)

    def _before_stop(self) -> None:
        """Hook run before the gateway is signalled.

        Stops the shared discovery sidecar (it monitors the gateway PID anyway,
        but an explicit stop is cleaner).  A gateway with its own out-of-band
        state extends this rather than overriding :meth:`stop`.
        """
        self.stop_autodiscover()

    def stop(self, dry_run: bool = False) -> bool:
        """Stop the running gateway (SIGTERM via PID).

        Returns:
            True if a process was stopped.
        """
        pid = self._read_pid()
        if pid is None:
            # Between a managed restart's SIGTERM and its replacement there is
            # no live PID, but the restart is still going to start one.
            if self._restart_in_flight():
                if dry_run:
                    logger.info("[dry-run] Would stop the proxy restart in progress")
                    return True
                self._mark_state(stop_requested=True)
                self._before_stop()
                logger.info("Proxy restart in progress; recorded the stop so no replacement starts")
                return True
            logger.info("No proxy PID found in state file")
            return False

        if dry_run:
            logger.info("[dry-run] Would send SIGTERM to PID %d", pid)
            return True

        # Record intent first: a foreground supervisor watching this PID reads
        # it to report a deliberate stop rather than a crash (which a service
        # manager would answer by restarting the gateway).
        self._mark_state(stop_requested=True)
        self._before_stop()

        try:
            os.kill(pid, signal.SIGTERM)
            logger.info("Sent SIGTERM to proxy PID %d", pid)
            # Reap it *only* if we spawned it, so it does not linger as a
            # zombie (which still answers os.kill(pid, 0) and reads as
            # running).  Never block on a gateway owned by another process —
            # `sparkrun proxy stop` must stay instant.
            timeout = RESTART_EXIT_TIMEOUT if self._proc is not None and self._proc.pid == pid else 0.0
            if self._await_exit(pid, timeout):
                self._clear_state(unless_restarting=True)
            # Keep the PID while shutdown is pending, including on timeout.
            # A later start must not lose track of a process holding resources.
            return True
        except ProcessLookupError:
            logger.info("Proxy PID %d not running (stale state)", pid)
            self._clear_state(unless_restarting=True)
            return False
        except PermissionError:
            logger.error("Permission denied sending signal to PID %d", pid)
            # Nothing was stopped: a stale intent would make a later crash
            # read as a requested stop.
            self._mark_state(stop_requested=False)
            return False

    def _restart_in_flight(self) -> bool:
        """Whether a managed restart has signalled the gateway and not yet resolved."""
        return _restart_pending(self.get_state())

    def is_running(self) -> bool:
        """Check if the gateway process is alive."""
        pid = self._read_pid()
        if pid is None:
            return False
        return process_exists(pid)

    # -- State file ---------------------------------------------------------

    def _state_payload(self) -> dict[str, Any]:
        """Implementation-specific state fields (host, port, master key, …)."""
        return {}

    def _save_state(self, pid: int, autodiscover_pid: int | None = None, *, supervisor: Any = "env") -> None:
        """Save gateway state to disk.

        The state file can contain the master key, so it is written with
        owner-only (0o600) permissions and its parent dir is restricted to
        0o700 — mirroring ``arena.auth.save_refresh_token``.

        *supervisor* is the record to store; the default derives it from
        :data:`SUPERVISOR_ENV`.  A restart passes the previous record instead,
        because the process doing it (a CLI ``proxy alias add``) may not be
        the supervised one.
        """
        state = self._build_state(pid, autodiscover_pid, supervisor)
        with self._state_lock():
            atomic_private_write(self.state_file, yaml.safe_dump(state, default_flow_style=False))

    def _commit_replacement(self, pid: int, autodiscover_pid: int | None, supervisor: Any, *, instance: Any = _NOT_A_RESTART) -> bool:
        """Record a restart's replacement unless a stop arrived meanwhile.

        Checked under the state lock, so a ``proxy stop`` (which records
        ``stop_requested`` and, while a restart is in flight, leaves the
        record for it) either lands before this and wins, or lands after and
        stops *this* process.  Returns False when the replacement must not be
        kept.

        With *instance* (the ``instance_id`` the restart began from, ``None``
        for a record that predates it), a record from another start (a
        different instance) also refuses, and a missing record does not:
        nothing in sparkrun removes a record under a restart, so it was removed
        from outside, and refusing would leave the port unserved (issue #348).
        Without it, a missing record refuses.
        """
        state = self._build_state(pid, autodiscover_pid, supervisor)
        with self._state_lock():
            current = self.get_state()
            if current is None:
                if instance is _NOT_A_RESTART:
                    return False
                logger.warning("Proxy state was removed during the restart; recording the replacement anyway")
                if instance is not None:
                    # Discovery follows the gateway by instance; a new one
                    # reads as "replaced" and ends model sync silently.
                    state["instance_id"] = instance
                atomic_private_write(self.state_file, yaml.safe_dump(state, default_flow_style=False))
                return True
            if current.get("stop_requested"):
                return False
            if instance not in (_NOT_A_RESTART, None) and current.get("instance_id") not in (None, instance):
                return False
            for key in ("instance_id", "controller", "service_job", "service_ready", *_RESTART_HANDSHAKE_KEYS):
                if key in current:
                    state[key] = current[key]
            atomic_private_write(self.state_file, yaml.safe_dump(state, default_flow_style=False))
            return True

    def _build_state(self, pid: int, autodiscover_pid: int | None, supervisor: Any) -> dict[str, Any]:
        import datetime

        self.claim_state_directory()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _restrict_dir_permissions(self.state_dir)
        from sparkrun.core.process_identity import process_identity
        from sparkrun.core.operation import CURRENT

        state: dict[str, Any] = {"pid": pid, "process": process_identity(pid), "instance_id": uuid.uuid4().hex}
        operation = CURRENT.get()
        if getattr(self, "_discovery_control", False) or self._relay is not None:
            # Under the relay only this process can replace the gateway (it
            # owns the public port), so restarts requested elsewhere come here
            # through the restart_requested handshake.
            state["controller"] = process_identity()
            if operation and operation.via_daemon:
                state["service_job"] = operation.id
        state.update(self._state_payload())
        if self._relay is not None:
            state["handoff"] = "relay"
            state["backend_port"] = self._handoff_backend_port
        # Which gateway implementation owns this process.  Management paths
        # (stop / status / sync) read it back so they act on what is *running*
        # rather than on what is currently configured.
        state["gateway"] = self.gateway_name
        state["distribution"] = get_application_profile().id
        state["started_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        if autodiscover_pid is not None:
            state["autodiscover_pid"] = autodiscover_pid
        if supervisor == "env":
            supervisor = supervisor_from_env()
        if supervisor:
            state["supervisor"] = supervisor
        boot = _boot_id()
        if boot:
            state["boot_id"] = boot
        return state

    def _mark_state(self, **fields: Any) -> None:
        """Merge *fields* into the existing state record (no-op without one).

        Used to record *intent* before a gateway is signalled, so whoever is
        watching the process can tell why it exited: ``stop_requested`` (a
        deliberate stop) versus ``restarting`` (a managed restart that will
        record a replacement).  An exit with neither is a crash.
        """
        with self._state_lock():
            state = self.get_state()
            if state is None:
                return
            state.update(fields)
            atomic_private_write(self.state_file, yaml.safe_dump(state, default_flow_style=False))

    def update_autodiscover_pid(self, autodiscover_pid: int) -> None:
        """Record the auto-discover PID in state (call after start)."""
        self._mark_state(autodiscover_pid=autodiscover_pid)

    def _clear_state(self, *, expected_pid=None, expected_instance=None, unless_restarting: bool = False) -> None:
        """Remove state, optionally only for the generation a caller stopped.

        *unless_restarting* leaves a record a managed restart is replacing:
        that restart owns it until it commits or aborts, and reads a missing
        record as removed from outside, not as a stop (issue #348).
        """
        with self._state_lock():
            state = self.get_state()
            if state is None:
                return
            if expected_pid is not None and _state_pid(state) != expected_pid:
                return
            if expected_instance is not None and state.get("instance_id") != expected_instance:
                return
            if unless_restarting and _restart_pending(state):
                return
            self.state_file.unlink(missing_ok=True)


__all__ = [
    "RESTART_EXIT_TIMEOUT",
    "RESTART_STARTUP_GRACE",
    "GatewayOperationError",
    "GatewayState",
    "GatewaySupervisor",
    "_is_zombie",
    "_restrict_dir_permissions",
    "_restrict_file_permissions",
    "_wait_for_exit",
]
