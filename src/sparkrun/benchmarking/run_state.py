"""Resumable benchmark run state.

Persists benchmark progress in ``~/.cache/sparkrun/benchmarks/<benchmark_id>/``
so that interrupted runs can be resumed with ``sparkrun benchmark resume <id>``.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from sparkrun.core.config import resolve_sparkrun_cache_dir

logger = logging.getLogger(__name__)

DEFAULT_BENCHMARK_TIMEOUT = 14400


class BenchmarkStateError(ValueError):
    """Existing benchmark state cannot safely be resumed or replaced implicitly."""


def _validate_state_data(data, benchmark_id):
    if not isinstance(data, dict) or not data:
        raise ValueError("State must be a nonempty mapping")
    if type(data.get("schema_version", 1)) is not int or data.get("schema_version", 1) != 1:
        raise ValueError("Unsupported benchmark state schema version")
    if data.get("benchmark_id") != benchmark_id:
        raise ValueError("Benchmark ID does not match its directory")
    for key in ("benchmark_id", "cluster_id", "recipe_qualified_name", "framework", "intent_id", "created_at", "updated_at"):
        if key in data and not isinstance(data[key], str):
            raise ValueError("%s must be a string" % key)
    for key in ("profile", "api_key_env"):
        if data.get(key) is not None and not isinstance(data[key], str):
            raise ValueError("%s must be a string or None" % key)
    if data.get("measurement_spec") is not None and not isinstance(data["measurement_spec"], dict):
        raise ValueError("measurement_spec must be a mapping or None")
    for key in ("base_args", "extras"):
        value = data.get(key, {})
        if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
            raise ValueError("%s must be a mapping with string keys" % key)
    for key in ("schedule", "sessions"):
        value = data.get(key, [])
        if not isinstance(value, list) or any(not isinstance(v, dict) for v in value):
            raise ValueError("%s must be a list of mappings" % key)
    hosts = data.get("host_list", [])
    if not isinstance(hosts, list) or any(not isinstance(h, str) or not h for h in hosts):
        raise ValueError("host_list must contain nonempty strings")
    for key in ("completed_indices", "failed_indices"):
        values = data.get(key, [])
        if not isinstance(values, list) or any(type(i) is not int or i < 0 or i >= len(data.get("schedule", [])) for i in values):
            raise ValueError("%s must contain valid task indices" % key)
    for key in ("crash_count", "session_count"):
        if type(data.get(key, 0)) is not int or data.get(key, 0) < 0:
            raise ValueError("%s must be a nonnegative integer" % key)
    if data.get("timeout") is not None and (type(data["timeout"]) is not int or data["timeout"] <= 0):
        raise ValueError("timeout must be a positive integer or None")
    if type(data.get("api_key_required", False)) is not bool:
        raise ValueError("api_key_required must be a boolean")
    if type(data.get("exit_on_first_fail", False)) is not bool:
        raise ValueError("exit_on_first_fail must be a boolean")


LOCK_FILE_NAME = "run.lock"

# A benchmark holds its state directory for the whole sweep, which for a large
# schedule is legitimately many hours — far longer than a launch's pending-op
# lock, hence a separate ceiling rather than reusing
# ``pending_ops.LOCK_MAX_AGE_SECONDS``.  Its only job is to eventually release
# a directory whose owner died in a way that skipped cleanup (SIGKILL, power
# loss) *and* whose PID we cannot evaluate because it belonged to another host.
LOCK_MAX_AGE_SECONDS = 72 * 60 * 60  # 72 hours

# Lock payload version.  Version 1 payloads (no ``lock_version``) are the
# legacy pid/host/started_at shape and keep their original staleness rules.
LOCK_VERSION = 2
LOCK_RECLAIM_FILE_NAME = LOCK_FILE_NAME + ".reclaim"

# A holder refreshes the lock file's mtime on this cadence.  A foreign-host
# v2 lock whose heartbeat is older than the stale ceiling is reclaimed without
# being able to probe the remote PID.  The interval leaves several missed
# beats of tolerance before reclaim.
LOCK_HEARTBEAT_INTERVAL_SECONDS = 30
LOCK_HEARTBEAT_STALE_SECONDS = 15 * 60

# In-process serialization for reclaim: flock on the guard also excludes other
# processes, but Windows byte-range locks are per-process and threads would
# otherwise both observe the same stale lock.
_RECLAIM_SERIAL_LOCK = threading.Lock()


def _read_boot_id() -> str | None:
    """Return this machine's boot ID, or ``None`` when procfs is unavailable."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _read_process_starttime(pid: int) -> int | None:
    """Return ``/proc/<pid>/stat`` field 22 (process start time), or ``None``."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        raw = Path("/proc/%d/stat" % pid).read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        # Field 2 (comm) is parenthesized and may contain spaces or ``)``;
        # split after the last ``)``.  The remainder begins with field 3, so
        # field 22 is index 19.
        fields = raw.rsplit(")", 1)[1].split()
        return int(fields[19])
    except (IndexError, ValueError):
        return None


def _read_process_cmdline_sha256(pid: int) -> str | None:
    """Return the SHA-256 digest of ``/proc/<pid>/cmdline`` bytes, or ``None``."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        raw = Path("/proc/%d/cmdline" % pid).read_bytes()
    except OSError:
        return None
    return hashlib.sha256(raw).hexdigest()


def _process_identity(pid: int) -> dict[str, Any]:
    """Process-boot identity fields recorded in a v2 lock payload."""
    return {
        "boot_id": _read_boot_id(),
        "pid_starttime": _read_process_starttime(pid),
        "cmdline_sha256": _read_process_cmdline_sha256(pid),
    }


def _numeric_timestamp(value: Any) -> float | None:
    """Return *value* as a timestamp when it is a real number, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _lock_payload(
    benchmark_id: str,
    *,
    pid: int,
    host: str,
    token: str,
    identity: dict[str, Any],
    now: float | None = None,
) -> dict[str, Any]:
    """Build a v2 lock payload, preserving the legacy fields older readers use."""
    timestamp = time.time() if now is None else now
    return {
        "lock_version": LOCK_VERSION,
        "benchmark_id": benchmark_id,
        "pid": pid,
        "host": host,
        "started_at": timestamp,
        "heartbeat_at": timestamp,
        "token": token,
        "boot_id": identity.get("boot_id"),
        "pid_starttime": identity.get("pid_starttime"),
        "cmdline_sha256": identity.get("cmdline_sha256"),
    }


def _read_lock_info(lock_path: Path) -> tuple[bool, dict[str, Any], float | None]:
    """Return ``(exists, info, mtime)`` for a lock file.

    Unreadable or malformed content comes back as an empty mapping so the
    staleness check reclaims it as a corrupt lock.
    """
    try:
        stat = lock_path.stat()
    except FileNotFoundError:
        return False, {}, None
    except OSError:
        return True, {}, None
    try:
        info = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    if not isinstance(info, dict):
        info = {}
    return True, info, stat.st_mtime


def _create_lock_file_exclusive(lock_path: Path, data: bytes) -> str:
    """Fallback exclusive create for filesystems that cannot hard-link."""
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return "exists"
    except OSError:
        logger.debug("Could not create benchmark state lock at %s", lock_path, exc_info=True)
        return "unavailable"
    written = False
    try:
        offset = 0
        while offset < len(data):
            offset += os.write(fd, data[offset:])
        written = True
    except OSError:
        logger.debug("Could not write benchmark state lock at %s", lock_path, exc_info=True)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if not written:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            logger.debug("Could not remove failed benchmark state lock at %s", lock_path, exc_info=True)
        return "unavailable"
    return "created"


def _create_lock_file(lock_path: Path, payload: str) -> str:
    """Atomically publish *lock_path* with a complete *payload*.

    Readers never observe an empty or partial lock because the payload is
    written to a private temporary file and linked into place atomically.
    Returns ``"created"``, ``"exists"``, or ``"unavailable"``; the latter
    keeps the historical behavior that an unwritable cache does not block a
    benchmark, because the lock is a concurrency guard rather than a
    correctness gate for a single run.
    """
    from sparkrun.utils.fs import atomic_private_write

    try:
        published = atomic_private_write(lock_path, payload, overwrite=False)
    except OSError:
        logger.debug("Could not atomically publish benchmark lock at %s; falling back", lock_path, exc_info=True)
        return _create_lock_file_exclusive(lock_path, payload.encode("utf-8"))
    return "created" if published else "exists"


def _lock_is_owned(info: dict[str, Any], *, token: str | None, pid: int, host: str) -> bool:
    """Return ``True`` when *info* carries this holder's full identity."""
    return bool(token) and info.get("token") == token and info.get("pid") == pid and info.get("host") == host


def _release_lock_file(lock_path: Path, *, token: str, pid: int, host: str) -> None:
    """Unlink *lock_path* only while it still carries our token/pid/host."""
    exists, current, _mtime = _read_lock_info(lock_path)
    if not exists or not _lock_is_owned(current, token=token, pid=pid, host=host):
        return
    try:
        lock_path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Could not remove benchmark state lock at %s", lock_path, exc_info=True)


def _heartbeat_lock(lock_path: Path, *, token: str, pid: int, host: str) -> bool:
    """Refresh a lock's mtime while it is ours; return ``False`` once it is not."""
    exists, current, _mtime = _read_lock_info(lock_path)
    if not exists or not _lock_is_owned(current, token=token, pid=pid, host=host):
        return False
    try:
        os.utime(lock_path, None)
    except OSError:
        logger.debug("Could not refresh benchmark state lock heartbeat at %s", lock_path, exc_info=True)
    return True


def _unlink_if_still_stale(lock_path: Path, expected: dict[str, Any]) -> bool:
    """Remove a stale lock only if it is still the same stale incarnation."""
    exists, current, mtime = _read_lock_info(lock_path)
    if not exists:
        return False
    if current != expected or not _lock_is_stale(current, lock_mtime=mtime):
        return False
    try:
        lock_path.unlink()
    except FileNotFoundError:
        return False
    except OSError:
        logger.debug("Could not remove stale benchmark state lock at %s", lock_path, exc_info=True)
        return False
    return True


def _try_lock_fd(fd: int) -> bool:
    """Take a non-blocking exclusive lock on *fd*; return ``False`` on contention."""
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                return False
            raise
        return True
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN}:
            return False
        raise
    return True


def _unlock_fd(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def _same_file(fd: int, path: Path) -> bool:
    """Return ``True`` when *fd* still refers to the file currently at *path*."""
    try:
        fd_stat = os.fstat(fd)
        path_stat = path.stat()
    except OSError:
        return False
    return (fd_stat.st_dev, fd_stat.st_ino) == (path_stat.st_dev, path_stat.st_ino)


def _write_guard_fd(fd: int, data: bytes) -> bool:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        offset = 0
        while offset < len(data):
            offset += os.write(fd, data[offset:])
        return True
    except OSError:
        logger.debug("Could not write benchmark reclaim guard", exc_info=True)
        return False


@dataclass
class _ReclaimGuard:
    """Short-lived, OS-locked guard serializing stale-lock reclamation."""

    path: Path
    fd: int
    token: str
    pid: int
    host: str

    def release(self) -> None:
        try:
            # POSIX can unlink the guard while still holding its lock; other
            # platforms leave the file for the next holder to overwrite.
            if os.name != "nt" and _same_file(self.fd, self.path):
                exists, current, _mtime = _read_lock_info(self.path)
                if exists and _lock_is_owned(current, token=self.token, pid=self.pid, host=self.host):
                    try:
                        self.path.unlink(missing_ok=True)
                    except OSError:
                        logger.debug("Could not remove benchmark reclaim guard at %s", self.path, exc_info=True)
        finally:
            _unlock_fd(self.fd)
            try:
                os.close(self.fd)
            except OSError:
                pass


def _acquire_reclaim_guard(
    guard_path: Path,
    *,
    benchmark_id: str,
    pid: int,
    host: str,
    identity: dict[str, Any],
) -> _ReclaimGuard | None:
    """Acquire the reclaim guard, or return ``None`` if another live holder has it.

    The guard file is created exclusively and protected by an OS advisory
    lock.  A guard left behind by a crashed reclaimer has no live lock, so the
    next reclaimer acquires the lock, overwrites the payload in place, and
    proceeds without racing an unlink against a successor.
    """
    token = uuid.uuid4().hex
    data = json.dumps(_lock_payload(benchmark_id, pid=pid, host=host, token=token, identity=identity)).encode("utf-8")
    open_flags = getattr(os, "O_BINARY", 0)
    for _attempt in range(8):
        created = False
        try:
            fd = os.open(guard_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | open_flags, 0o600)
            created = True
        except FileExistsError:
            try:
                fd = os.open(guard_path, os.O_RDWR | open_flags)
            except FileNotFoundError:
                continue
            except OSError:
                logger.debug("Could not open benchmark reclaim guard at %s", guard_path, exc_info=True)
                return None
        except OSError:
            logger.debug("Could not create benchmark reclaim guard at %s", guard_path, exc_info=True)
            return None
        keep = False
        try:
            if not _try_lock_fd(fd):
                return None
            if not _same_file(fd, guard_path):
                continue
            if not _write_guard_fd(fd, data):
                if created:
                    try:
                        guard_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                return None
            keep = True
            return _ReclaimGuard(guard_path, fd, token, pid, host)
        finally:
            if not keep:
                _unlock_fd(fd)
                try:
                    os.close(fd)
                except OSError:
                    pass
    return None


def _reclaim_stale_lock(
    benchmark_id: str,
    *,
    lock_path: Path,
    guard_path: Path,
    payload: str,
    pid: int,
    host: str,
    identity: dict[str, Any],
) -> str:
    """Serialize stale-lock reclamation and return the main lock creation status.

    The short-lived guard excludes concurrent reclaimers; the lock is re-read
    and re-checked for staleness while holding it, so a fresh lock created
    after the caller's first check is never unlinked.
    """
    with _RECLAIM_SERIAL_LOCK:
        attempts = 20
        guard: _ReclaimGuard | None = None
        for attempt in range(attempts):
            guard = _acquire_reclaim_guard(
                guard_path,
                benchmark_id=benchmark_id,
                pid=pid,
                host=host,
                identity=identity,
            )
            if guard is not None:
                break
            # Another reclaimer holds the guard.  If it has already published
            # a fresh holder, name that holder; otherwise wait briefly for it.
            exists, held, held_mtime = _read_lock_info(lock_path)
            if exists and not _lock_is_stale(held, lock_mtime=held_mtime):
                raise StateDirLocked(benchmark_id, held)
            if attempt < attempts - 1:
                time.sleep(0.02)
                continue
            if exists:
                raise StateDirLocked(benchmark_id, held)
            _gexists, guard_info, _gmtime = _read_lock_info(guard_path)
            raise StateDirLocked(benchmark_id, guard_info)
        if guard is None:  # pragma: no cover - loop raises on exhaustion
            raise StateDirLocked(benchmark_id, {})
        try:
            exists, held, held_mtime = _read_lock_info(lock_path)
            if exists:
                if not _lock_is_stale(held, lock_mtime=held_mtime):
                    raise StateDirLocked(benchmark_id, held)
                if not _unlink_if_still_stale(lock_path, held):
                    exists, held, _mtime = _read_lock_info(lock_path)
                    raise StateDirLocked(benchmark_id, held if exists else {})
            status = _create_lock_file(lock_path, payload)
            if status == "exists":
                exists, held, _mtime = _read_lock_info(lock_path)
                raise StateDirLocked(benchmark_id, held if exists else {})
            return status
        finally:
            guard.release()


def _now_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def canonical_host_key(hosts: "list[str] | tuple[str, ...] | None") -> str:
    """Canonical, order-independent digest input for a host set.

    Sorted so that host ordering — which placement may vary without changing
    *what was measured* — never moves the digest.  Returns ``""`` for an empty
    or absent host set, which is what keeps the legacy no-hosts call shape
    hashing exactly as it did.
    """
    if not hosts:
        return ""
    return "\0".join(sorted(str(h) for h in hosts))


def derive_benchmark_id(
    cluster_id: str,
    framework: str,
    profile: str | None,
    base_args: dict[str, Any],
    schedule: list[dict[str, Any]] | None,
    recipe_fingerprint: str | None = None,
    hosts: "list[str] | tuple[str, ...] | None" = None,
) -> str:
    """Stable ID derived from canonical-JSON of inputs. Returns ``'bench_<12hex>'``.

    Benchmark identity follows the recipe *intent* (port, parallelism, runtime,
    model, served-model-name), **not** per-launch placement. The cluster_id is
    parsed via :func:`parse_cluster_id` and only its intent half is hashed, so a
    benchmark resumes successfully across relaunches that produce a fresh
    placement token but represent the same logical workload.

    ``hosts`` is the *measured node set*, and it is hashed separately from — and
    for the opposite reason to — the discarded placement token.  The two are
    easy to conflate but are not the same thing: ``api.run`` mints a **random**
    placement token per launch, so hashing that would break resume across
    relaunches; a host set is stable, and a run against different nodes is a
    different measurement.  Dropping both is what let two concurrent per-node
    runs share one state directory and silently serve one node's cached results
    as the other's (issue #267) — invisible in the output, and it read as "these
    nodes perform identically", which is a conclusion someone acts on.  Pass the
    *resolved* host list (what actually ran), not the candidate set.

    ``recipe_fingerprint`` extends the identity to the recipe's *content*
    (declared serve configuration + user overrides): two recipes that share an
    intent — same model, port, parallelism — but differ in a serve argument
    (e.g. ``--speculative-config``) are different workloads and must never
    resume into each other's results.  Obtain it from
    :func:`sparkrun.benchmarking.metadata.benchmark_recipe_fingerprint`,
    which excludes credential fields from the shared fingerprint of declared
    configuration. Resolved artifacts and placement remain excluded, keeping
    it stable across relaunches of the same logical workload.

    Malformed (legacy) cluster_ids that do not parse fall back to hashing the
    full string verbatim — they will not match a relaunch, but they also won't
    crash old callers.
    """
    from sparkrun.orchestration.job_metadata import parse_cluster_id

    try:
        intent_id, _placement_token = parse_cluster_id(cluster_id)
        identity = intent_id
    except (ValueError, TypeError):
        logger.debug(
            "derive_benchmark_id: cluster_id %r does not parse; hashing verbatim — benchmark will not be resumable across relaunches",
            cluster_id,
        )
        identity = cluster_id

    payload = {
        "intent_id": identity,
        "framework": framework,
        "profile": profile,
        "base_args": base_args,
        "schedule": schedule,
    }
    if recipe_fingerprint is not None:
        payload["recipe_fingerprint"] = recipe_fingerprint
    if host_key := canonical_host_key(hosts):
        payload["hosts"] = host_key
    from sparkrun.benchmarking.metadata import public_benchmark_data

    raw = json.dumps(public_benchmark_data(payload), sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return "bench_%s" % digest


class StateDirLocked(RuntimeError):
    """Raised when another live run already owns a benchmark state directory.

    Carries the holder's ``pid`` / ``host`` / ``started_at`` so the caller can
    say *who* holds it rather than only that something does.
    """

    def __init__(self, benchmark_id: str, info: dict[str, Any]) -> None:
        self.benchmark_id = benchmark_id
        self.info = info
        super().__init__(
            "benchmark state directory %s is held by pid %s on %s" % (benchmark_id, info.get("pid", "?"), info.get("host") or "?")
        )


def _state_dir_for(benchmark_id: str, cache_dir: str | None = None) -> Path:
    return resolve_sparkrun_cache_dir(cache_dir) / "benchmarks" / benchmark_id


def _local_v2_lock_is_stale(info: dict[str, Any], is_pid_alive) -> bool:
    """Check a same-host v2 lock against live PID and process identity."""
    pid = info.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or not is_pid_alive(pid):
        return True

    recorded_boot_id = info.get("boot_id")
    if isinstance(recorded_boot_id, str) and recorded_boot_id:
        current_boot_id = _read_boot_id()
        if current_boot_id is not None and current_boot_id != recorded_boot_id:
            return True

    recorded_starttime = info.get("pid_starttime")
    if isinstance(recorded_starttime, int) and not isinstance(recorded_starttime, bool):
        current_starttime = _read_process_starttime(pid)
        if current_starttime is not None and current_starttime != recorded_starttime:
            return True

    recorded_cmdline = info.get("cmdline_sha256")
    if isinstance(recorded_cmdline, str) and recorded_cmdline:
        current_cmdline = _read_process_cmdline_sha256(pid)
        if current_cmdline is not None and current_cmdline != recorded_cmdline:
            return True

    # All recorded identities matched, or procfs could not supply an identity
    # to compare: fail closed on the PID liveness probe.
    return False


def _foreign_v2_lock_is_stale(info: dict[str, Any], *, lock_mtime: float | None, now: float) -> bool:
    """Check a foreign-host v2 lock by its heartbeat (mtime or payload time)."""
    last_heartbeat = _numeric_timestamp(lock_mtime)
    if last_heartbeat is None:
        last_heartbeat = _numeric_timestamp(info.get("heartbeat_at"))
    if last_heartbeat is None:
        return True
    return (now - last_heartbeat) > LOCK_HEARTBEAT_STALE_SECONDS


def _lock_is_stale(
    info: dict[str, Any],
    *,
    lock_mtime: float | None = None,
    now: float | None = None,
) -> bool:
    """Return ``True`` when *info* describes a lock whose owner is gone.

    The 72-hour ``started_at`` ceiling applies to every lock.  Legacy payloads
    (no ``lock_version``) keep their original rules: same-host locks trust PID
    liveness, and foreign-host locks wait for the ceiling.  Version 2 locks
    add identity evidence:

    - Same-host v2: boot ID, PID start time, and command-line digest must all
      match (when recorded); a mismatch means the PID was recycled or the
      machine rebooted.  Missing procfs data falls back to PID liveness, which
      fails closed (a live PID keeps the lock).
    - Foreign-host v2: the holder refreshes the lock file mtime every 30 s;
      a heartbeat older than :data:`LOCK_HEARTBEAT_STALE_SECONDS` is stale.

    Corrupt or unreadable payloads are reclaimable.
    """
    from sparkrun.core.pending_ops import is_pid_alive, lock_hostname

    if not isinstance(info, dict) or not info:
        return True

    now_value = time.time() if now is None else now

    started_at = _numeric_timestamp(info.get("started_at"))
    if started_at is not None and (now_value - started_at) > LOCK_MAX_AGE_SECONDS:
        return True

    lock_host = info.get("host")
    local = lock_host in (None, "", lock_hostname())

    if info.get("lock_version") == LOCK_VERSION:
        if local:
            return _local_v2_lock_is_stale(info, is_pid_alive)
        return _foreign_v2_lock_is_stale(info, lock_mtime=_numeric_timestamp(lock_mtime), now=now_value)

    if local:
        return not is_pid_alive(info.get("pid", -1))

    return False


def clear_state_dir(benchmark_id: str, cache_dir: str | None = None) -> None:
    """Discard a benchmark's recorded state, keeping the directory's lock.

    The peer of ``shutil.rmtree(state_dir)`` for use *inside*
    :func:`hold_state_dir`.  Removing the directory outright would take our own
    ``run.lock`` with it and leave the benchmark unlocked for the rest of the
    run — precisely while it is about to write the fresh results a second run
    could then interleave with.  So the contents go and the lock stays.
    """
    import shutil

    sdir = _state_dir_for(benchmark_id, cache_dir)
    if not sdir.is_dir():
        return
    for child in sdir.iterdir():
        if child.name == LOCK_FILE_NAME:
            continue
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
        except OSError:
            logger.debug("Could not remove benchmark state entry %s", child, exc_info=True)


@contextmanager
def hold_state_dir(benchmark_id: str, cache_dir: str | None = None):
    """Take exclusive ownership of a benchmark state directory for the block.

    Two runs sharing a state directory interleave into the same
    ``runs/<idx>.json`` files and the same ``state.yaml``: the per-task
    artefacts are keyed on task index alone, so the loser's measurements
    overwrite the winner's with nothing anywhere recording that it happened
    (issue #267).  Unlike a colliding *identity*, this cannot be fixed by
    keying the directory better — the same recipe on the same hosts is
    genuinely the same directory — so it is excluded rather than separated.

    Acquisition is an ``O_CREAT | O_EXCL`` create, which is atomic on POSIX
    and Windows alike; a lock left behind by a dead owner is reclaimed.
    Version 2 payloads record boot/process identity and a heartbeat; release
    and heartbeat are token-checked so a successor's lock is never disturbed.

    Raises:
        StateDirLocked: another live run holds the directory.
    """
    from sparkrun.core.pending_ops import lock_hostname

    sdir = _state_dir_for(benchmark_id, cache_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    lock_path = sdir / LOCK_FILE_NAME
    guard_path = sdir / LOCK_RECLAIM_FILE_NAME

    pid = os.getpid()
    host = lock_hostname()
    token = uuid.uuid4().hex
    identity = _process_identity(pid)
    payload = json.dumps(_lock_payload(benchmark_id, pid=pid, host=host, token=token, identity=identity))

    status = _create_lock_file(lock_path, payload)
    for _attempt in range(3):
        if status != "exists":
            break
        exists, held, held_mtime = _read_lock_info(lock_path)
        if not exists:
            status = _create_lock_file(lock_path, payload)
            continue
        if not _lock_is_stale(held, lock_mtime=held_mtime):
            raise StateDirLocked(benchmark_id, held)
        logger.debug("Reclaiming stale benchmark state lock at %s (%s)", lock_path, held)
        status = _reclaim_stale_lock(
            benchmark_id,
            lock_path=lock_path,
            guard_path=guard_path,
            payload=payload,
            pid=pid,
            host=host,
            identity=identity,
        )
        break
    else:
        exists, held, _mtime = _read_lock_info(lock_path)
        raise StateDirLocked(benchmark_id, held if exists else {})

    created_lock = status == "created"
    stop_event = threading.Event()

    def _heartbeat_loop() -> None:
        while not stop_event.wait(LOCK_HEARTBEAT_INTERVAL_SECONDS):
            if not _heartbeat_lock(lock_path, token=token, pid=pid, host=host):
                break

    heartbeat_thread: threading.Thread | None = None
    try:
        if created_lock:
            heartbeat_thread = threading.Thread(
                target=_heartbeat_loop,
                name="sparkrun-benchmark-lock-%s" % benchmark_id,
                daemon=True,
            )
            heartbeat_thread.start()
        yield lock_path
    finally:
        stop_event.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=5.0)
        # Release only our own lock: a run whose directory was rmtree'd and
        # recreated by someone else must not delete the new owner's lock.
        _release_lock_file(lock_path, token=token, pid=pid, host=host)


def recorded_benchmark_hosts(benchmark_id: str, cache_dir: str | None = None) -> list[str] | None:
    """Hosts a resume of *benchmark_id* acts on, for reserving them; ``None`` if unknown.

    The live launch's job metadata (what resume reaches) plus the hosts the
    measurements were taken on. They normally agree; the union stays correct
    when a relaunch moved the workload.
    """
    from sparkrun.orchestration.job_metadata import load_job_metadata

    state = BenchmarkRunState.load(benchmark_id, cache_dir)
    if state is None:
        return None
    meta = load_job_metadata(state.cluster_id, cache_dir=cache_dir) if state.cluster_id else None
    recorded: list[str] = (meta or {}).get("hosts") or []
    hosts = list(dict.fromkeys([*recorded, *state.host_list]))
    return hosts or None


@dataclass
class BenchmarkRunState:
    """Persistent progress state for a scheduled benchmark run.

    ``cluster_id`` carries the most recently observed concrete launch; it is
    refreshed on resume when the user relaunches inference for the same intent.
    ``intent_id`` is the stable identity used for resume matching — it does not
    change across relaunches of the same logical workload.

    ``host_list`` records the node set these measurements were taken on, so a
    reuse against a *different* set can be refused rather than silently mixed
    (see :meth:`matches_hosts`).
    """

    benchmark_id: str
    cluster_id: str
    recipe_qualified_name: str
    framework: str
    profile: str | None
    base_args: dict[str, Any]
    schedule: list[dict[str, Any]]  # raw schedule_entry dicts in order
    intent_id: str = ""  # derived from cluster_id; stable across relaunches
    host_list: list[str] = field(default_factory=list)
    completed_indices: list[int] = field(default_factory=list)
    failed_indices: list[int] = field(default_factory=list)
    crash_count: int = 0
    session_count: int = 0
    sessions: list[dict[str, Any]] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)  # arena uses for submission_id, etc.
    created_at: str = ""  # ISO-8601 UTC
    updated_at: str = ""  # ISO-8601 UTC
    schema_version: int = 1
    api_key_required: bool = False
    api_key_env: str | None = None  # reference only; never a credential value
    timeout: int | None = None  # None means legacy default on resume
    exit_on_first_fail: bool = False  # legacy resume policy
    measurement_spec: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Derive ``intent_id`` from ``cluster_id`` if not already set."""
        if not self.intent_id and self.cluster_id:
            from sparkrun.orchestration.job_metadata import parse_cluster_id

            try:
                self.intent_id, _ = parse_cluster_id(self.cluster_id)
            except (ValueError, TypeError):
                logger.debug(
                    "BenchmarkRunState: cluster_id %r does not parse; intent_id left empty (unresumable across relaunches)",
                    self.cluster_id,
                )
                self.intent_id = ""

    def matches_hosts(self, hosts: "list[str] | tuple[str, ...] | None") -> bool:
        """Return ``True`` when *hosts* is the node set this state was measured on.

        With hosts folded into :func:`derive_benchmark_id` a mismatch is only
        reachable through state written before that change, where the ID alone
        could not tell two node sets apart — which is precisely the state most
        likely to hold another node's numbers.  State that recorded no host set
        (legacy) is treated as matching: refusing every pre-upgrade resume
        would be a worse trade than the mismatch it guards against, and the ID
        itself now separates the case going forward.
        """
        if not self.host_list:
            return True
        return canonical_host_key(self.host_list) == canonical_host_key(hosts)

    # -------------------------------------------------------------------------
    # Path helpers
    # -------------------------------------------------------------------------

    def state_dir(self, cache_dir: str | None = None) -> Path:
        """Return ``~/.cache/sparkrun/benchmarks/<benchmark_id>/``."""
        return _state_dir_for(self.benchmark_id, cache_dir)

    def runs_dir(self, cache_dir: str | None = None) -> Path:
        """Return the per-run artefact directory (``state_dir / "runs"``)."""
        return self.state_dir(cache_dir) / "runs"

    # -------------------------------------------------------------------------
    # Persistence
    # -------------------------------------------------------------------------

    def save(self, cache_dir: str | None = None) -> Path:
        """Atomically persist state to ``state_dir/state.yaml``.

        Sets ``created_at`` on first save; always updates ``updated_at``.
        Returns the path to the written file.
        """
        now = _now_iso()
        if not self.created_at:
            self.created_at = now
        self.updated_at = now

        sdir = self.state_dir(cache_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        self.runs_dir(cache_dir).mkdir(parents=True, exist_ok=True)

        state_path = sdir / "state.yaml"
        tmp_path = sdir / "state.yaml.tmp"

        from sparkrun.benchmarking.metadata import public_benchmark_data

        data = public_benchmark_data(asdict(self))
        with open(tmp_path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, default_flow_style=False, sort_keys=False)

        tmp_path.replace(state_path)
        logger.debug("Saved benchmark run state to %s", state_path)
        return state_path

    @classmethod
    def load(cls, benchmark_id: str, cache_dir: str | None = None, *, strict: bool = False) -> "BenchmarkRunState | None":
        """Load validated state; strict operations distinguish missing from unusable.

        Lenient inventory reads may skip invalid state. Loading never writes or
        migrates files in place; old embedded API keys are removed from the view.
        """
        from sparkrun.benchmarking.metadata import public_benchmark_data

        state_path = _state_dir_for(benchmark_id, cache_dir) / "state.yaml"
        try:
            with open(state_path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
            _validate_state_data(data, benchmark_id)
            if data.get("base_args", {}).get("api_key"):
                data["api_key_required"] = True
            return cls(**public_benchmark_data(data))
        except FileNotFoundError:
            return None
        except Exception as exc:
            if strict:
                # Parser diagnostics can include secret-bearing source lines.
                raise BenchmarkStateError(
                    "Cannot read benchmark state %r; preserve it for recovery or explicitly start fresh (%s)"
                    % (benchmark_id, type(exc).__name__)
                ) from None
            logger.debug("Unusable benchmark state for %s", benchmark_id)
            return None

    # -------------------------------------------------------------------------
    # Progress tracking
    # -------------------------------------------------------------------------

    def begin_measurement(self, category: str, started_at: str) -> None:
        """Persistable context established before executing any measurement task.

        Partial recovery retains the original category and first request time.
        Completion is updated by task progress before consolidation can fail.
        """
        self.extras.setdefault("benchmark_category", category)
        self.extras.setdefault("measurement_started_at", started_at)
        self.extras["measurement_context_version"] = 1

    def mark_started(self, idx: int, pid: int | None = None) -> None:
        """Record that task *idx* has started (optionally with process *pid*)."""
        if idx in self.completed_indices:
            self.completed_indices.remove(idx)
        self.extras.pop("measurement_completed_at", None)
        logger.debug("Benchmark %s: task %d started (pid=%s)", self.benchmark_id, idx, pid)

    def mark_completed(self, idx: int) -> None:
        """Record task *idx* as completed.

        Deduplicates — safe to call more than once.  Also removes *idx* from
        ``failed_indices`` if present.
        """
        if idx not in self.completed_indices:
            self.completed_indices.append(idx)
        if idx in self.failed_indices:
            self.failed_indices.remove(idx)
        if self.is_complete(len(self.schedule)):
            self.extras.setdefault("measurement_completed_at", _now_iso())

    def mark_failed(self, idx: int, error: str | None = None) -> None:
        """Record task *idx* as failed for this session."""
        if idx in self.completed_indices:
            self.completed_indices.remove(idx)
        if idx not in self.failed_indices:
            self.failed_indices.append(idx)
        self.extras.pop("measurement_completed_at", None)
        logger.debug("Benchmark %s: task %d failed — %s", self.benchmark_id, idx, error or "no detail")

    def mark_session_started(self) -> None:
        """Increment ``session_count`` and append a new sessions entry."""
        self.session_count += 1
        self.sessions.append({"session": self.session_count, "started_at": _now_iso(), "status": "running"})

    def mark_session_ended(self, status: str) -> None:
        """Update the last sessions entry with *status* and end timestamp."""
        if self.sessions:
            self.sessions[-1]["ended_at"] = _now_iso()
            self.sessions[-1]["status"] = status

    def mark_crash(self) -> None:
        """Increment ``crash_count``."""
        self.crash_count += 1
        logger.debug("Benchmark %s: crash #%d recorded", self.benchmark_id, self.crash_count)

    # -------------------------------------------------------------------------
    # Scheduling helpers
    # -------------------------------------------------------------------------

    def next_pending(self, total_tasks: int, *, exclude: set[int] | frozenset[int] = frozenset()) -> int | None:
        """Return the smallest index in ``[0, total_tasks)`` not yet completed.

        ``exclude`` is invocation-local: the scheduler uses it to skip tasks
        that failed in this invocation. Durable failures remain eligible on a
        later resume; completed tasks are skipped in every invocation.
        """
        for idx in range(total_tasks):
            if idx not in self.completed_indices and idx not in exclude:
                return idx
        return None

    def is_complete(self, total_tasks: int) -> bool:
        """Return ``True`` when every task in ``[0, total_tasks)`` is completed."""
        return all(idx in self.completed_indices for idx in range(total_tasks))
