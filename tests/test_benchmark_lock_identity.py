"""Benchmark state-lock v2 identity, heartbeat, reclaim, and release rules."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

import pytest

from sparkrun.api import BenchmarkFailed, ResumeMode, benchmark
from sparkrun.benchmarking import run_state
from sparkrun.benchmarking.run_state import (
    LOCK_HEARTBEAT_STALE_SECONDS,
    LOCK_MAX_AGE_SECONDS,
    StateDirLocked,
    _lock_is_stale,
    clear_state_dir,
    hold_state_dir,
)
from sparkrun.core.pending_ops import lock_hostname
from sparkrun.core.process_identity import process_identity
from test_benchmark_api_contract import scheduled_env as scheduled_env
from test_benchmark_startup_collection import bench_env as bench_env


@pytest.fixture(autouse=True)
def integration_registry(monkeypatch):
    monkeypatch.setattr("sparkrun.core.benchmark_integrations._INTEGRATIONS", {})


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=30)
    return proc.pid


def _v2_payload(
    benchmark_id: str = "bench_lock_identity",
    *,
    pid: int | None = None,
    host: str | None = None,
    token: str | None = None,
    started_at: float | None = None,
    heartbeat_at: float | None = None,
    boot_id: str | None = None,
    pid_starttime: int | None = None,
    cmdline_sha256: str | None = None,
) -> dict:
    pid = os.getpid() if pid is None else pid
    host = lock_hostname() if host is None else host
    started_at = time.time() if started_at is None else started_at
    identity = run_state._process_identity(pid)
    return {
        "lock_version": 2,
        "benchmark_id": benchmark_id,
        "pid": pid,
        "host": host,
        "started_at": started_at,
        "heartbeat_at": started_at if heartbeat_at is None else heartbeat_at,
        "token": token or uuid.uuid4().hex,
        "boot_id": identity["boot_id"] if boot_id is None else boot_id,
        "pid_starttime": identity["pid_starttime"] if pid_starttime is None else pid_starttime,
        "cmdline_sha256": identity["cmdline_sha256"] if cmdline_sha256 is None else cmdline_sha256,
    }


def _write_lock(sdir: Path, info: dict) -> Path:
    sdir.mkdir(parents=True, exist_ok=True)
    lock = sdir / "run.lock"
    lock.write_text(json.dumps(info), encoding="utf-8")
    return lock


# ---------------------------------------------------------------------------
# Staleness rules
# ---------------------------------------------------------------------------


def test_v2_lock_records_legacy_and_identity_fields(tmp_path: Path):
    sdir = tmp_path / "benchmarks" / "bench_lock_v2fields"
    with hold_state_dir("bench_lock_v2fields", str(tmp_path)):
        info = json.loads((sdir / "run.lock").read_text(encoding="utf-8"))
        assert info["lock_version"] == 2
        assert info["benchmark_id"] == "bench_lock_v2fields"
        assert info["pid"] == os.getpid()
        assert info["host"] == lock_hostname()
        assert info["started_at"] == info["heartbeat_at"]
        assert uuid.UUID(info["token"])
        shared = process_identity(os.getpid())
        assert shared is not None
        assert info["boot_id"] == shared.get("boot")
        assert info["pid_starttime"] == int(shared["created"])
        assert info["cmdline_sha256"] == run_state._read_process_cmdline_sha256(os.getpid())
    assert not (sdir / "run.lock").exists()


def test_legacy_locks_keep_original_staleness_rules():
    now = 1_000_000.0
    live_pid = os.getpid()
    dead_pid = _dead_pid()
    host = lock_hostname()

    assert _lock_is_stale({"pid": live_pid, "host": host, "started_at": now - 10}, now=now) is False
    assert _lock_is_stale({"pid": dead_pid, "host": host, "started_at": now - 10}, now=now) is True
    assert _lock_is_stale({"pid": live_pid, "host": host, "started_at": now - LOCK_MAX_AGE_SECONDS - 1}, now=now) is True
    # Legacy payloads without a host predate host recording and count as local.
    assert _lock_is_stale({"pid": dead_pid, "started_at": now - 10}, now=now) is True

    foreign = {"pid": 1, "host": "other-box", "started_at": now - 10}
    assert _lock_is_stale(foreign, now=now) is False
    assert _lock_is_stale({**foreign, "started_at": now - LOCK_MAX_AGE_SECONDS - 1}, now=now) is True


def test_v2_local_identity_matching_keeps_lock_live():
    now = time.time()
    info = _v2_payload()
    assert _lock_is_stale(info, now=now) is False


def test_v2_local_identity_mismatches_are_stale():
    now = time.time()
    base = _v2_payload()

    assert _lock_is_stale({**base, "boot_id": "another-boot-id"}, now=now) is True
    assert _lock_is_stale({**base, "pid_starttime": base["pid_starttime"] + 1}, now=now) is True
    assert _lock_is_stale({**base, "cmdline_sha256": "0" * 64}, now=now) is True
    assert _lock_is_stale({**base, "pid": _dead_pid()}, now=now) is True
    assert _lock_is_stale({**base, "pid": 0, "boot_id": None, "pid_starttime": None, "cmdline_sha256": None}, now=now) is True


def test_v2_local_missing_procfs_falls_back_to_pid_liveness(monkeypatch):
    now = time.time()
    monkeypatch.setattr(run_state, "process_identity", lambda _pid=None: None)
    monkeypatch.setattr(run_state, "_read_process_cmdline_sha256", lambda _pid: None)

    live = _v2_payload(boot_id="recorded-boot", pid_starttime=123, cmdline_sha256="recorded-cmdline")
    assert _lock_is_stale(live, now=now) is False
    without_identity = {**_v2_payload(), "boot_id": None, "pid_starttime": None, "cmdline_sha256": None}
    assert _lock_is_stale(without_identity, now=now) is False
    dead = _v2_payload(
        pid=_dead_pid(),
        boot_id="recorded-boot",
        pid_starttime=123,
        cmdline_sha256="recorded-cmdline",
    )
    assert _lock_is_stale(dead, now=now) is True


def test_v2_foreign_lock_uses_heartbeat_and_hard_ceiling():
    now = 2_000_000.0
    base = {
        "lock_version": 2,
        "benchmark_id": "bench_foreign",
        "pid": 42,
        "host": "other-box",
        "started_at": now - 100,
        "heartbeat_at": now - 100,
        "token": "foreign-token",
    }

    # A fresh file mtime is the live heartbeat, even before payload heartbeat_at advances.
    assert _lock_is_stale(base, lock_mtime=now - 10, now=now) is False
    assert _lock_is_stale(base, lock_mtime=now - LOCK_HEARTBEAT_STALE_SECONDS - 1, now=now) is True
    # Without a supplied mtime, heartbeat_at is the fallback.
    assert _lock_is_stale({**base, "heartbeat_at": now - 10}, now=now) is False
    stale = {**base, "heartbeat_at": now - LOCK_HEARTBEAT_STALE_SECONDS - 1}
    assert _lock_is_stale(stale, now=now) is True
    # No heartbeat evidence at all is unverifiable.
    assert _lock_is_stale({**base, "heartbeat_at": None}, now=now) is True
    # The 72-hour ceiling still applies over a fresh heartbeat.
    expired = {**base, "started_at": now - LOCK_MAX_AGE_SECONDS - 1}
    assert _lock_is_stale(expired, lock_mtime=now - 1, now=now) is True


def test_corrupt_lock_payloads_are_stale():
    assert _lock_is_stale({}) is True
    assert _lock_is_stale([]) is True  # type: ignore[arg-type]
    assert _lock_is_stale({"lock_version": 2, "host": "other-box"}) is True


def test_hold_state_dir_reclaims_v2_pid_reuse_lock(tmp_path: Path):
    sdir = tmp_path / "benchmarks" / "bench_pidreuse"
    live_pid = os.getpid()
    stale = _v2_payload(
        "bench_pidreuse",
        pid=live_pid,
        host=lock_hostname(),
        pid_starttime=1,
        token="old-token",
    )
    lock = _write_lock(sdir, stale)

    with hold_state_dir("bench_pidreuse", str(tmp_path)):
        held = json.loads(lock.read_text(encoding="utf-8"))
        assert held["pid"] == live_pid
        assert held["token"] != "old-token"
    assert not lock.exists()


def test_hold_state_dir_reclaims_stale_reclaim_guard(tmp_path: Path):
    benchmark_id = "bench_stale_guard"
    sdir = tmp_path / "benchmarks" / benchmark_id
    lock = _write_lock(
        sdir,
        _v2_payload(benchmark_id, pid=_dead_pid(), host=lock_hostname(), token="stale-lock"),
    )
    guard = sdir / "run.lock.reclaim"
    guard.write_text(
        json.dumps(_v2_payload(benchmark_id, pid=_dead_pid(), host=lock_hostname(), token="stale-guard")),
        encoding="utf-8",
    )

    with hold_state_dir(benchmark_id, str(tmp_path)):
        assert json.loads(lock.read_text(encoding="utf-8"))["token"] != "stale-lock"
    assert not lock.exists()
    assert not guard.exists()


def test_hold_state_dir_reclaims_stale_foreign_v2_and_refuses_fresh(tmp_path: Path):
    sdir = tmp_path / "benchmarks" / "bench_foreign_hold"
    sdir.mkdir(parents=True)
    lock = sdir / "run.lock"
    old_now = time.time() - LOCK_HEARTBEAT_STALE_SECONDS - 60
    stale = _v2_payload(
        "bench_foreign_hold",
        pid=1,
        host="other-box",
        token="old-token",
        started_at=old_now,
        heartbeat_at=old_now,
    )
    lock.write_text(json.dumps(stale), encoding="utf-8")
    os.utime(lock, (old_now, old_now))
    with hold_state_dir("bench_foreign_hold", str(tmp_path)):
        reclaim_token = json.loads(lock.read_text(encoding="utf-8"))["token"]
        assert reclaim_token != "old-token"

    # A fresh foreign heartbeat is honored until it ages out.
    fresh = _v2_payload("bench_foreign_hold", pid=1, host="other-box", token="fresh-token")
    lock.write_text(json.dumps(fresh), encoding="utf-8")
    with pytest.raises(StateDirLocked):
        with hold_state_dir("bench_foreign_hold", str(tmp_path)):
            pytest.fail("stole a fresh foreign v2 lock")


# ---------------------------------------------------------------------------
# Heartbeat, token-checked release, clear_state_dir
# ---------------------------------------------------------------------------


def test_heartbeat_thread_refreshes_mtime_and_stops(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(run_state, "LOCK_HEARTBEAT_INTERVAL_SECONDS", 0.02)
    benchmark_id = "bench_heartbeat"
    lock = tmp_path / "benchmarks" / benchmark_id / "run.lock"
    with hold_state_dir(benchmark_id, str(tmp_path)):
        initial = lock.stat().st_mtime_ns
        deadline = time.monotonic() + 5.0
        while lock.stat().st_mtime_ns == initial and time.monotonic() < deadline:
            time.sleep(0.005)
        assert lock.stat().st_mtime_ns > initial
        assert any(t.name == "sparkrun-benchmark-lock-%s" % benchmark_id for t in threading.enumerate())
    assert not any(t.name == "sparkrun-benchmark-lock-%s" % benchmark_id for t in threading.enumerate())
    assert not lock.exists()


def test_successor_token_survives_release_with_same_pid_and_host(tmp_path: Path):
    sdir = tmp_path / "benchmarks" / "bench_successor"
    lock = sdir / "run.lock"
    successor_token = uuid.uuid4().hex
    with hold_state_dir("bench_successor", str(tmp_path)):
        held = json.loads(lock.read_text(encoding="utf-8"))
        successor = {**held, "token": successor_token}
        lock.write_text(json.dumps(successor), encoding="utf-8")

    assert lock.exists(), "released a successor's lock"
    assert json.loads(lock.read_text(encoding="utf-8"))["token"] == successor_token


def test_release_leaves_lock_when_token_missing_or_unreadable(tmp_path: Path):
    for case, content in (("missing-token", json.dumps({"pid": os.getpid(), "host": lock_hostname()})), ("garbage", "{not json")):
        benchmark_id = "bench_release_%s" % case
        sdir = tmp_path / "benchmarks" / benchmark_id
        lock = sdir / "run.lock"
        with hold_state_dir(benchmark_id, str(tmp_path)):
            lock.write_text(content, encoding="utf-8")
        assert lock.exists(), "released a lock whose ownership could not be proven"


def test_clear_state_dir_preserves_v2_lock(tmp_path: Path):
    benchmark_id = "bench_clear_v2"
    sdir = tmp_path / "benchmarks" / benchmark_id
    with hold_state_dir(benchmark_id, str(tmp_path)):
        lock = sdir / "run.lock"
        token = json.loads(lock.read_text(encoding="utf-8"))["token"]
        (sdir / "runs").mkdir(parents=True)
        (sdir / "runs" / "000.json").write_text("{}", encoding="utf-8")
        (sdir / "state.yaml").write_text("{}", encoding="utf-8")

        clear_state_dir(benchmark_id, str(tmp_path))

        assert not (sdir / "state.yaml").exists()
        assert not (sdir / "runs").exists()
        assert lock.exists()
        assert json.loads(lock.read_text(encoding="utf-8"))["token"] == token
        with pytest.raises(StateDirLocked):
            with hold_state_dir(benchmark_id, str(tmp_path)):
                pytest.fail("acquired a lock that should have survived clear_state_dir")


# ---------------------------------------------------------------------------
# Concurrent reclaimers
# ---------------------------------------------------------------------------


def _reclaim_contender(cache_dir: str, benchmark_id: str, barrier, release_event, result_q) -> None:
    barrier.wait(timeout=30)
    try:
        with hold_state_dir(benchmark_id, cache_dir) as lock_path:
            token = json.loads(lock_path.read_text(encoding="utf-8"))["token"]
            result_q.put(("acquired", token))
            release_event.wait(timeout=30)
    except StateDirLocked as exc:
        result_q.put(("refused", exc.info.get("token")))
    except Exception as exc:  # pragma: no cover - surfaced by the parent's assertion
        result_q.put(("error", repr(exc)))


@pytest.mark.parametrize("with_stale_guard", [False, True])
def test_concurrent_reclaimers_produce_exactly_one_winner(tmp_path: Path, with_stale_guard: bool):
    benchmark_id = "bench_reclaim_race"
    sdir = tmp_path / "benchmarks" / benchmark_id
    stale = _v2_payload(
        benchmark_id,
        pid=os.getpid(),
        host=lock_hostname(),
        pid_starttime=1,  # live PID, but the recorded start time cannot match it
        token="stale-token",
    )
    _write_lock(sdir, stale)
    if with_stale_guard:
        (sdir / "run.lock.reclaim").write_text(
            json.dumps(_v2_payload(benchmark_id, pid=_dead_pid(), host=lock_hostname(), token="stale-guard")),
            encoding="utf-8",
        )

    contenders = 4
    barrier = threading.Barrier(contenders)
    release_event = threading.Event()
    result_q: queue.Queue[tuple[str, str | None]] = queue.Queue()
    threads = [
        threading.Thread(
            target=_reclaim_contender,
            args=(str(tmp_path), benchmark_id, barrier, release_event, result_q),
        )
        for _ in range(contenders)
    ]
    for thread in threads:
        thread.start()
    try:
        results = [result_q.get(timeout=30) for _ in range(contenders)]
    finally:
        release_event.set()
        for thread in threads:
            thread.join(timeout=30)

    acquired = [token for status, token in results if status == "acquired"]
    refused = [token for status, token in results if status == "refused"]
    assert len(acquired) == 1, results
    assert len(refused) == contenders - 1, results
    # Losers that saw the guard must report the fresh winner, not the stale token.
    assert all(token == acquired[0] for token in refused), results
    assert not (sdir / "run.lock").exists()
    assert not (sdir / "run.lock.reclaim").exists()


# ---------------------------------------------------------------------------
# API --fresh behavior (dead/reused vs live holder)
# ---------------------------------------------------------------------------


def _write_fresh_target_state(sdir: Path) -> Path:
    marker = sdir / "old-state-marker.txt"
    sdir.mkdir(parents=True, exist_ok=True)
    marker.write_text("stale", encoding="utf-8")
    return marker


@pytest.mark.parametrize("lock_kind", ["dead", "reused_pid"])
def test_fresh_reclaims_dead_or_reused_lock_then_clears_state(scheduled_env, lock_kind):
    env = scheduled_env
    first = benchmark(replace(env.options, export_files=False), sctx=env.sctx)
    sdir = Path(first.state_dir)
    marker = _write_fresh_target_state(sdir)
    live_pid = os.getpid()
    if lock_kind == "dead":
        stale = _v2_payload(
            first.benchmark_id,
            pid=_dead_pid(),
            host=lock_hostname(),
            token="dead-token",
        )
    else:
        stale = _v2_payload(
            first.benchmark_id,
            pid=live_pid,
            host=lock_hostname(),
            pid_starttime=1,
            token="reused-token",
        )
    _write_lock(sdir, stale)

    result = benchmark(replace(env.options, export_files=False, resume=ResumeMode.FRESH), sctx=env.sctx)

    assert result.success
    assert not marker.exists(), "--fresh did not clear prior state after reclaiming the lock"
    assert not (sdir / "run.lock").exists()


def test_fresh_refuses_live_holder_and_preserves_state(scheduled_env):
    env = scheduled_env
    first = benchmark(replace(env.options, export_files=False), sctx=env.sctx)
    sdir = Path(first.state_dir)
    state_file = sdir / "state.yaml"
    before = state_file.read_text(encoding="utf-8")
    env.run.reset_mock()

    with hold_state_dir(first.benchmark_id, str(env.sctx.config.cache_dir)):
        with pytest.raises(BenchmarkFailed) as exc:
            benchmark(replace(env.options, export_files=False, resume=ResumeMode.FRESH), sctx=env.sctx)

    message = str(exc.value)
    assert "another benchmark run" in message
    assert "pid %s on %s" % (os.getpid(), lock_hostname()) in message
    assert "boot " in message
    assert "pid start " in message
    assert "--fresh does not override a live run" in message
    assert state_file.read_text(encoding="utf-8") == before
    env.run.assert_not_called()
