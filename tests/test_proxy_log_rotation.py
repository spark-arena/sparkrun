"""Regression tests for proxy and auto-discover log rotation on launch/restart."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from sparkrun.plugins.litellm.engine import ProxyEngine
from sparkrun.proxy import _supervisor


@pytest.fixture(autouse=True)
def _gateway_provider(loaded_litellm_plugin):
    pass


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProxyEngine:
    monkeypatch.delenv(_supervisor.SUPERVISOR_ENV, raising=False)
    monkeypatch.setattr(_supervisor, "RESTART_STARTUP_GRACE", 0.05)
    return ProxyEngine(state_dir=tmp_path / "proxy")


def _cleanup_proc(engine: ProxyEngine) -> None:
    proc = engine._proc
    if proc is not None and proc.poll() is None:
        proc.kill()
        proc.wait(timeout=5)
    engine._proc = None


def test_launch_background_rotates_existing_log_instead_of_truncating(engine: ProxyEngine) -> None:
    """A relaunch must preserve the outgoing gateway log rather than truncating it."""
    engine.state_dir.mkdir(parents=True, exist_ok=True)
    outage_record = "2026-11-22 ERROR pool poisoned during 57m outage\n"
    engine.log_path.write_text(outage_record, encoding="utf-8")

    pid = engine._launch_background(
        [sys.executable, "-c", "import time; print('fresh-launch', flush=True); time.sleep(5)"],
        env=dict(os.environ),
    )
    try:
        assert pid is not None
        rotated = [p for p in engine.state_dir.glob("litellm.*.log") if p.name != engine.log_path.name]
        assert len(rotated) == 1
        assert re.fullmatch(r"litellm\.\d{8}-\d{6}(?:\.\d+)?\.log", rotated[0].name)
        assert rotated[0].read_text(encoding="utf-8") == outage_record
    finally:
        _cleanup_proc(engine)


def test_start_autodiscover_rotates_existing_log_instead_of_truncating(
    engine: ProxyEngine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subprocess auto-discover launch must preserve the outgoing autodiscover.log."""
    engine.state_dir.mkdir(parents=True, exist_ok=True)
    log_path = engine.state_dir / "autodiscover.log"
    prior_log = "previous autodiscover trace\n"
    log_path.write_text(prior_log, encoding="utf-8")

    class _FakeProc:
        pid = 42424

    def fake_popen(*args, **kwargs):
        stdout = kwargs.get("stdout")
        if stdout is not None:
            stdout.write("new autodiscover session\n")
            stdout.flush()
        return _FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    pid = engine.start_autodiscover(
        proxy_pid=12345,
        interval=30,
        application_config_path=tmp_path / "config.yaml",
        backend="process",
    )
    assert pid == 42424

    rotated = [p for p in engine.state_dir.glob("autodiscover.*.log") if p.name != log_path.name]
    assert len(rotated) == 1
    assert re.fullmatch(r"autodiscover\.\d{8}-\d{6}(?:\.\d+)?\.log", rotated[0].name)
    assert rotated[0].read_text(encoding="utf-8") == prior_log
    assert log_path.read_text(encoding="utf-8") == "new autodiscover session\n"


def test_rotate_outgoing_log_skips_missing_and_empty_files(tmp_path: Path) -> None:
    log_path = tmp_path / "litellm.log"
    assert _supervisor._rotate_outgoing_log(log_path) is None
    assert list(tmp_path.iterdir()) == []

    log_path.write_text("", encoding="utf-8")
    assert _supervisor._rotate_outgoing_log(log_path) is None
    assert [p.name for p in tmp_path.iterdir()] == ["litellm.log"]


def test_rotate_outgoing_log_disambiguates_same_second_and_prunes_by_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_now = datetime(2026, 12, 8, 4, 30, 0, tzinfo=timezone.utc)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(_supervisor, "datetime", _FixedDatetime)

    log_path = tmp_path / "litellm.log"
    unrelated = tmp_path / "autodiscover.log"
    unrelated.write_text("do not touch\n", encoding="utf-8")

    # 7 rapid restarts within the same UTC second, keep=5.
    for i in range(7):
        log_path.write_text(f"run-{i}\n", encoding="utf-8")
        rotated = _supervisor._rotate_outgoing_log(log_path, keep=5)
        assert rotated is not None

    kept = sorted(p.read_text(encoding="utf-8").strip() for p in tmp_path.glob("litellm.*.log"))
    assert kept == ["run-2", "run-3", "run-4", "run-5", "run-6"]
    assert unrelated.read_text(encoding="utf-8") == "do not touch\n"


def test_rotate_outgoing_log_prunes_by_size_cap_while_preserving_latest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_now = datetime(2026, 12, 8, 4, 30, 0, tzinfo=timezone.utc)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(_supervisor, "datetime", _FixedDatetime)

    log_path = tmp_path / "litellm.log"
    for i in range(4):
        log_path.write_text(f"{i}" * 40, encoding="utf-8")
        _supervisor._rotate_outgoing_log(log_path, keep=10, max_bytes=100)

    # Each file is 40 bytes; cap 100 bytes fits the 2 newest (80 <= 100, 120 > 100).
    kept = sorted(p.read_text(encoding="utf-8")[0] for p in tmp_path.glob("litellm.*.log"))
    assert kept == ["2", "3"]

    # Even if the just-rotated file alone exceeds max_bytes, it is preserved while older ones are pruned.
    log_path.write_text("X" * 150, encoding="utf-8")
    latest = _supervisor._rotate_outgoing_log(log_path, keep=10, max_bytes=100)
    assert latest is not None and latest.exists()
    remaining = list(tmp_path.glob("litellm.*.log"))
    assert remaining == [latest]
    assert latest.read_text(encoding="utf-8") == "X" * 150


def test_launch_background_continues_if_log_rotation_rename_fails(
    engine: ProxyEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A locked or un-renameable log file must not prevent gateway startup."""
    engine.state_dir.mkdir(parents=True, exist_ok=True)
    engine.log_path.write_text("locked log\n", encoding="utf-8")

    real_rename = Path.rename
    attempted: list[Path] = []

    def failing_rename(self: Path, target: Path) -> Path:
        if self == engine.log_path:
            attempted.append(self)
            raise PermissionError("file in use")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing_rename)

    pid = engine._launch_background(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        env=dict(os.environ),
    )
    try:
        assert attempted == [engine.log_path]
        assert pid is not None
    finally:
        _cleanup_proc(engine)


def test_rotate_outgoing_log_keeps_new_log_when_clock_steps_backwards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rotation stamped earlier than existing ones (clock stepped back) still survives pruning."""
    log_path = tmp_path / "litellm.log"
    for name in ("litellm.20261208-043000.log", "litellm.20261208-043001.log"):
        (tmp_path / name).write_text(name, encoding="utf-8")

    earlier = datetime(2026, 12, 8, 4, 0, 0, tzinfo=timezone.utc)

    class _EarlierDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return earlier

    monkeypatch.setattr(_supervisor, "datetime", _EarlierDatetime)

    log_path.write_text("after the clock step\n", encoding="utf-8")
    latest = _supervisor._rotate_outgoing_log(log_path, keep=2)

    assert latest is not None
    assert latest.read_text(encoding="utf-8") == "after the clock step\n"
    remaining = sorted(p.name for p in tmp_path.glob("litellm.*.log"))
    assert remaining == sorted([latest.name, "litellm.20261208-043001.log"])
