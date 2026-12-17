"""Tests for run_schedule() in scheduler.py.

All subprocess calls are mocked — no real subprocesses are spawned.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from sparkrun.benchmarking.base import BenchmarkingPlugin
from sparkrun.benchmarking.llama_benchy import LlamaBenchyFramework
from sparkrun.benchmarking.progress_ui import BenchmarkProgressUI
from sparkrun.benchmarking.run_state import BenchmarkRunState
from sparkrun.benchmarking.scheduler import BenchTask, run_schedule


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


def _make_process_runner(returncodes: list[int]):
    """Simulate framework task files and consume one return code per command."""
    rc_iter = iter(returncodes)

    def run(cmd: list[str], **kwargs: Any) -> int:
        rc = next(rc_iter)
        result_file = None
        for i, arg in enumerate(cmd):
            if arg == "--save-result" and i + 1 < len(cmd):
                result_file = Path(cmd[i + 1])
                break
        if result_file is not None:
            # llama-benchy uses 000_d0_c1.json; the stub uses 000.json.
            depth, concurrency = 0, 1
            for part in result_file.stem.split("_"):
                if part.startswith("d") and part[1:].isdigit():
                    depth = int(part[1:])
                if part.startswith("c") and part[1:].isdigit():
                    concurrency = int(part[1:])
            result_file.write_text(
                json.dumps(
                    {
                        "model": "org/model",
                        "max_concurrency": concurrency,
                        "benchmarks": [
                            {
                                "concurrency": concurrency,
                                "context_size": depth,
                                "prompt_size": 2048,
                                "response_size": 32,
                                "is_context_prefill_phase": prefill,
                                "pp_throughput": {"mean": 100.0, "values": [100.0] * 3},
                                "tg_throughput": {"mean": 10.0, "values": [10.0] * 3},
                            }
                            for prefill in ([True, False] if depth else [False])
                        ],
                    }
                )
            )
        return rc

    return run


class _FakeFW(BenchmarkingPlugin):
    """Minimal fake BenchmarkingPlugin that builds a deterministic command and uses default plugin hooks."""

    framework_name = "fake"

    def check_prerequisites(self) -> list[str]:  # pragma: no cover — exercised via run_schedule
        return []

    def parse_results(self, stdout: str, stderr: str, result_file: str | None = None) -> dict[str, Any]:  # pragma: no cover
        return {}

    def build_benchmark_command(
        self,
        target_url: str,
        model: str,
        args: dict[str, Any],
        result_file: str | None = None,
    ) -> list[str]:
        cmd = ["/usr/bin/echo", "task"]
        if result_file:
            cmd.extend(["--save-result", result_file])
        return cmd

    def build_task_list(self, base_args, schedule):
        from sparkrun.benchmarking.scheduler import BenchTask

        return [BenchTask(i, "measurement", dict(base_args), dict(entry)) for i, entry in enumerate([{}] if schedule is None else schedule)]


def _make_state(tmp_path: Path, n_tasks: int = 3) -> BenchmarkRunState:
    """Return a fresh BenchmarkRunState saved to tmp_path."""
    state = BenchmarkRunState(
        benchmark_id="bench_aabbccddeeff",
        cluster_id="cluster-abc",
        recipe_qualified_name="@registry/my-recipe",
        framework="fake",
        profile="default",
        base_args={"pp": [2048]},
        schedule=[{"depth": i, "concurrency": 1} for i in range(n_tasks)],
    )
    state.save(str(tmp_path))
    return state


def _make_tasks(n: int = 3) -> list[BenchTask]:
    """Return n BenchTask instances with distinct (depth, concurrency) pairs."""
    return [
        BenchTask(
            index=i,
            label="d=%d c=1" % i,
            run_args={"depth": [i], "concurrency": [1]},
            schedule_entry={"depth": i, "concurrency": 1},
        )
        for i in range(n)
    ]


def _run(
    tasks: list[BenchTask],
    state: BenchmarkRunState,
    tmp_path: Path,
    returncodes: list[int],
    *,
    exit_on_first_fail: bool = False,
    fw: BenchmarkingPlugin | None = None,
):
    """Run run_schedule with a simulated process runner and a real BenchmarkProgressUI."""
    if fw is None:
        fw = _FakeFW()
    ui = BenchmarkProgressUI(total_tasks=len(tasks), benchmark_id=state.benchmark_id, fw=fw)

    with ui:
        with patch("sparkrun.benchmarking.scheduler.run_benchmark_process", side_effect=_make_process_runner(returncodes)):
            result = run_schedule(
                fw=fw,
                tasks=tasks,
                state=state,
                target_url="http://localhost:8000/v1",
                model="org/model",
                timeout=None,
                task_events=ui,
                cache_dir=str(tmp_path),
                exit_on_first_fail=exit_on_first_fail,
            )
    return result


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_run_schedule_happy_path(tmp_path: Path):
    """3 tasks all return rc=0 → completed_indices=[0,1,2], is_complete=True, session_count=1."""
    tasks = _make_tasks(3)
    state = _make_state(tmp_path, n_tasks=3)

    result = _run(tasks, state, tmp_path, [0, 0, 0])

    assert result.success is True
    assert sorted(result.state.completed_indices) == [0, 1, 2]
    assert result.state.is_complete(3) is True
    assert result.state.session_count == 1
    assert result.state.crash_count == 0
    assert result.failed_count == 0


# ---------------------------------------------------------------------------
# Filename suffix delegation
# ---------------------------------------------------------------------------


def test_run_schedule_filename_suffix_stub_fw(tmp_path: Path):
    """Stub FW returns suffix='' → per-task result files are ``{idx:03d}.json``."""
    tasks = _make_tasks(2)
    state = _make_state(tmp_path, n_tasks=2)

    captured_paths: list[str] = []

    def _capturing_factory(cmd, *a, **kw):
        for i, arg in enumerate(cmd):
            if arg == "--save-result" and i + 1 < len(cmd):
                captured_paths.append(cmd[i + 1])
        return _make_process_runner([0, 0])(cmd, *a, **kw)

    fw = _FakeFW()
    ui = BenchmarkProgressUI(total_tasks=len(tasks), benchmark_id=state.benchmark_id, fw=fw)
    with ui:
        with patch("sparkrun.benchmarking.scheduler.run_benchmark_process", side_effect=_capturing_factory):
            run_schedule(
                fw=fw,
                tasks=tasks,
                state=state,
                target_url="http://localhost:8000/v1",
                model="org/model",
                timeout=None,
                task_events=ui,
                cache_dir=str(tmp_path),
            )

    names = [Path(p).name for p in captured_paths]
    assert names == ["000.json", "001.json"], "stub FW (suffix='') should produce idx-only filenames, got %r" % names


def test_run_schedule_filename_suffix_llama_benchy(tmp_path: Path):
    """LlamaBenchyFramework: per-task result files are ``{idx:03d}_d{depth}_c{conc}.json``."""
    tasks = _make_tasks(2)
    state = _make_state(tmp_path, n_tasks=2)

    captured_paths: list[str] = []

    def _capturing_factory(cmd, *a, **kw):
        for i, arg in enumerate(cmd):
            if arg == "--save-result" and i + 1 < len(cmd):
                captured_paths.append(cmd[i + 1])
        return _make_process_runner([0, 0])(cmd, *a, **kw)

    # Use llama-benchy for filename suffix logic but keep cmd shape from the stub
    # by patching build_benchmark_command to a deterministic command.
    fw = LlamaBenchyFramework()

    def _fake_build(target_url, model, args, result_file=None):
        cmd = ["/usr/bin/echo", "task"]
        if result_file:
            cmd.extend(["--save-result", result_file])
        return cmd

    fw.build_benchmark_command = _fake_build  # type: ignore[method-assign]

    ui = BenchmarkProgressUI(total_tasks=len(tasks), benchmark_id=state.benchmark_id, fw=fw)
    with ui:
        with patch("sparkrun.benchmarking.scheduler.run_benchmark_process", side_effect=_capturing_factory):
            run_schedule(
                fw=fw,
                tasks=tasks,
                state=state,
                target_url="http://localhost:8000/v1",
                model="org/model",
                timeout=None,
                task_events=ui,
                cache_dir=str(tmp_path),
            )

    names = [Path(p).name for p in captured_paths]
    assert names == ["000_d0_c1.json", "001_d1_c1.json"], "llama-benchy FW should produce ``_d{depth}_c{conc}`` suffix, got %r" % names


# ---------------------------------------------------------------------------
# Warmup rule
# ---------------------------------------------------------------------------


def test_run_schedule_warmup_rule(tmp_path: Path):
    """Task 0 must NOT have no_warmup; task 1+ must have no_warmup=True and skip_coherence=True.

    Uses ``LlamaBenchyFramework`` so the framework-specific
    ``apply_session_warmup_state`` hook drives the behavior (the scheduler is
    framework-agnostic about warmup args).
    """
    tasks = _make_tasks(2)
    state = _make_state(tmp_path, n_tasks=2)
    fw = LlamaBenchyFramework()

    # Capture actual args passed to build_benchmark_command. Stub it with a
    # deterministic shape so the popen factory finds --save-result.
    call_args_list: list[dict[str, Any]] = []

    def _capturing_build(target_url, model, args, result_file=None):
        call_args_list.append(dict(args))
        cmd = ["/usr/bin/echo", "task"]
        if result_file:
            cmd.extend(["--save-result", result_file])
        return cmd

    fw.build_benchmark_command = _capturing_build  # type: ignore[method-assign]

    ui = BenchmarkProgressUI(total_tasks=len(tasks), benchmark_id=state.benchmark_id, fw=fw)
    with ui:
        with patch("sparkrun.benchmarking.scheduler.run_benchmark_process", side_effect=_make_process_runner([0, 0])):
            run_schedule(
                fw=fw,
                tasks=tasks,
                state=state,
                target_url="http://localhost:8000/v1",
                model="org/model",
                timeout=None,
                task_events=ui,
                cache_dir=str(tmp_path),
            )

    assert len(call_args_list) == 2, "Expected exactly 2 build_benchmark_command calls"

    # First task — warmup must NOT be suppressed
    first_args = call_args_list[0]
    assert first_args.get("no_warmup") is not True, "Task 0 should not have no_warmup=True"
    assert first_args.get("skip_coherence") is not True, "Task 0 should not have skip_coherence=True"

    # Second task — warmup must be suppressed
    second_args = call_args_list[1]
    assert second_args.get("no_warmup") is True, "Task 1 should have no_warmup=True"
    assert second_args.get("skip_coherence") is True, "Task 1 should have skip_coherence=True"


# ---------------------------------------------------------------------------
# Resume warmup rule
# ---------------------------------------------------------------------------


def test_run_schedule_resume_warmup_rule(tmp_path: Path):
    """On resume (tasks 0,1 pre-completed), task 2 is session-first so no warmup suppression.

    Tasks 3+ should have no_warmup=True (not first of the new session).
    consolidate_results is patched to return all task indices as covered so the post-loop
    gap pass finds nothing to re-queue and exactly 2 Popen calls are made.
    """
    tasks = _make_tasks(4)
    state = _make_state(tmp_path, n_tasks=4)

    state.completed_indices = [0, 1]
    state.save(str(tmp_path))
    for idx in (0, 1):
        artifact = state.runs_dir(str(tmp_path)) / ("%03d_d%d_c1.json" % (idx, idx))
        _make_process_runner([0])(["fixture", "--save-result", str(artifact)])

    fw = LlamaBenchyFramework()
    call_args_list: list[dict[str, Any]] = []

    def _capturing_build(target_url, model, args, result_file=None):
        call_args_list.append(dict(args))
        cmd = ["/usr/bin/echo", "task"]
        if result_file:
            cmd.extend(["--save-result", result_file])
        return cmd

    fw.build_benchmark_command = _capturing_build  # type: ignore[method-assign]

    # LlamaBenchy coverage uses (context_size, concurrency); seed all 4 task
    # coverage keys so the post-loop gap pass finds nothing to re-queue.
    full_consolidated = {
        "model": "org/model",
        "max_concurrency": 1,
        "benchmarks": [
            {"context_size": 0, "concurrency": 1},
            {"context_size": 1, "concurrency": 1},
            {"context_size": 2, "concurrency": 1},
            {"context_size": 3, "concurrency": 1},
        ],
    }

    ui = BenchmarkProgressUI(total_tasks=len(tasks), benchmark_id=state.benchmark_id, fw=fw)
    with ui:
        with patch("sparkrun.benchmarking.scheduler.run_benchmark_process", side_effect=_make_process_runner([0, 0])):
            with patch("sparkrun.benchmarking.scheduler.consolidate_results", return_value=full_consolidated):
                run_schedule(
                    fw=fw,
                    tasks=tasks,
                    state=state,
                    target_url="http://localhost:8000/v1",
                    model="org/model",
                    timeout=None,
                    task_events=ui,
                    cache_dir=str(tmp_path),
                )

    # Only tasks 2 and 3 ran in this session (0 and 1 were pre-completed)
    assert len(call_args_list) == 2, "Expected exactly 2 build_benchmark_command calls, got %d" % len(call_args_list)

    # Task index 2 is first of new session — warmup should NOT be suppressed
    first_resumed_args = call_args_list[0]
    assert first_resumed_args.get("no_warmup") is not True
    assert first_resumed_args.get("skip_coherence") is not True

    # Task index 3 is subsequent — warmup and coherence should be suppressed
    second_resumed_args = call_args_list[1]
    assert second_resumed_args.get("no_warmup") is True
    assert second_resumed_args.get("skip_coherence") is True


# ---------------------------------------------------------------------------
# Failure with exit_on_first_fail
# ---------------------------------------------------------------------------


def test_run_schedule_exit_on_first_fail(tmp_path: Path):
    """Task 1 fails (rc=2) with exit_on_first_fail=True → stops, task 2 never runs."""
    tasks = _make_tasks(3)
    state = _make_state(tmp_path, n_tasks=3)

    popen_factory = _make_process_runner([0, 2])

    popen_call_count = 0
    original_factory = popen_factory

    def _counting_factory(cmd, *a, **kw):
        nonlocal popen_call_count
        popen_call_count += 1
        return original_factory(cmd, *a, **kw)

    fw = _FakeFW()
    ui = BenchmarkProgressUI(total_tasks=len(tasks), benchmark_id=state.benchmark_id, fw=fw)
    with ui:
        with patch("sparkrun.benchmarking.scheduler.run_benchmark_process", side_effect=_counting_factory):
            result = run_schedule(
                fw=fw,
                tasks=tasks,
                state=state,
                target_url="http://localhost:8000/v1",
                model="org/model",
                timeout=None,
                task_events=ui,
                cache_dir=str(tmp_path),
                exit_on_first_fail=True,
            )

    assert result.success is False
    assert 1 in result.state.failed_indices
    assert popen_call_count == 2, "Only tasks 0 and 1 should have been launched"
    assert 2 not in result.state.completed_indices


# ---------------------------------------------------------------------------
# Gap re-queue
# ---------------------------------------------------------------------------


def test_run_schedule_gap_requeue(tmp_path: Path):
    """When consolidate_results shows a gap, the missing task is re-dispatched once."""
    tasks = _make_tasks(2)
    state = _make_state(tmp_path, n_tasks=2)

    popen_call_count = 0

    fake_full_consolidated = {
        "model": "org/model",
        "max_concurrency": 1,
        "benchmarks": [
            {"context_size": 0, "concurrency": 1},
            {"context_size": 1, "concurrency": 1},
        ],
    }
    fake_gap_consolidated = {
        "model": "org/model",
        "max_concurrency": 1,
        "benchmarks": [
            # Only task 0 present — task 1 (depth=1, concurrency=1) is a gap
            {"context_size": 0, "concurrency": 1},
        ],
    }

    consolidate_call_count = 0

    def _fake_consolidate(state_dir, fw):
        nonlocal consolidate_call_count
        consolidate_call_count += 1
        if consolidate_call_count <= 3:
            return fake_gap_consolidated
        return fake_full_consolidated

    def _counting_popen(cmd, *a, **kw):
        nonlocal popen_call_count
        popen_call_count += 1
        return _make_process_runner([0])(cmd, *a, **kw)

    fw = LlamaBenchyFramework()

    def _fake_build(target_url, model, args, result_file=None):
        cmd = ["/usr/bin/echo", "task"]
        if result_file:
            cmd.extend(["--save-result", result_file])
        return cmd

    fw.build_benchmark_command = _fake_build  # type: ignore[method-assign]

    ui = BenchmarkProgressUI(total_tasks=len(tasks), benchmark_id=state.benchmark_id, fw=fw)
    with ui:
        with patch("sparkrun.benchmarking.scheduler.run_benchmark_process", side_effect=_counting_popen):
            with patch("sparkrun.benchmarking.scheduler.consolidate_results", side_effect=_fake_consolidate):
                result = run_schedule(
                    fw=fw,
                    tasks=tasks,
                    state=state,
                    target_url="http://localhost:8000/v1",
                    model="org/model",
                    timeout=None,
                    task_events=ui,
                    cache_dir=str(tmp_path),
                )

    # Task 1 (the gap) should have been re-dispatched: 2 initial + 1 gap re-run = 3 total
    assert popen_call_count >= 3, "Expected at least 3 Popen calls (2 initial + 1 gap re-run), got %d" % popen_call_count
    assert result.success is True


def test_default_coverage_preserves_noncontiguous_successes_across_resume(tmp_path):
    tasks = _make_tasks(5)
    state = _make_state(tmp_path, n_tasks=5)
    first = _run(tasks, state, tmp_path, [7, 0, 7, 0, 0])
    assert not first.success and state.crash_count == 0
    assert state.completed_indices == [1, 3, 4] and state.failed_indices == [0, 2]
    artifacts = {idx: (state.runs_dir(str(tmp_path)) / ("%03d.json" % idx)).read_bytes() for idx in state.completed_indices}
    # Exactly two pending commands are available; any rerun of a success fails.
    resumed = _run(tasks, state, tmp_path, [0, 0])
    assert resumed.success and state.crash_count == 0
    assert sorted(state.completed_indices) == list(range(5)) and not state.failed_indices
    assert len(resumed.consolidated["runs"]) == 5
    for idx, data in artifacts.items():
        assert (state.runs_dir(str(tmp_path)) / ("%03d.json" % idx)).read_bytes() == data


def test_zero_exit_with_partial_llama_measurements_fails_task(tmp_path):
    fw = LlamaBenchyFramework()
    tasks = _make_tasks(1)
    state = _make_state(tmp_path, n_tasks=1)
    runner = _make_process_runner([0])

    def partial(cmd, **kwargs):
        runner(cmd, **kwargs)
        path = Path(cmd[cmd.index("--save-result") + 1])
        data = json.loads(path.read_text())
        for row in data["benchmarks"]:
            for field in ("pp_throughput", "tg_throughput"):
                row[field]["values"] = row[field]["values"][:1]
        path.write_text(json.dumps(data))
        return 0

    ui = BenchmarkProgressUI(total_tasks=1, benchmark_id=state.benchmark_id, fw=fw)
    with ui, patch("sparkrun.benchmarking.scheduler.run_benchmark_process", side_effect=partial):
        result = run_schedule(
            fw=fw,
            tasks=tasks,
            state=state,
            target_url="http://localhost:8000/v1",
            model="org/model",
            timeout=None,
            task_events=ui,
            cache_dir=str(tmp_path),
            exit_on_first_fail=True,
        )
    assert not result.success
    assert state.completed_indices == [] and state.failed_indices == [0]
    assert result.consolidated["benchmarks"] == []


def test_resume_requeues_previously_completed_partial_measurements(tmp_path):
    from sparkrun.benchmarking.scheduler import _collect_completed_results

    fw = LlamaBenchyFramework()
    task = _make_tasks(1)[0]
    state = _make_state(tmp_path, n_tasks=1)
    state.completed_indices = [0]
    path = state.runs_dir(str(tmp_path)) / "000_d0_c1.json"
    _make_process_runner([0])(["fixture", "--save-result", str(path)])
    data = json.loads(path.read_text())
    data["benchmarks"][0]["tg_throughput"]["values"] = [10.0]
    path.write_text(json.dumps(data))
    assert _collect_completed_results(fw, [task], state, str(tmp_path))["benchmarks"] == []
    assert state.completed_indices == [] and state.failed_indices == [0]
    assert path.exists()  # Preserve the rejected artifact for diagnosis until retried.
