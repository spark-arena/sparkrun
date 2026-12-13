"""Tests verifying the benchmark CLI uses ``sparkrun.api.run`` /
``sparkrun.api.stop`` (rather than ``launch_inference`` / ``runtime.stop``
directly) and that the ``--scheduler`` flag is plumbed through to
``RunOptions``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from sparkrun.cli import main as cli_main
from sparkrun.api._benchmark import _stop_inference


# ---------------------------------------------------------------------------
# benchmark module no longer imports launch_inference
# ---------------------------------------------------------------------------


def test_benchmark_module_does_not_import_launch_inference():
    """Sanity: ``sparkrun.cli._benchmark`` must no longer pull in
    ``launch_inference`` at import-or-runtime — its launch path is now
    ``api.run``.
    """
    source = Path("src/sparkrun/cli/_benchmark.py").read_text()
    assert (
        "from sparkrun.core.launcher import" not in source
        or "launch_inference" not in source.split("from sparkrun.core.launcher import")[-1].split("\n")[0]
    )


# ---------------------------------------------------------------------------
# _stop_inference dispatches via api.stop, not runtime.stop
# ---------------------------------------------------------------------------


def test_stop_inference_calls_api_stop_with_cluster_id_and_hosts():
    """Verify ``_stop_inference`` delegates to ``api.stop`` with the
    expected keyword arguments and does NOT touch ``runtime.stop``.
    """

    fake_sctx = object()

    with patch("sparkrun.api.stop") as mock_stop:
        _stop_inference(
            host_list=["h1", "h2"],
            cluster_id="sparkrun_0123456789abcdef_aabbccddeeff",
            dry_run=False,
            sctx=fake_sctx,
        )

    mock_stop.assert_called_once()
    _, kwargs = mock_stop.call_args
    assert kwargs["workload_id"] == "sparkrun_0123456789abcdef_aabbccddeeff"
    assert kwargs["hosts"] == ("h1", "h2")
    assert kwargs["sctx"] is fake_sctx


def test_stop_inference_dry_run_skips_api_stop():
    """Dry-run reports through the event sink and skips ``api.stop``."""
    emitter = MagicMock()
    with patch("sparkrun.api.stop") as mock_stop:
        _stop_inference(
            host_list=["h1"],
            cluster_id="sparkrun_0123456789abcdef_aabbccddeeff",
            dry_run=True,
            sctx=None,
            emitter=emitter,
        )
    mock_stop.assert_not_called()
    emitter.info.assert_called_once_with("[dry-run] Would stop cluster sparkrun_0123456789abcdef_aabbccddeeff on h1")


# ---------------------------------------------------------------------------
# benchmark run wires --scheduler into RunOptions and invokes api.run
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_recipe_env(tmp_path: Path, monkeypatch):
    """Patch ``_load_recipe`` so the CLI and API orchestration can run
    without a configured recipe-search path.  Returns the in-memory Recipe.

    After step 7, ``_execute_benchmark`` imports ``_load_recipe`` from
    ``sparkrun.cli._common`` at call time, so we patch both locations.
    """
    from sparkrun.core.recipe import Recipe

    # These tests assert CLI/API wiring, not the installed uvx tool version.
    monkeypatch.setattr("sparkrun.benchmarking.llama_benchy.LlamaBenchyFramework.detect_version", lambda self: None)

    recipe = Recipe(
        {
            "name": "test-recipe",
            "sparkrun_version": "2",
            "runtime": "vllm-distributed",
            "model": "test/model",
            "container": "test/container:latest",
            "command": "serve",
            "defaults": {"port": 8000},
        }
    )

    def _fake_loader(config, recipe_name, resolve=False, offline=False):
        return recipe, Path("/dev/null"), None

    # Patch the console-free core loader that ``_execute_benchmark`` now
    # imports (relocated out of cli/_common in the api→cli decoupling).
    monkeypatch.setattr("sparkrun.core.resolve.load_recipe", _fake_loader)
    monkeypatch.chdir(tmp_path)
    return recipe


def _make_fake_run_result(workload_id: str = "sparkrun_0123456789abcdef_aabbccddeeff"):
    """Build a fake RunResult with the minimal fields _benchmark.py reads."""
    rr = MagicMock()
    rr.workload_id = workload_id
    rr.intent_id = "0123456789abcdef"
    rr.placement_token = "aabbccddeeff"
    rr.host_list = ("h1",)
    rr.placement = None
    rr.scheduler = "greedy"
    rr.runtime = "vllm-distributed"
    rr.started_at = 0.0
    rr.dry_run = True
    rr.serve_command = ""
    rr.serve_port = 8000
    rr.metadata = {}
    rr.launch_result = None
    rr.container_image = None
    rr.rc = 0
    rr.already_running = False
    return rr


@pytest.mark.usefixtures("idle_occupancy")
def test_benchmark_run_uses_api_run_and_threads_scheduler_flag(fake_recipe_env, monkeypatch):
    """``sparkrun benchmark run --scheduler greedy <recipe> --solo --dry-run``
    must call ``api.run`` exactly once with ``RunOptions.scheduler == 'greedy'``.
    """
    captured_options: list[Any] = []

    def _fake_run(options, *, sctx=None, plan=None):
        captured_options.append(options)
        return _make_fake_run_result()

    # Patch the api.run / api.stop entry points the CLI now uses.
    # Also patch wait_for_port / wait_for_healthy so the benchmark flow
    # doesn't try to SSH anywhere when not dry-run.  We *do* use dry_run
    # so the bench command body is skipped.
    with (
        patch("sparkrun.api.run", side_effect=_fake_run) as mock_run,
        patch("sparkrun.api.stop") as mock_stop,
    ):
        runner = CliRunner()
        result = runner.invoke(
            cli_main,
            [
                "benchmark",
                "run",
                "--solo",
                "--dry-run",
                "--scheduler",
                "greedy",
                "--hosts",
                "h1",
                "test-recipe",
            ],
            catch_exceptions=False,
        )

    # Diagnostic on failure: surface CLI stdout to aid debugging.
    assert result.exit_code == 0, "CLI exited non-zero: %s\n%s" % (result.exit_code, result.output)
    assert mock_run.call_count == 1, "api.run should be invoked exactly once for a non-skip-run benchmark"

    opts = captured_options[0]
    assert opts.scheduler == "greedy"
    assert opts.solo is True
    assert opts.dry_run is True
    # The CLI translates host strings to a tuple
    assert opts.hosts == ("h1",)

    # api.stop is also called (post-benchmark cleanup) — dry-run skips it
    # in the cleanup helper.
    mock_stop.assert_not_called()


@pytest.mark.usefixtures("idle_occupancy")
def test_benchmark_dry_run_does_not_require_the_execution_toolchain(fake_recipe_env):
    """``--dry-run`` must work without ``uvx`` on PATH.

    A dry run exists to show what *would* happen without executing anything,
    so demanding the benchmark framework's toolchain defeats it — you could
    not preview a benchmark from a machine that isn't set up to run one.

    This regressed invisibly because every dev machine has ``uvx``; only CI,
    which does not, caught it. Simulating the missing binary keeps the
    guarantee testable everywhere.
    """
    captured_options: list[Any] = []

    def _fake_run(options, *, sctx=None, plan=None):
        captured_options.append(options)
        return _make_fake_run_result()

    with (
        patch("shutil.which", return_value=None),
        patch("sparkrun.api.run", side_effect=_fake_run),
        patch("sparkrun.api.stop"),
    ):
        result = CliRunner().invoke(
            cli_main,
            ["benchmark", "run", "--solo", "--dry-run", "--hosts", "h1", "test-recipe"],
            catch_exceptions=False,
        )

    assert result.exit_code == 0, "dry run must not need uvx: %s\n%s" % (result.exit_code, result.output)
    assert "uvx not found" not in result.output
    assert len(captured_options) == 1


@pytest.mark.usefixtures("idle_occupancy")
def test_benchmark_run_scheduler_flag_defaults_to_none(fake_recipe_env):
    """Without --scheduler, ``RunOptions.scheduler`` must be ``None`` (let
    the registry default kick in).
    """
    captured_options: list[Any] = []

    def _fake_run(options, *, sctx=None, plan=None):
        captured_options.append(options)
        return _make_fake_run_result()

    with patch("sparkrun.api.run", side_effect=_fake_run), patch("sparkrun.api.stop"):
        runner = CliRunner()
        result = runner.invoke(
            cli_main,
            [
                "benchmark",
                "run",
                "--solo",
                "--dry-run",
                "--hosts",
                "h1",
                "test-recipe",
            ],
            catch_exceptions=False,
        )

    assert result.exit_code == 0, result.output
    assert captured_options[0].scheduler is None


def test_benchmark_run_skip_run_does_not_call_api_run(fake_recipe_env, idle_occupancy):
    """``--skip-run`` short-circuits the launch — ``api.run`` must not be called."""
    with patch("sparkrun.api.run") as mock_run, patch("sparkrun.api.stop"):
        runner = CliRunner()
        result = runner.invoke(
            cli_main,
            [
                "benchmark",
                "run",
                "--solo",
                "--skip-run",
                "--dry-run",
                "--hosts",
                "h1",
                "test-recipe",
            ],
            catch_exceptions=False,
        )

    assert result.exit_code == 0, result.output
    mock_run.assert_not_called()


def test_benchmark_perf_skip_run_bypasses_scheduler_capacity(fake_recipe_env):
    """``benchmark perf <recipe> --skip-run`` benchmarks an existing instance
    and must not reject the command because a scheduler would refuse a new
    placement.
    """
    import sparkrun.api as api

    fake_recipe_env.defaults["tensor_parallel"] = 2

    with (
        patch("sparkrun.api.status", return_value=None),
        patch("sparkrun.api.schedule", side_effect=api.InsufficientCapacity("occupied")) as mock_schedule,
        patch("sparkrun.api.run") as mock_run,
        patch("sparkrun.api.stop") as mock_stop,
        patch("sparkrun.benchmarking.llama_benchy.LlamaBenchyFramework.check_prerequisites", return_value=[]),
        patch("sparkrun.benchmarking.llama_benchy.LlamaBenchyFramework.detect_version", return_value=None),
    ):
        runner = CliRunner()
        result = runner.invoke(
            cli_main,
            [
                "benchmark",
                "perf",
                "test-recipe",
                "--skip-run",
                "--dry-run",
                "--hosts",
                "h1,h2",
            ],
            catch_exceptions=False,
        )

    assert result.exit_code == 0, "skip-run should bypass placement capacity checks:\n%s" % result.output
    mock_schedule.assert_not_called()
    mock_run.assert_not_called()
    mock_stop.assert_not_called()


@pytest.mark.usefixtures("external_control")
@pytest.mark.usefixtures("idle_occupancy")
def test_benchmark_cli_reports_image_plan_failure(fake_recipe_env, monkeypatch):
    from sparkrun.core.images import ImagePlanError

    def fail_plan(*args, **kwargs):
        raise ImagePlanError("no image for h1")

    monkeypatch.setattr("sparkrun.core.image_preparation.resolve_runtime_image_plan", fail_plan)
    result = CliRunner().invoke(cli_main, ["benchmark", "run", "--solo", "--dry-run", "--hosts", "h1", "test-recipe"])
    assert result.exit_code == 1
    assert "inference launch failed" in result.output
    assert "no image for h1" in result.output
