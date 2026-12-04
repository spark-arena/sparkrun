"""Foreground waits must never exec or remove a same-name replacement."""

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from sparkrun.core.coordination import release_reservations, reservation_keys, reserve_resources
from sparkrun.orchestration.executors.docker import DockerExecutor
from sparkrun.orchestration.foreground import ForegroundInstances
from test_run_option_contracts import run_env as run_env
from test_benchmark_startup_collection import bench_env as bench_env

NAME = "sparkrun_aaaaaaaaaaaaaaaa_bbbbbbbbbbbb_solo"
OLD = "a" * 64
NEW = "b" * 64


@pytest.fixture
def docker_state(tmp_path, monkeypatch):
    if os.name != "posix":
        pytest.skip("generated host scripts require bash")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"name": NAME, "current": OLD, "ids": [OLD]}))
    docker = tmp_path / "docker"
    docker.write_text(
        "#!%s\n" % sys.executable
        + "import json, sys\nfrom pathlib import Path\n"
        + "p=Path(%r)\ns=json.loads(p.read_text())\na=sys.argv[1:]\n" % str(state)
        + "target=a[-1]\nidentity=s['current'] if target==s['name'] else target\n"
        + "if a[0]=='inspect':\n"
        + " if identity not in s['ids']: sys.exit(1)\n"
        + " print(identity if '--format' in a and a[a.index('--format')+1]=='{{.Id}}' else 'sparkrun')\n"
        + "elif a[0]=='rm':\n"
        + " if identity in s['ids']: s['ids'].remove(identity)\n"
        + " p.write_text(json.dumps(s))\n"
        + "elif a[0]=='exec':\n"
        + " target=a[1]; identity=s['current'] if target==s['name'] else target\n"
        + " if identity not in s['ids']: sys.exit(1)\n"
        + " s['executed']=identity; p.write_text(json.dumps(s))\n"
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    return state


def shell(command):
    return subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=30)


def test_docker_exec_and_cleanup_never_touch_replacement(docker_state, tmp_path):
    executor = DockerExecutor()
    config = SimpleNamespace(config_path=tmp_path / "config.yaml")
    with reserve_resources(tmp_path, reservation_keys(["localhost"])):
        instances = ForegroundInstances.capture(executor, [("localhost", NAME)], {}, config=config)
        release_reservations()
        docker_state.write_text(json.dumps({"name": NAME, "current": NEW, "ids": [NEW]}))
        # Even replacement in the gap before dispatch cannot receive our exec.
        result = shell(executor.exec_cmd(instances.target("localhost", NAME), "serve"))
        assert result.returncode != 0
        instances.cleanup()
    assert json.loads(docker_state.read_text()) == {"name": NAME, "current": NEW, "ids": [NEW]}


def test_docker_cleanup_reacquires_hosts_and_respects_busy_owner(docker_state, tmp_path, monkeypatch):
    from sparkrun.core.coordination import reservations
    from sparkrun.orchestration import primitives

    executor = DockerExecutor()
    config = SimpleNamespace(config_path=tmp_path / "config.yaml")
    instances = ForegroundInstances.capture(executor, [("localhost", NAME)], {}, config=config)
    # Another context, rather than a reentrant reservation in this context.
    from contextvars import Context

    other = Context()
    reservation = reserve_resources(tmp_path, reservation_keys(["localhost"]))
    other.run(reservation.__enter__)
    try:
        instances.cleanup()
        assert OLD in json.loads(docker_state.read_text())["ids"]
    finally:
        other.run(reservation.__exit__, None, None, None)
    real_run = primitives.run_script_on_host
    held = []

    def run(*args, **kwargs):
        held.append({r["resource"] for r in reservations(tmp_path)})
        return real_run(*args, **kwargs)

    monkeypatch.setattr(primitives, "run_script_on_host", run)
    instances.cleanup()
    assert held == [{"host:localhost"}]
    assert json.loads(docker_state.read_text())["ids"] == []


def test_foreground_failure_preserves_no_rm_instances(docker_state):
    from sparkrun.orchestration.executor import ExecutorConfig

    instances = ForegroundInstances.capture(DockerExecutor(ExecutorConfig(auto_remove=False)), [("localhost", NAME)], {})
    instances.cleanup(failed=True)
    assert json.loads(docker_state.read_text())["ids"] == [OLD]


def test_capture_failure_never_falls_back_to_name(docker_state):
    docker_state.write_text(json.dumps({"name": NAME, "current": OLD, "ids": []}))
    with pytest.raises(RuntimeError, match="Cannot capture foreground"):
        ForegroundInstances.capture(DockerExecutor(), [("localhost", NAME)], {})


@pytest.mark.skipif(not shutil.which("setsid") or not shutil.which("flock"), reason="native executor needs setsid and flock")
def test_native_cleanup_preserves_same_name_replacement(tmp_path):
    from test_teardown_executor_seam import _local_executor, _spawn_group, _group_members, _reap

    executor = _local_executor(tmp_path)
    old_pid = _spawn_group(tmp_path)
    new_pid = None
    try:
        from test_teardown_executor_seam import NAME as native_name

        instances = ForegroundInstances.capture(executor, [("localhost", native_name)], {})
        assert shell(executor.stop_cmd(native_name)).returncode == 0
        new_pid = _spawn_group(tmp_path)
        instances.cleanup()
        assert _group_members(new_pid), "old foreground cleanup killed the replacement process group"
        assert Path(executor._resolve_pid_file(native_name)).read_text().strip() == str(new_pid)
    finally:
        _reap(old_pid)
        if new_pid is not None:
            _reap(new_pid)


@pytest.mark.parametrize("detached", [False, True])
def test_foreground_return_does_not_prune_with_old_snapshot(run_env, monkeypatch, detached):
    from sparkrun import api
    from sparkrun.api._run import run, plan
    from sparkrun.core.cluster_status import ClusterStatus, HostOccupancy
    from sparkrun.orchestration.job_metadata import save_job_metadata, load_job_metadata
    from _status_fixtures import host_coverage

    env = run_env
    options = api.RunOptions(recipe=env.recipe, hosts=("localhost",), solo=True, detached=detached, dry_run=True)
    planned = plan(options, sctx=env.sctx)
    cid = "sparkrun_cccccccccccccccc_dddddddddddd"
    monkeypatch.setattr(
        "sparkrun.orchestration.executor.query_status_for_cluster",
        lambda *a, **kw: ClusterStatus(hosts=(HostOccupancy(host="localhost"),), coverage=host_coverage(["localhost"])),
    )

    def launch(**kwargs):
        kwargs["before_start"]()
        # A different workload starts during supervision. On return, its
        # metadata is old enough to prune, but the old snapshot never saw it.
        save_job_metadata(cid, env.recipe, ["localhost"], cache_dir=str(env.sctx.config.cache_dir), executor=DockerExecutor())
        now = time.time() + 31 * 86400
        monkeypatch.setattr(time, "time", lambda: now)
        env.launch.cluster_id = kwargs["cluster_id_override"]
        return env.launch

    monkeypatch.setattr("sparkrun.core.launcher.launch_inference", launch)
    assert run(replace(options, dry_run=False), sctx=env.sctx, plan=planned).rc == 0
    assert (load_job_metadata(cid, cache_dir=str(env.sctx.config.cache_dir)) is not None) is (not detached)
