"""Foreground serve exec for the Ray and MPI cluster runtimes.

``run --foreground`` (what ``export systemd`` units run) makes the head's serve
exec *the* server process: it blocks for the server's life, and its exit status
is what a supervisor's ``Restart=on-failure`` reacts to. Two things must hold
there that do not for a detached dispatch, which returns at once:

- no wall-clock cap (a 60s cap killed every healthy foreground server a minute
  into weight loading, as the solo path did before #340);
- the launch's host reservation is released first, or it is held for the
  server's life and an unclean exit leaves a dead-owner claim that refuses the
  unit's own restart (the solo / native-cluster fix in #349).
"""

from __future__ import annotations

from unittest import mock

import pytest

from sparkrun.core.backend_select import BackendBundle
from sparkrun.core.coordination import reservation_keys, reservations, reserve_resources
from sparkrun.orchestration.collectives import NcclBackend


def _backends(hosts):
    return {h: BackendBundle(accelerator_vendor="nvidia", collective=NcclBackend()) for h in hosts}


def _ctx_build(cls, runtime, hosts, image, cluster_id, env, cache_dir, config, dry_run, **kw):
    return cls(
        hosts=hosts,
        head_host=hosts[0],
        worker_hosts=hosts[1:],
        num_nodes=len(hosts),
        ssh_kwargs={},
        volumes={},
        all_env={},
        cluster_id=cluster_id,
        image=image,
        dry_run=dry_run,
        config=config,
    )


@pytest.fixture
def cluster_shims(monkeypatch):
    from sparkrun.orchestration.comm_env import ClusterCommEnv

    monkeypatch.setattr("sparkrun.runtimes._cluster_ops.ClusterContext.build", classmethod(_ctx_build))
    monkeypatch.setattr("sparkrun.runtimes._cluster_ops.resolve_comm_env", lambda ctx, comm_env, backends=None: ClusterCommEnv.empty())
    monkeypatch.setattr("sparkrun.runtimes._cluster_ops.cleanup_named_containers", lambda *a, **k: None)
    monkeypatch.setattr("sparkrun.runtimes._cluster_ops.cleanup_ranked_containers", lambda *a, **k: None)
    monkeypatch.setattr("sparkrun.runtimes._cluster_ops.find_port", lambda ctx, host, port: port)
    monkeypatch.setattr("sparkrun.runtimes._cluster_ops.run_pre_serve_hooks", lambda *a, **k: None)


def _launch_each_mode(tmp_path, launch):
    """Run *launch(detached)* under a host reservation, as ``api.run`` does."""
    for detached in (True, False):
        with reserve_resources(tmp_path, reservation_keys(["h1"])):
            assert launch(detached) == 0
        assert reservations(tmp_path) == []


def test_ray_foreground_serve_exec_is_uncapped_and_unreserved(cluster_shims, monkeypatch, tmp_path):
    from sparkrun.runtimes.vllm_ray import VllmRayRuntime

    from sparkrun.orchestration.executors.docker import DockerExecutor

    monkeypatch.setattr(DockerExecutor, "generate_exec_serve_script", lambda self, **kwargs: "SERVE_EXEC")
    serve_calls = []

    def _run_remote_script(host, script, *, timeout=None, **kwargs):
        if script == "SERVE_EXEC":
            serve_calls.append((timeout, {row["resource"] for row in reservations(tmp_path)}))
        return mock.MagicMock(success=True, returncode=0, stdout="10.0.0.1", stderr="", last_line="10.0.0.1")

    monkeypatch.setattr("sparkrun.orchestration.ssh.run_remote_script", _run_remote_script)
    runtime = VllmRayRuntime()

    _launch_each_mode(
        tmp_path,
        lambda detached: runtime._run_cluster(
            hosts=["h1"],
            image="img",
            serve_command="serve",
            cluster_id="cid",
            env={},
            dry_run=True,
            detached=detached,
            backends=_backends(["h1"]),
        ),
    )

    assert serve_calls == [(60, {"host:h1"}), (None, set())]


def test_trtllm_foreground_mpirun_is_uncapped_and_unreserved(cluster_shims, monkeypatch, tmp_path):
    from sparkrun.runtimes.trtllm import TrtllmRuntime

    monkeypatch.setattr("sparkrun.orchestration.primitives.detect_host_ip", lambda *a, **kw: "10.0.0.1")
    monkeypatch.setattr("sparkrun.runtimes._cluster_ops.launch_containers_parallel", lambda *a, **kw: 0)

    from sparkrun.orchestration.executors.docker import DockerExecutor

    monkeypatch.setattr(TrtllmRuntime, "_build_mpirun_command", lambda self, *a, **kw: "MPIRUN")
    real_exec_cmd = DockerExecutor.exec_cmd
    monkeypatch.setattr(
        DockerExecutor,
        "exec_cmd",
        lambda self, container_name, command, *a, **kw: (
            "MPIRUN_EXEC" if command == "MPIRUN" else real_exec_cmd(self, container_name, command, *a, **kw)
        ),
    )
    mpirun_calls = []

    def _run_remote_command(host, command, *, timeout=None, **kwargs):
        if command == "MPIRUN_EXEC":
            mpirun_calls.append((timeout, {row["resource"] for row in reservations(tmp_path)}))
        return mock.MagicMock(success=True, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("sparkrun.orchestration.ssh.run_remote_command", _run_remote_command)
    runtime = TrtllmRuntime()

    _launch_each_mode(
        tmp_path,
        lambda detached: runtime._run_cluster(
            hosts=["h1", "h2"],
            image="img",
            serve_command="serve",
            cluster_id="cid",
            env={},
            dry_run=True,
            detached=detached,
            backends=_backends(["h1", "h2"]),
        ),
    )

    assert mpirun_calls == [(60, {"host:h1"}), (None, set())]


@pytest.mark.parametrize("runtime_name", ["ray", "trtllm"])
@pytest.mark.parametrize("outcome", [0, 7, "interrupt"])
def test_foreground_cluster_pins_exec_and_cleans_original_instances(cluster_shims, monkeypatch, tmp_path, runtime_name, outcome):
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.orchestration.executors.docker import DockerExecutor
    from sparkrun.orchestration.ssh import RemoteResult
    from sparkrun.runtimes.vllm_ray import VllmRayRuntime
    from sparkrun.runtimes.trtllm import TrtllmRuntime

    monkeypatch.setattr("sparkrun.orchestration.primitives.wait_for_port", lambda *a, **kw: True)
    monkeypatch.setattr("sparkrun.orchestration.primitives.detect_host_ip", lambda *a, **kw: "10.0.0.1")
    monkeypatch.setattr("sparkrun.orchestration.primitives.is_container_running", lambda *a, **kw: True)
    monkeypatch.setattr("sparkrun.runtimes._cluster_ops.launch_containers_parallel", lambda *a, **kw: 0)
    monkeypatch.setattr(TrtllmRuntime, "_build_mpirun_command", lambda *a, **kw: "MPIRUN")
    config = SparkrunConfig(config_path=tmp_path / "config.yaml")
    hosts = ["h1"] if runtime_name == "ray" else ["h1", "h2"]
    identities = {host: char * 64 for host, char in zip(hosts, "ab", strict=False)}
    events = []

    def capture_or_stop(host, script, **kwargs):
        held = {row["resource"] for row in reservations(tmp_path)}
        assert held == reservation_keys(hosts)
        if "docker rm" in script:
            assert identities[host] in script and "cid" not in script
            events.append(("cleanup", host))
        return RemoteResult(host, 0, identities[host], "")

    monkeypatch.setattr("sparkrun.orchestration.primitives.run_script_on_host", capture_or_stop)

    def serve_script(self, *, container_name, **kwargs):
        assert container_name == identities["h1"]
        return "SERVE_EXEC"

    if runtime_name == "ray":
        monkeypatch.setattr(DockerExecutor, "generate_exec_serve_script", serve_script)
    else:
        real_exec = DockerExecutor.exec_cmd

        def exec_cmd(self, container_name, command, **kwargs):
            if command == "MPIRUN":
                assert container_name == identities["h1"]
                return "SERVE_EXEC"
            return real_exec(self, container_name, command, **kwargs)

        monkeypatch.setattr(DockerExecutor, "exec_cmd", exec_cmd)

    def dispatch(host, script, *, timeout=None, **kwargs):
        if script == "SERVE_EXEC":
            assert timeout is None and reservations(tmp_path) == []
            events.append(("serve", host))
            if outcome == "interrupt":
                raise KeyboardInterrupt
            return RemoteResult(host, outcome, "", "")
        return RemoteResult(host, 0, "10.0.0.1", "")

    monkeypatch.setattr("sparkrun.orchestration.ssh.run_remote_script", dispatch)
    monkeypatch.setattr("sparkrun.orchestration.ssh.run_remote_command", dispatch)
    runtime = VllmRayRuntime() if runtime_name == "ray" else TrtllmRuntime()
    # The shim builds ctx.config from this call and leaves its SSH options empty.
    with reserve_resources(tmp_path, reservation_keys(hosts)):
        kwargs = dict(
            hosts=hosts,
            image="img",
            serve_command="serve",
            cluster_id="cid",
            env={},
            dry_run=False,
            detached=False,
            config=config,
            backends=_backends(hosts),
        )
        if outcome == "interrupt":
            with pytest.raises(KeyboardInterrupt):
                runtime._run_cluster(**kwargs)
        else:
            assert runtime._run_cluster(**kwargs) == (0 if outcome == 0 else 1)
    assert events == [("serve", "h1"), *[("cleanup", host) for host in hosts]]
