"""Hardware-aware setup selection and action boundary regressions."""

from __future__ import annotations

from unittest import mock

import pytest

from sparkrun.core.config import SparkrunConfig
from sparkrun.core.hardware import AcceleratorSpec, HostHardware, default_dgx_spark_hardware
from sparkrun.core.setup_actions import SetupActionContext
from sparkrun.core.setup_models import CheckContext, HostState, FAIL, OK, WARN, SKIP
from sparkrun.core.setup_steps import build_setup_plan, apply_setup_step, evaluate_host, setup_probe_script
from sparkrun.orchestration.ssh import RemoteResult


@pytest.fixture(autouse=True)
def isolated_jetson_registrations(monkeypatch, tmp_path):
    """register() writes process-wide registries; give each test fresh ones."""
    from sparkrun import platforms
    from sparkrun.core import hardware_probe_extensions, registry_defaults, setup_steps

    monkeypatch.setattr(setup_steps, "_STEPS", {})
    monkeypatch.setattr(setup_steps, "_CONSTRAINTS", {})
    monkeypatch.setattr(hardware_probe_extensions, "_PROBES", {})
    monkeypatch.setattr(platforms, "_REGISTRY", [platforms.DgxSparkPlatform(), platforms.GenericNvidiaPlatform()])
    monkeypatch.setattr(registry_defaults, "_DECLARED", {})


FACTS = {
    "CHECK_COMPLETE": "1",
    "CHECK_DISCOVERY_COMPLETE": "1",
    "CHECK_OS": "Linux",
    "CHECK_APT": "1",
    "CHECK_SYSTEMD": "1",
    "CHECK_NETPLAN": "1",
    "CHECK_USER": "tester",
    "CHECK_DOCKER_INSTALLED": "1",
    "CHECK_DOCKER_GROUP": "1",
    "CHECK_DOCKER_USABLE": "1",
    "CHECK_NVIDIA_CTK": "1",
    "CHECK_CDI_SPEC": "1",
    "CHECK_GPU_PRESENT": "1",
    "CHECK_EARLYOOM_ACTIVE": "1",
    "CHECK_SUDOERS_CHOWN": "1",
    "CHECK_SUDOERS_DROPCACHES": "1",
}


def jetson_hardware():
    return HostHardware(
        [AcceleratorSpec("nvidia", "jetson-orin", memory_gb=32, capabilities=frozenset({"jetson", "cuda", "unified-memory"}))]
    )


def state_context(hardware=None, **facts):
    state = HostState("h1", facts={**FACTS, **facts}, hardware=hardware or default_dgx_spark_hardware())
    ctx = CheckContext("lab", False, config=SparkrunConfig(), executor_names={"h1": "docker"}, gpu_access_modes={"h1": "cdi"}, strict=True)
    return state, ctx


def plugin(monkeypatch):
    from sparkrun.plugins.jetson import register
    from sparkrun.plugins.jetson.setup import JETSON_SETUP_STEP

    register(None)
    return JETSON_SETUP_STEP


@pytest.mark.parametrize("key", ["earlyoom", "nvidia_cdi", "cx7"])
def test_explicit_enable_cannot_qualify_jetson_hardware(key, monkeypatch):
    plugin(monkeypatch)
    monkeypatch.setenv("SPARKRUN_FEATURE_SETUP_STEPS_" + key.upper(), "1")
    state, ctx = state_context(jetson_hardware(), CHECK_EARLYOOM_ACTIVE="0", CHECK_CDI_SPEC="0")
    ctx.multi_host = True
    entry = next(p for p in build_setup_plan(state, ctx) if p.step.key == key)
    assert not entry.selected
    assert "not included in jetson-" in entry.reason
    action = mock.Mock()
    assert apply_setup_step(key, state, ctx, SetupActionContext("tester", dispatch=action)).status == SKIP
    action.assert_not_called()


def test_jetson_plugin_checks_hardware_without_nvidia_smi(monkeypatch):
    plugin(monkeypatch)
    state, ctx = state_context(jetson_hardware(), CHECK_GPU_PRESENT="0", CHECK_JETSON_L4T="R36 test fixture", CHECK_JETSON_RUNTIME="1")
    ctx.gpu_access_modes["h1"] = "runtime"
    items = {i.key: i for i in evaluate_host(state, ctx)}
    assert items["jetson_release"].status == OK
    assert items["jetson_container"].status == WARN  # Docker's registered runtimes unknown
    # The container toolkit check is part of the Jetson docker plan; earlyoom
    # (a DGX Spark policy) is not.
    assert "nvidia_ctk" in items
    assert "earlyoom" not in items
    assert state.has_nvidia


def test_disabled_plugin_step_has_no_probe_or_gaps(monkeypatch):
    plugin(monkeypatch)
    monkeypatch.setenv("SPARKRUN_FEATURE_SETUP_STEPS_JETSON_STACK", "0")
    state, ctx = state_context(jetson_hardware())
    assert "CHECK_JETSON_L4T" not in setup_probe_script(state, ctx)
    assert not any(i.key.startswith("jetson_") for i in evaluate_host(state, ctx))


def test_shared_probe_enriches_jetson_and_keeps_mixed_hosts_separate(monkeypatch):
    from sparkrun.core import hardware_probe_extensions
    from sparkrun import platforms

    monkeypatch.setattr(hardware_probe_extensions, "_PROBES", {})
    monkeypatch.setattr(platforms, "_REGISTRY", list(platforms._REGISTRY))
    plugin(monkeypatch)
    from sparkrun.plugins.jetson import register

    register(None)
    from sparkrun.core.setup_probe import probe_setup_hosts
    from sparkrun.core.cluster_manager import ClusterDefinition

    jetson = (
        "OS=Linux\nARCH=aarch64\nNVIDIA_PRESENT=0\n"
        "JETSON_DEVICE_MODEL=NVIDIA Jetson AGX Orin Developer Kit\n"
        "JETSON_DEVICE_COMPATIBLE=nvidia,p3701-0000\nJETSON_MEMORY_KIB=33554432\n"
    )
    spark = "OS=Linux\nARCH=aarch64\nNVIDIA_PRESENT=1\nNVIDIA_GPU_COUNT=1\nNVIDIA_GPU_0_NAME=NVIDIA GB10\nNVIDIA_GPU_0_MEMORY_MIB=131072\n"
    scripts = []

    def remote(host, script, **kwargs):
        scripts.append(script)
        raw = jetson if host == "jetson" else spark
        facts = {**FACTS, "CHECK_GPU_PRESENT": "0" if host == "jetson" else "1", "CHECK_JETSON_L4T": "R36 fixture"}
        return RemoteResult(
            host,
            0,
            "SPARKRUN_PROBE_ACCEL_START\n" + raw + "SPARKRUN_PROBE_ACCEL_END\n" + "\n".join(k + "=" + value for k, value in facts.items()),
            "",
        )

    monkeypatch.setenv("SPARKRUN_FEATURE_SETUP_STEPS_CX7", "0")
    monkeypatch.setenv("SPARKRUN_FEATURE_SETUP_STEPS_RDMA", "0")
    with mock.patch("sparkrun.orchestration.ssh.run_remote_script", side_effect=remote):
        states, context = probe_setup_hosts(
            ["jetson", "spark"],
            ssh_kwargs={},
            config=SparkrunConfig(),
            cluster=ClusterDefinition("lab", ["jetson", "spark"]),
            cluster_name="lab",
        )
    from sparkrun.platforms import resolve_platform

    assert resolve_platform(states["jetson"].hardware).platform_name == "jetson-orin"
    assert resolve_platform(states["spark"].hardware).platform_name == "dgx-spark"
    assert states["jetson"].hardware.accelerators[0].memory_gb == 32
    assert context.executor_names == {"jetson": "docker", "spark": "docker"}
    assert "jetson_release" in {i.key for i in evaluate_host(states["jetson"], context)}
    assert "jetson_release" not in {i.key for i in evaluate_host(states["spark"], context)}
    assert "earlyoom" not in {i.key for i in evaluate_host(states["jetson"], context)}
    assert "earlyoom" in {i.key for i in evaluate_host(states["spark"], context)}
    # Parse each generated shell program without executing target probes.
    import subprocess

    for script in scripts:
        result = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("model", ["orin", "thor"])
def test_authored_platform_aliases_use_owned_setup_plans(model, monkeypatch):
    plugin(monkeypatch)
    hardware = HostHardware([AcceleratorSpec("nvidia", model, memory_gb=32)])
    state, context = state_context(hardware, CHECK_EARLYOOM_ACTIVE="0", CHECK_CDI_SPEC="0")
    context.multi_host = True
    for key in ("earlyoom", "nvidia_cdi", "cx7"):
        entry = next(step for step in build_setup_plan(state, context) if step.step.key == key)
        assert not entry.selected, f"{model}: {key} must retain Jetson setup restrictions"
        assert "not included in jetson-" in entry.reason
    assert "jetson_release" in {item.key for item in evaluate_host(state, context)}


@pytest.mark.parametrize("model,capabilities", [("jetson-future", frozenset()), ("unrecognized", frozenset({"jetson"}))])
def test_prefixes_and_capability_tags_do_not_select_jetson_plan(model, capabilities, monkeypatch):
    plugin(monkeypatch)
    state, context = state_context(HostHardware([AcceleratorSpec("nvidia", model, capabilities=capabilities)]))
    plan = {row.step.key: row for row in build_setup_plan(state, context)}
    assert not plan["jetson_stack"].selected
    assert plan["docker"].platform == "nvidia-generic"
    assert "CHECK_JETSON_L4T" not in setup_probe_script(state, context)
    assert not plan["nvidia_cdi"].selected
    assert not plan["earlyoom"].selected


def test_new_enabled_core_step_does_not_join_jetson_plan(monkeypatch):
    from sparkrun.core import setup_steps
    from sparkrun.core.features import FeatureFlag, register_feature

    plugin(monkeypatch)
    register_feature(FeatureFlag("setup.steps.new_core_step", "New core step", default=True))
    original = setup_steps.builtin_steps()
    monkeypatch.setattr(setup_steps, "builtin_steps", lambda: (*original, setup_steps.SetupStep("new_core_step", "New step")))
    state, context = state_context(jetson_hardware())
    entry = next(row for row in build_setup_plan(state, context) if row.step.key == "new_core_step")
    assert not entry.selected and "not included" in entry.reason


@pytest.mark.parametrize(
    "mode,registered,expected",
    [
        ("runtime", "1", OK),  # what the board this was qualified on reports
        ("runtime", "0", FAIL),  # dockerd has no "nvidia" runtime: --runtime nvidia fails
        ("gpus", "1", FAIL),  # the L4T toolkit refuses the hook --gpus uses
    ],
)
def test_jetson_container_access_by_mode(monkeypatch, mode, registered, expected):
    plugin(monkeypatch)
    state, ctx = state_context(
        jetson_hardware(), CHECK_JETSON_L4T="R39 fixture", CHECK_JETSON_RUNTIME="1", CHECK_JETSON_DOCKER_RUNTIME=registered
    )
    ctx.gpu_access_modes["h1"] = mode
    items = {i.key: i for i in evaluate_host(state, ctx)}
    assert items["jetson_container"].status == expected
