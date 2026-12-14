from __future__ import annotations

from dataclasses import replace
import subprocess

import pytest

from sparkrun.core import hardware_probe_extensions
from sparkrun.core.fingerprint import build_host_hardware, compute_fingerprint_hash, parse_fingerprint_output
from sparkrun.core.hardware import AcceleratorSpec, HostHardware, default_dgx_spark_hardware
from sparkrun.core.limits import resolve_max_gpu_memory_utilization
from sparkrun import platforms
from sparkrun.plugins.jetson import register
from sparkrun.plugins.jetson.platforms import JetsonOrinPlatform, JetsonThorPlatform
from sparkrun.plugins.jetson.probe import PROBE_SCRIPT, enrich_hardware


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


def facts(model="NVIDIA Jetson AGX Orin Developer Kit", memory_kib="64277709", **extras):
    return dict(OS="Linux", ARCH="aarch64", JETSON_DEVICE_MODEL=model, JETSON_MEMORY_KIB=memory_kib, **extras)


@pytest.mark.parametrize(
    "model,memory_gib,expected,sm",
    [
        ("NVIDIA Jetson AGX Orin Developer Kit", 61.3, "jetson-orin", "87"),
        ("NVIDIA Jetson AGX Orin", 30.5, "jetson-orin", "87"),
        ("NVIDIA Jetson Orin NX", 15.3, "jetson-orin", "87"),
        ("NVIDIA Jetson Orin NX", 7.5, "jetson-orin", "87"),
        ("NVIDIA Jetson Orin Nano Developer Kit", 7.5, "jetson-orin", "87"),
        ("NVIDIA Jetson Orin Nano", 3.6, "jetson-orin", "87"),
        ("NVIDIA Jetson AGX Thor Developer Kit", 125.0, "jetson-thor", "110"),
        ("NVIDIA Jetson T4000", 62.0, "jetson-thor", "110"),
    ],
)
def test_device_tree_detects_family_with_measured_capacity(model, memory_gib, expected, sm):
    register(None)
    hw = build_host_hardware(facts(model, str(round(memory_gib * 1024 * 1024))))
    assert hw.total_gpus == 1
    accel = hw.accelerators[0]
    assert accel.model == expected
    assert accel.memory_gb == memory_gib
    assert accel.capabilities == {"cuda", "unified-memory", "jetson", "cuda:sm_" + sm}
    assert hw.fingerprint == compute_fingerprint_hash(hw.accelerators)
    assert platforms.resolve_platform(hw).platform_name == expected
    assert resolve_max_gpu_memory_utilization(accel, hw, None) == 0.8
    assert resolve_max_gpu_memory_utilization(replace(accel, max_gpu_memory_utilization=0.65), hw, None) == 0.65


@pytest.mark.parametrize(
    "compatible,expected",
    [
        ("nvidia,p3701-0005 nvidia,tegra234", "jetson-orin"),
        ("nvidia,p3767-0003", "jetson-orin"),
        ("nvidia,p3834-0008 nvidia,tegra264", "jetson-thor"),
    ],
)
def test_module_identifier_fallback(compatible, expected):
    register(None)
    hw = build_host_hardware(facts("custom carrier", JETSON_DEVICE_COMPATIBLE=compatible))
    assert hw.accelerators[0].model == expected


@pytest.mark.parametrize("model", ["NVIDIA Jetson AGX Xavier", "NVIDIA DRIVE AGX Orin", "NVIDIA DGX Spark", "orin"])
def test_unknown_or_non_jetson_device_tree_does_not_invent_hardware(model):
    hw = HostHardware()
    assert enrich_hardware(facts(model, JETSON_DEVICE_COMPATIBLE="nvidia,tegra234", HOSTNAME="orin"), hw) is hw


def test_dgx_and_discrete_nvidia_platforms_are_unchanged():
    register(None)
    register(None)
    assert len(platforms.iter_platforms()) == 4
    assert len(hardware_probe_extensions._PROBES) == 1
    dgx = default_dgx_spark_hardware()
    assert enrich_hardware(facts("NVIDIA DGX Spark"), dgx) is dgx
    assert platforms.resolve_platform(dgx).platform_name == "dgx-spark"
    discrete = HostHardware(accelerators=[AcceleratorSpec("nvidia", "h200", memory_gb=141)])
    assert platforms.resolve_platform(discrete).platform_name == "nvidia-generic"


@pytest.mark.parametrize("memory", ["", "0", "-1", "garbage", "nan", "inf"])
def test_missing_memory_does_not_substitute_catalog_capacity(memory):
    with pytest.raises(ValueError, match="capacity is unavailable"):
        enrich_hardware(facts(memory_kib=memory), HostHardware())


def test_gpu_and_device_tree_detection_do_not_double_count_shared_ram():
    register(None)
    hw = build_host_hardware(
        facts(NVIDIA_GPU_COUNT="1", NVIDIA_GPU_0_NAME="Orin", NVIDIA_GPU_0_MEMORY_MIB="[N/A]", NVIDIA_DRIVER_VERSION="test-driver")
    )
    assert hw.total_gpus == 1
    assert hw.accelerators[0].memory_gb == 61.3
    assert hw.driver_versions == {"nvidia": "test-driver"}


def test_gpu_name_fallback_and_lower_measured_memory_limit():
    register(None)
    hw = build_host_hardware(
        dict(
            OS="Linux",
            ARCH="aarch64",
            NVIDIA_GPU_COUNT="1",
            NVIDIA_GPU_0_NAME="NVIDIA Thor",
            NVIDIA_GPU_0_MEMORY_MIB="122880",
            JETSON_MEMORY_KIB=str(128 * 1024 * 1024),
        )
    )
    assert hw.total_gpus == 1
    assert hw.accelerators[0].model == "jetson-thor"
    assert hw.accelerators[0].memory_gb == 120.0


def test_additional_discrete_gpu_is_preserved():
    register(None)
    hw = build_host_hardware(facts(NVIDIA_GPU_COUNT="1", NVIDIA_GPU_0_NAME="NVIDIA RTX 3090", NVIDIA_GPU_0_MEMORY_MIB="24576"))
    assert [accel.model for accel in hw.accelerators] == ["rtx-3090", "jetson-orin"]
    assert hw.total_gpus == 2
    assert hw.accelerators[0].memory_gb == 24.0


def test_conflicting_family_and_multiple_integrated_gpus_are_rejected():
    with pytest.raises(ValueError, match="Conflicting"):
        enrich_hardware(facts(JETSON_DEVICE_COMPATIBLE="nvidia,p3834-0008"), HostHardware())
    with pytest.raises(ValueError, match="multiple integrated GPUs"):
        enrich_hardware(facts(), HostHardware(accelerators=[AcceleratorSpec("nvidia", "orin", count=2, memory_gb=64)]))


def test_software_release_and_driver_do_not_change_hardware_fingerprint():
    register(None)
    first = build_host_hardware(facts(JETSON_L4T="# R36 (release), REVISION: 4.3", JETSON_JETPACK="6.2", NVIDIA_DRIVER_VERSION="one"))
    second = build_host_hardware(facts(JETSON_L4T="# R39 (release), REVISION: 2.1", JETSON_JETPACK="7.2.1", NVIDIA_DRIVER_VERSION="two"))
    assert first.fingerprint == second.fingerprint
    assert "JetPack: 7.2.1" in second.notes
    assert "R39" in second.notes
    assert HostHardware.from_dict(second.to_dict()).to_dict() == second.to_dict()


def test_read_only_shell_probe_handles_nul_terminated_device_tree(tmp_path):
    dt = tmp_path / "device-tree"
    dt.mkdir()
    (dt / "model").write_bytes(b"NVIDIA Jetson Orin Nano Developer Kit\x00")
    (dt / "compatible").write_bytes(b"nvidia,p3767-0003\x00nvidia,tegra234\x00")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        7864320 kB\nMemAvailable: 1000 kB\n")
    release = tmp_path / "release"
    release.write_text("# R36 (release), REVISION: 4.3\n")
    script = (
        PROBE_SCRIPT.replace("/proc/device-tree", str(dt))
        .replace("/proc/meminfo", str(meminfo))
        .replace("/etc/nv_tegra_release", str(release))
    )
    result = subprocess.run(
        ["bash", "-c", 'set -euo pipefail\nemit() { printf \'%s=%s\\n\' "$1" "$2"; }\n' + script],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    parsed = parse_fingerprint_output(result.stdout)
    assert parsed["JETSON_DEVICE_MODEL"] == "NVIDIA Jetson Orin Nano Developer Kit"
    assert "nvidia,p3767-0003" in parsed["JETSON_DEVICE_COMPATIBLE"]
    assert parsed["JETSON_MEMORY_KIB"] == "7864320"
    assert "REVISION: 4.3" in parsed["JETSON_L4T"]
    assert enrich_hardware(parsed, HostHardware()).accelerators[0].memory_gb == 7.5


def test_profiles_do_not_advertise_unqualified_images_or_role_tuning():
    for platform in (JetsonOrinPlatform(), JetsonThorPlatform()):
        accel = AcceleratorSpec("nvidia", platform.platform_name, memory_gb=64)
        assert platform.default_image("vllm") is None
        assert platform.default_runtime_flags("vllm", accel) == {}
        assert platform.default_env("vllm", accel) == {}
        # A healthy board is silent: recipes name a qualified container, so a
        # warning on every launch would only teach people to skip warnings.
        assert platform.validate_host(HostHardware(accelerators=[accel])) == []


@pytest.mark.parametrize("model", ["jetson-orin", "jetson-thor"])
def test_unknown_jetson_capacity_does_not_inherit_spark_defaults(model):
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.limits import resolve_accelerator_memory_gb, resolved_hardware_for_scheduling, usable_memory_gb

    register(None)
    accelerator = AcceleratorSpec("nvidia", model)
    hardware = HostHardware([accelerator])
    before = hardware.to_dict()
    assert resolve_accelerator_memory_gb(accelerator, hardware) is None
    assert usable_memory_gb(accelerator, hardware, None) is None
    cluster = ClusterDefinition("edge", ["edge"], hosts_hardware={"edge": hardware})
    planned = resolved_hardware_for_scheduling(cluster, cluster.hosts)["edge"].accelerators[0]
    assert planned.memory_gb is None
    assert planned.max_gpu_memory_utilization == 0.8
    assert hardware.to_dict() == before


def test_mixed_hosts_keep_measured_capacity_separate_from_spark_default():
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.hardware import DGX_SPARK_MEMORY_GB
    from sparkrun.core.limits import resolved_hardware_for_scheduling

    register(None)
    hardware = {
        "orin": HostHardware([AcceleratorSpec("nvidia", "jetson-orin", memory_gb=32)]),
        "thor": HostHardware([AcceleratorSpec("nvidia", "jetson-thor", memory_gb=125)]),
        "spark": HostHardware([AcceleratorSpec("nvidia", "gb10")]),
    }
    cluster = ClusterDefinition("mixed", list(hardware), hosts_hardware=hardware)
    before = {host: hw.to_dict() for host, hw in hardware.items()}
    planned = resolved_hardware_for_scheduling(cluster, cluster.hosts)
    assert [planned[host].accelerators[0].memory_gb for host in cluster.hosts] == [32, 125, DGX_SPARK_MEMORY_GB]
    assert [planned[host].accelerators[0].max_gpu_memory_utilization for host in ("orin", "thor")] == [0.8, 0.8]
    assert {host: hw.to_dict() for host, hw in hardware.items()} == before


@pytest.mark.parametrize("per_host", [False, True])
def test_explicit_images_survive_shared_runtime_image_planning(per_host):
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.image_preparation import prepare_images
    from sparkrun.core.images import resolve_runtime_image_plan
    from sparkrun.core.recipe import Recipe
    from sparkrun.runtimes.vllm_distributed import VllmDistributedRuntime

    register(None)
    hardware = {name: HostHardware([AcceleratorSpec("nvidia", "jetson-" + name, memory_gb=32)]) for name in ("orin", "thor")}
    cluster = ClusterDefinition("edge", list(hardware), hosts_hardware=hardware)
    images = {"orin": "test/orin:explicit", "thor": "test/thor:explicit"} if per_host else dict.fromkeys(hardware, "test/shared:explicit")
    fields = (
        {"containers": [{"host": host, "image": image} for host, image in images.items()]} if per_host else {"container": images["orin"]}
    )
    recipe = Recipe.from_dict({"recipe_version": "2", "model": "test/model", "runtime": "vllm-distributed", **fields})
    runtime = VllmDistributedRuntime()
    planned = resolve_runtime_image_plan(recipe, runtime, cluster.hosts, cluster=cluster)
    prepared = prepare_images(recipe, runtime, cluster.hosts, cluster=cluster, run_builder=False)
    assert planned.images_by_node == tuple(images.values())
    assert prepared.image_plan == planned
    assert recipe.container == ("" if per_host else images["orin"])


def test_nvidia_smi_integrated_gpu_is_replaced_not_duplicated():
    """nvidia-smi on an Orin reports "Orin (nvgpu)" with [N/A] memory; that is the same GPU."""
    register(None)
    smi = AcceleratorSpec("nvidia", "orin-(nvgpu)", memory_gb=None, capabilities=frozenset({"cuda"}), compute_capability="8.7")
    hw = enrich_hardware(
        facts("NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super", "7664764"), HostHardware(accelerators=[smi])
    )
    assert hw.total_gpus == 1
    (accel,) = hw.accelerators
    assert accel.model == "jetson-orin"
    assert accel.memory_gb == 7.31
    assert accel.compute_capability == "8.7"  # the probed value survives as the cross-check


def test_platform_declares_compute_capability_and_unified_memory():
    """Without these the GPU arch resolves to nothing and memory_gb overrides cannot match."""
    register(None)
    hw = build_host_hardware(facts("NVIDIA Jetson Orin Nano Developer Kit", "7664764"))
    (accel,) = hw.accelerators
    assert platforms.resolve_compute_capability(accel, hw) == ("8.7", "platform jetson-orin")
    assert platforms.resolve_accelerator_arch(accel, hw) == "sm_87"
    assert JetsonOrinPlatform().declared_capabilities(accel) >= {"unified-memory", "jetson"}
    assert JetsonOrinPlatform().default_compute_capability(AcceleratorSpec("nvidia", "gb10")) is None


def test_disagreeing_probed_compute_capability_is_reported():
    register(None)
    accel = AcceleratorSpec("nvidia", "jetson-orin", memory_gb=7.3, compute_capability="9.0")
    warnings = JetsonOrinPlatform().validate_host(HostHardware(accelerators=[accel]))
    assert any("9.0" in warning for warning in warnings)


def test_declares_the_jetson_orin_registries():
    """The jetson-orin/ tree of the Spark Arena registry, apart from its top-level DGX Spark recipes."""
    from sparkrun.core.registry_defaults import iter_declared_registries

    register(None)
    entries = {declared.entry.name: declared.entry for declared in iter_declared_registries()}
    assert entries["jetson-orin"].subpath == "jetson-orin/official-recipes"
    assert entries["jetson-orin"].visible
    assert entries["jetson-orin-experimental"].subpath == "jetson-orin/experimental-recipes"
    assert not entries["jetson-orin-experimental"].visible
    assert {entry.url for entry in entries.values()} == {"https://github.com/spark-arena/recipe-registry"}
    # Recipes only: the repository's tuning, benchmark profiles and mods are DGX Spark's.
    assert all(not (e.tuning_subpath or e.benchmark_subpath or e.mods_subpath) for e in entries.values())


def test_jetson_docker_default_is_the_nvidia_runtime():
    """The GPU path L4T accepts; DGX Spark's --gpus default must not carry over."""
    assert JetsonOrinPlatform().default_executor_config("docker") == {"gpu_access_mode": "runtime"}
    assert JetsonOrinPlatform().default_executor_config("local") == {}
