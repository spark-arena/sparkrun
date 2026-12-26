"""Tests for ``sparkrun.core.launcher`` backend resolution (A1)."""

from __future__ import annotations

import pytest

from sparkrun.core.backend_select import BackendBundle
from sparkrun.core.cluster_manager import ClusterDefinition
from sparkrun.core.hardware import AcceleratorSpec, HostHardware
from sparkrun.core.launcher import (
    resolve_per_host_backends,
    resolve_platform_env_by_host,
    resolve_platform_runtime_flags,
)
from sparkrun.core.recipe import Recipe, DistributionConfig
from sparkrun.orchestration.collectives import NcclBackend
from sparkrun.orchestration.executors._base import ExecutorTarget


def _nvidia_hw() -> HostHardware:
    return HostHardware(accelerators=[AcceleratorSpec(vendor="nvidia", model="gb10")])


def _amd_hw() -> HostHardware:
    return HostHardware(accelerators=[AcceleratorSpec(vendor="amd", model="mi300x")])


def _apple_hw() -> HostHardware:
    return HostHardware(accelerators=[AcceleratorSpec(vendor="apple", model="m5")])


# ---------------------------------------------------------------------------
# Default DGX fallback (no cluster threaded)
# ---------------------------------------------------------------------------


def test_resolve_per_host_backends_no_cluster_defaults_to_dgx_nvidia():
    """When no cluster is provided, every host defaults to DGX Spark / NVIDIA."""
    backends = resolve_per_host_backends(["10.0.0.1", "10.0.0.2"], cluster=None)
    assert set(backends.keys()) == {"10.0.0.1", "10.0.0.2"}
    for bundle in backends.values():
        assert isinstance(bundle, BackendBundle)
        assert bundle.accelerator_vendor == "nvidia"
        assert isinstance(bundle.collective, NcclBackend)


def test_resolve_per_host_backends_empty_host_list_empty_map():
    assert resolve_per_host_backends([], cluster=None) == {}


# ---------------------------------------------------------------------------
# Platform/runtime/accelerator flag defaults (GB10 llama.cpp mmap off)
# ---------------------------------------------------------------------------


def _llama_recipe(defaults=None):
    return Recipe.from_dict(
        {
            "name": "vl",
            "model": "unsloth/Qwen3-VL-8B-Instruct-GGUF:Q4_K_M",
            "runtime": "llama-cpp",
            "defaults": defaults or {},
        }
    )


def _fold_platform_flags(recipe, runtime_name, host_hardware):
    """Fold platform serve-flag defaults into *recipe* the way ``launch_inference`` does."""
    applied = resolve_platform_runtime_flags(runtime_name, {"h": host_hardware}, recipe.build_config_chain())
    recipe.defaults.update(applied)
    return applied


def _platform_env(runtime, host_hardware):
    """One host's platform env tier, as the launch and ``api.materialize`` resolve it."""
    return resolve_platform_env_by_host(runtime, {"h": host_hardware})["h"]


def test_platform_flag_defaults_applies_mmap_off_for_gb10_llama_cpp():
    recipe = _llama_recipe()
    applied = _fold_platform_flags(recipe, "llama-cpp", _nvidia_hw())
    assert applied == {"mmap": False}
    assert recipe.defaults["mmap"] is False


def test_platform_flag_defaults_respects_explicit_recipe_value():
    """An explicit recipe mmap:true is preserved (setdefault semantics)."""
    recipe = _llama_recipe({"mmap": True})
    applied = _fold_platform_flags(recipe, "llama-cpp", _nvidia_hw())
    assert applied == {}
    assert recipe.defaults["mmap"] is True


def test_platform_flag_defaults_non_llama_runtime_gets_no_mmap():
    recipe = _llama_recipe()
    applied = _fold_platform_flags(recipe, "vllm-distributed", _nvidia_hw())
    assert "mmap" not in applied
    assert "mmap" not in recipe.defaults


def test_platform_serve_memory_default_fills_only_a_gap():
    recipe = _llama_recipe()
    assert _fold_platform_flags(recipe, "vllm-distributed", _nvidia_hw()) == {"gpu_memory_utilization": 0.8}
    assert recipe.defaults["gpu_memory_utilization"] == 0.8

    explicit = _llama_recipe({"gpu_memory_utilization": 0.94})
    assert _fold_platform_flags(explicit, "vllm-distributed", _nvidia_hw()) == {}
    assert explicit.defaults["gpu_memory_utilization"] == 0.94


def test_platform_flag_defaults_non_gb10_noop():
    recipe = _llama_recipe()
    applied = _fold_platform_flags(recipe, "llama-cpp", _amd_hw())
    assert applied == {}
    assert "mmap" not in recipe.defaults


# ---------------------------------------------------------------------------
# Platform/runtime container env defaults (GB10 torch expandable segments)
# ---------------------------------------------------------------------------


class _StubRuntimeForEnv:
    def __init__(self, runtime_name: str, family: str | None = None):
        self.runtime_name = runtime_name
        self._family = family or runtime_name

    def get_family(self) -> str:
        return self._family


_EXPANDABLE = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "CUTE_DSL_ARCH": "sm_121a"}


@pytest.mark.parametrize(
    "runtime_name,family",
    [
        ("vllm-ray", "vllm"),
        ("vllm-distributed", "vllm"),
        ("eugr-vllm", "vllm"),  # family match — variant is never enumerated
        ("sglang", "sglang"),
    ],
)
def test_platform_env_defaults_for_torch_runtimes_on_gb10(runtime_name, family):
    got = _platform_env(_StubRuntimeForEnv(runtime_name, family), _nvidia_hw())
    assert got == _EXPANDABLE


@pytest.mark.parametrize("runtime_name", ["llama-cpp", "trtllm", "modular-max"])
def test_platform_env_defaults_skips_non_torch_runtimes(runtime_name):
    """Runtimes that manage their own memory get no allocator env."""
    assert _platform_env(_StubRuntimeForEnv(runtime_name), _nvidia_hw()) == {}


def test_platform_env_defaults_non_gb10_gets_generic_tier_only():
    """A non-GB10 NVIDIA host is served by the generic platform: no GB10 allocator env, only its CuTe target."""
    h100 = HostHardware(accelerators=[AcceleratorSpec(vendor="nvidia", model="h100")])
    assert _platform_env(_StubRuntimeForEnv("vllm-ray", "vllm"), h100) == {"CUTE_DSL_ARCH": "sm_90a"}


def test_platform_env_defaults_unclaimed_hardware_noop():
    assert _platform_env(_StubRuntimeForEnv("vllm-ray", "vllm"), _amd_hw()) == {}


def test_platform_env_defaults_no_hardware_noop():
    assert _platform_env(_StubRuntimeForEnv("vllm-ray", "vllm"), None) == {}
    assert _platform_env(_StubRuntimeForEnv("vllm-ray", "vllm"), HostHardware()) == {}


def test_platform_env_defaults_platform_error_is_visible(monkeypatch):
    """A broken policy must not silently drop platform requirements."""
    from sparkrun.platforms.dgx_spark import DgxSparkPlatform

    def _raise(self, runtime_name, accelerator, *, runtime_family=None):
        raise ValueError("boom")

    monkeypatch.setattr(DgxSparkPlatform, "default_env", _raise)
    with pytest.raises(ValueError, match="boom"):
        _platform_env(_StubRuntimeForEnv("vllm-ray", "vllm"), _nvidia_hw())


def test_platform_env_defaults_returns_a_copy():
    """Callers must not be able to mutate the platform's table via the result."""
    runtime = _StubRuntimeForEnv("sglang", "sglang")
    got = _platform_env(runtime, _nvidia_hw())
    got["PYTORCH_CUDA_ALLOC_CONF"] = "mutated"
    assert _platform_env(runtime, _nvidia_hw()) == _EXPANDABLE


def test_platform_flag_defaults_then_command_emits_no_mmap():
    """End-to-end: GB10 default flows into the rendered llama.cpp command."""
    from sparkrun.runtimes.llama_cpp import LlamaCppRuntime

    recipe = _llama_recipe({"port": 8001})
    _fold_platform_flags(recipe, "llama-cpp", _nvidia_hw())
    cmd = LlamaCppRuntime().generate_command(recipe, {}, is_cluster=False)
    assert "--no-mmap" in cmd


def test_platform_flag_defaults_explicit_true_suppresses_no_mmap():
    from sparkrun.runtimes.llama_cpp import LlamaCppRuntime

    recipe = _llama_recipe({"port": 8001, "mmap": True})
    _fold_platform_flags(recipe, "llama-cpp", _nvidia_hw())
    cmd = LlamaCppRuntime().generate_command(recipe, {}, is_cluster=False)
    assert "--no-mmap" not in cmd


# ---------------------------------------------------------------------------
# Cluster-aware resolution
# ---------------------------------------------------------------------------


def test_resolve_per_host_backends_uses_cluster_hardware():
    """Cluster hosts_hardware drives per-host vendor selection."""
    cluster = ClusterDefinition(
        name="mixed",
        hosts=["nvidia-host", "amd-host"],
        hosts_hardware={
            "nvidia-host": _nvidia_hw(),
            "amd-host": _amd_hw(),
        },
    )
    with pytest.raises(ValueError, match="incompatible collective"):
        resolve_per_host_backends(cluster.hosts, cluster=cluster)
    backends = resolve_per_host_backends(cluster.hosts, cluster=cluster, require_collectives=False)
    assert backends["nvidia-host"].accelerator_vendor == "nvidia"
    assert isinstance(backends["nvidia-host"].collective, NcclBackend)
    assert backends["amd-host"].accelerator_vendor == "amd"
    assert backends["amd-host"].collective.name == "none"


def test_resolve_per_host_backends_missing_entry_falls_back_to_dgx():
    """Hosts without an explicit hosts_hardware entry use DGX Spark default."""
    cluster = ClusterDefinition(
        name="partial",
        hosts=["explicit-amd", "implicit-host"],
        hosts_hardware={"explicit-amd": _amd_hw()},
    )
    backends = resolve_per_host_backends(cluster.hosts, cluster=cluster, require_collectives=False)
    assert backends["explicit-amd"].accelerator_vendor == "amd"
    # Implicit host -> DGX Spark fallback -> NVIDIA / NCCL
    assert backends["implicit-host"].accelerator_vendor == "nvidia"


def test_resolve_per_host_backends_unknown_vendor_is_rejected():
    """Required collective groups cannot silently omit an unsupported target."""
    cluster = ClusterDefinition(
        name="apple-mix",
        hosts=["nvidia-host", "apple-host"],
        hosts_hardware={
            "nvidia-host": _nvidia_hw(),
            "apple-host": _apple_hw(),
        },
    )
    from sparkrun.core.backend_select import NoMatchingBackendError

    with pytest.raises(NoMatchingBackendError, match="apple/m5"):
        resolve_per_host_backends(cluster.hosts, cluster=cluster)


# ---------------------------------------------------------------------------
# Threading into runtime.run via launch_inference
# ---------------------------------------------------------------------------


class _StubRuntime:
    """Minimal RuntimePlugin-ish stub that records ``run()`` kwargs."""

    runtime_name = "stub"
    supports_heterogeneous_images = True
    requires_capability: frozenset = frozenset()
    last_kwargs: dict = {}

    def is_delegating_runtime(self):
        return False

    def resolve_container(self, recipe, *, host_hardware=None):
        return "stub:latest"

    def prepare(self, *args, **kwargs):
        return None

    def get_head_container_name(self, cluster_id, is_solo=False):
        return "%s_solo" % cluster_id

    def get_extra_docker_opts(self):
        return []

    def generate_command(self, **kwargs):
        return "echo serve"

    def resolve_api_key(self, recipe, overrides=None):
        return None

    def _collect_runtime_info(self, *args, **kwargs):
        return {}

    def run(self, **kwargs):
        type(self).last_kwargs = dict(kwargs)
        return 0


@pytest.mark.parametrize("reuse_hardware", [False, True])
def test_launch_inference_threads_backends_to_runtime_run(monkeypatch, tmp_path, caplog, reuse_hardware):
    """launch_inference resolves backends and passes them to runtime.run()."""
    from sparkrun.core import launcher
    from sparkrun.core.launcher import launch_inference

    transfer_calls = []

    def transfer(*args, **kwargs):
        transfer_calls.append(kwargs)
        return type("R", (), {"mode": "local"})()

    # Make all the heavy-lift / network helpers no-ops.
    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.resolve_auto_transfer_mode",
        transfer,
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.distribute_from_config",
        lambda *a, **kw: (None, {}, {}, {}),
    )
    # save_job_metadata is imported lazily inside launch_inference.
    monkeypatch.setattr(
        "sparkrun.orchestration.job_metadata.save_job_metadata",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.job_metadata.derive_cluster_id",
        lambda *a, **kw: "sparkrun_testabc12345",
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.primitives.build_ssh_kwargs",
        lambda *a, **kw: {},
    )
    monkeypatch.setattr(
        launcher,
        "resolve_effective_cache_dir",
        lambda *a, **kw: str(tmp_path),
    )
    monkeypatch.setattr("sparkrun.orchestration.primitives.try_clear_page_cache", lambda *a, **kw: None)
    monkeypatch.setattr(
        "sparkrun.orchestration.executor.resolve_executor",
        lambda **kw: type(
            "Ex",
            (),
            {
                "needs_image": True,
                "prepare_launch": lambda self, **kw: None,
                "bind_host_executors": lambda self, hosts: None,
                "resolve_target": lambda self, **kw: ExecutorTarget("docker"),
            },
        )(),
    )

    # Fake config
    class _Cfg:
        hf_cache_dir = tmp_path / "hf"
        cache_dir = tmp_path / "cache"
        missing_mount_source_policy = "fail"
        readiness_port_timeout_s = 240.0
        readiness_health_timeout_s = 600.0

        def get_registry_manager(self):
            return None

    # Fake recipe
    class _Recipe:
        runtime = "stub"
        model = "stub-model"
        env = {}
        builder = None
        mods = []
        source_registry = None
        source_registry_url = None
        defaults = {"port": 8000}
        pre_exec = []
        post_exec = []
        post_commands = []
        layout = None
        stop_after_post = False
        executor = ""
        executor_config = None
        is_url_sourced = False
        cluster_config = None
        qualified_name = "stub-recipe"
        name = "stub-recipe"
        container = "stub:latest"
        model_revision = None
        distribution_config = DistributionConfig()

        def build_config_chain(self, overrides=None):
            class _CC:
                def get(self, k, default=None):
                    return (overrides or {}).get(k, self_outer.defaults.get(k, default))

            self_outer = self
            return _CC()

        def __getstate__(self):
            return {}

    runtime = _StubRuntime()
    cluster = ClusterDefinition(
        name="t",
        hosts=["nv-host"],
        hosts_hardware={"nv-host": _nvidia_hw()},
    )

    observations = {}
    if reuse_hardware:
        from sparkrun.core.hardware_observations import apply_hardware_observations

        observations = {
            "nv-host": HostHardware(
                accelerators=[AcceleratorSpec("nvidia", "gb10", capabilities=frozenset({"cuda", "rdma:roce-v2"}))],
                source="detected",
                driver_versions={"nvidia": "610.43.02"},
                ib_info={"IB_DETECTED": "1", "DETECTED_NET_LIST": "roce0"},
            )
        }
        cluster = apply_hardware_observations(cluster, observations, ["nv-host"])
    from sparkrun.orchestration import infiniband

    observed_calls = []
    real_observed = infiniband.ib_detection_from_observations

    def spy_observed(*args, **kwargs):
        observed_calls.append(kwargs)
        return real_observed(*args, **kwargs)

    monkeypatch.setattr(infiniband, "ib_detection_from_observations", spy_observed)
    caplog.set_level("INFO")
    result = launch_inference(
        recipe=_Recipe(),
        runtime=runtime,
        host_list=["nv-host"],
        overrides={},
        config=_Cfg(),
        cluster=cluster,
        hardware_observations=observations,
        is_solo=True,
        dry_run=True,
        sync_tuning=False,
    )

    # backends in LaunchResult and threaded to runtime.run
    assert "nv-host" in result.backends
    assert isinstance(result.backends["nv-host"], BackendBundle)
    threaded = _StubRuntime.last_kwargs.get("backends")
    assert threaded is not None
    assert "nv-host" in threaded
    assert isinstance(threaded["nv-host"].collective, NcclBackend)

    # Per-launch state reaches run() and stays off the shared runtime
    # singleton (two launches in one process would otherwise race on it).
    assert "nv-host" in _StubRuntime.last_kwargs["platform_env_by_host"]
    assert result.runtime is not runtime
    assert result.runtime.executor is _StubRuntime.last_kwargs["executor"]
    assert "executor" not in vars(runtime)
    assert "platform_env_by_host" not in vars(runtime)

    if reuse_hardware:
        assert transfer_calls[0]["observed_ib"].comm_env.get_env("nv-host")["NCCL_NET"] == "IB"
        # Built through the resolved collective backends, not the NCCL fallback.
        assert observed_calls and set(observed_calls[0]["backends"]) == {"nv-host"}
        # Distribution had nothing to do (solo, None comm env): the runtime
        # receives the observed comm env instead of detecting IB again.
        assert _StubRuntime.last_kwargs["comm_env"].get_env("nv-host")["NCCL_NET"] == "IB"
        assert "610.43.02 detected" in caplog.text
        assert "capacity 121.0 GiB estimated" in caplog.text
        assert "hardware is assumed" not in caplog.text
    else:
        assert "observed_ib" not in transfer_calls[0]
        # Nothing observed: the runtime still detects for itself.
        assert _StubRuntime.last_kwargs["comm_env"] is None


@pytest.mark.parametrize("reuse_hardware", [False, True])
def test_execution_strategy_prepares_capsules_and_skips_model_before_activation(monkeypatch, tmp_path, caplog, reuse_hardware):
    from sparkrun.core import launcher
    from sparkrun.core.execution import ActivationResult, LaunchAssetPolicy, PreparedExecution
    from sparkrun.core.launcher import launch_inference
    from sparkrun.core.recipe import DistributionConfig

    events = []
    distribution = {}
    transfer_calls = []

    def resolve_transfer(*args, **kwargs):
        transfer_calls.append(kwargs)
        return type("R", (), {"mode": "local"})()

    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.resolve_auto_transfer_mode",
        resolve_transfer,
    )

    def distribute(*args, **kwargs):
        distribution.update(kwargs)
        events.append("assets")
        return None, {}, {}, {}

    monkeypatch.setattr("sparkrun.orchestration.distribution.distribute_from_config", distribute)
    monkeypatch.setattr("sparkrun.orchestration.job_metadata.derive_cluster_id", lambda *a, **kw: "sparkrun_strategy")
    metadata_writes = []
    monkeypatch.setattr(
        "sparkrun.orchestration.job_metadata.save_job_metadata",
        lambda *a, **kw: metadata_writes.append(kw),
    )
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda *a, **kw: {})
    monkeypatch.setattr(launcher, "resolve_effective_cache_dir", lambda *a, **kw: str(tmp_path))

    class _Cfg:
        hf_cache_dir = tmp_path / "hf"
        cache_dir = tmp_path / "cache"
        missing_mount_source_policy = "fail"

        def for_cluster(self, cluster):
            return self

        def get_registry_manager(self):
            return None

    class _Recipe:
        runtime = "stub"
        model = "stub-model"
        env = {}
        builder = "would-build"
        builder_config = {}
        mods = []
        source_registry = None
        defaults = {"port": 8000}
        is_url_sourced = False
        cluster_config = None
        qualified_name = "stub-recipe"
        name = "stub-recipe"
        container = "base@sha256:" + "a" * 64
        model_revision = "commit"
        distribution_config = DistributionConfig.from_dict({})

        def build_config_chain(self, overrides=None):
            return {**self.defaults, **(overrides or {})}

    class _Strategy:
        name = "snapshot"

        def prepare_activation(self, context):
            if reuse_hardware:
                assert context.execution.plan.cluster.hardware_for("h1").source == "detected"
                assert context.execution.plan.cluster.max_gpu_memory_utilization == 0.8
                assert context.execution.plan.placement is placement
            assert events == ["assets"]
            events.append("prepare-only")
            return "receipt"

        def activate(self, context, receipt):
            assert receipt == "receipt"
            events.append("activate")
            return ActivationResult(0, {"provider": "native"})

    images = (
        "registry/capsule0@sha256:" + "b" * 64,
        "registry/capsule1@sha256:" + "c" * 64,
    )
    from sparkrun.api import RunPlan, RunOptions
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.context import SparkrunContext
    from sparkrun.core.execution import ExecutionContext
    from sparkrun.core.hardware import AcceleratorSpec, HostHardware
    from sparkrun.core.scheduler import RankAssignment, RankSlot

    hardware = (
        {
            host: HostHardware(
                accelerators=[AcceleratorSpec("nvidia", "gb10", capabilities=frozenset({"cuda", "rdma:roce-v2"}))],
                source="detected",
                driver_versions={"nvidia": "610.43.02"},
                ib_info={"IB_DETECTED": "1", "DETECTED_NET_LIST": "roce0"},
            )
            for host in ["h1", "h2"]
        }
        if reuse_hardware
        else {}
    )
    cluster = ClusterDefinition(name="test", hosts=["h1", "h2"], max_gpu_memory_utilization=0.8)
    placement = RankAssignment((RankSlot("h1", 0), RankSlot("h2", 0)), ("h1", "h2"))
    plan = RunPlan(
        recipe=_Recipe(),
        runtime=_StubRuntime(),
        cluster=cluster,
        candidate_hosts=("h1", "h2"),
        host_list=("h1", "h2"),
        is_solo=False,
        placement=placement,
    )
    context = ExecutionContext(RunOptions(recipe=_Recipe()), plan, SparkrunContext(None, _Cfg()))
    caplog.set_level("INFO")
    _StubRuntime.last_kwargs = {}
    result = launch_inference(
        recipe=_Recipe(),
        runtime=_StubRuntime(),
        host_list=["h1", "h2"],
        overrides={},
        config=_Cfg(),
        dry_run=False,
        sync_tuning=False,
        before_start=lambda: events.append("evict"),
        cluster=cluster,
        placement=placement,
        execution_context=context,
        execution_strategy=_Strategy(),
        prepared_execution=PreparedExecution(
            "snapshot",
            LaunchAssetPolicy(
                images_by_node=images,
                distribute_images=False,
                prepare_model=False,
                run_builder=False,
                prepare_runtime=False,
                probe_images=False,
                sync_tuning=False,
                clear_page_cache=False,
            ),
            host_hardware=hardware,
        ),
    )

    assert distribution["skip_model"] is True
    assert distribution["skip_container"] is True
    assert events == ["assets", "prepare-only", "evict", "activate"]
    assert result.container_image == images[0]
    assert result.runtime_info == {"provider": "native", "execution_strategy": "snapshot"}
    assert metadata_writes[-1]["runtime_info"] == result.runtime_info
    assert _StubRuntime.last_kwargs == {}
    spans = {span["name"]: span for span in result.timeline.export()["spans"]}
    assert spans["execution.prepare_activation"]["attrs"]["strategy"] == "snapshot"
    assert spans["execution.activate"]["attrs"]["strategy"] == "snapshot"
    assert spans["execution.prepare_activation"]["parent"] == spans["launch"]["id"]

    if reuse_hardware:
        assert transfer_calls[0]["observed_ib"].comm_env.get_env("h1")["NCCL_NET"] == "IB"
        assert "610.43.02 detected" in caplog.text
        assert "capacity 121.0 GiB estimated" in caplog.text
        assert "RDMA interfaces discovered (roce0); peer connectivity not tested" in caplog.text
        assert "hardware is assumed" not in caplog.text
        assert cluster.hardware_for("h1").source == "assumed"
    else:
        assert "observed_ib" not in transfer_calls[0]


@pytest.mark.usefixtures("no_page_cache_clear")
@pytest.mark.parametrize("serve_defaults", [{}, {"port": 9100}])
def test_execution_strategy_records_the_same_job_identity_as_a_normal_launch(monkeypatch, tmp_path, serve_defaults):
    """The strategy path writes job metadata itself, so it must write all of it.

    ``save_job_metadata`` rewrites the file wholesale, so a field this call site
    omits is a field it *erases*. Dropping ``cluster_name`` / ``ssh_user`` gives
    a teardown that SSHes as the wrong user and reports success while the
    workload keeps serving (#277); dropping ``recipe_fingerprint`` / ``owner``
    leaves a job no caller can match on afterwards. Neither symptom looks
    anything like its cause, which is why this is asserted rather than assumed.
    """
    from sparkrun.core import launcher
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.execution import ActivationResult, LaunchAssetPolicy, PreparedExecution
    from sparkrun.core.launcher import launch_inference
    from sparkrun.core.recipe import DistributionConfig

    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.resolve_auto_transfer_mode",
        lambda *a, **kw: type("R", (), {"mode": "local"})(),
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.distribute_from_config",
        lambda *a, **kw: (None, {}, {}, {}),
    )
    monkeypatch.setattr("sparkrun.orchestration.job_metadata.derive_cluster_id", lambda *a, **kw: "sparkrun_strategy")
    writes = []
    monkeypatch.setattr("sparkrun.orchestration.job_metadata.save_job_metadata", lambda *a, **kw: writes.append(kw))
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda *a, **kw: {})
    monkeypatch.setattr(launcher, "resolve_effective_cache_dir", lambda *a, **kw: str(tmp_path))
    # The mount-source preflight SSHes `test -e` per host; its verdict is not
    # what this test asserts (job-metadata completeness on the strategy path).
    # {} is the base class's own safe no-op answer.
    from sparkrun.orchestration.executors.docker import DockerExecutor

    monkeypatch.setattr(DockerExecutor, "verify_mount_sources", lambda self, paths, hosts, **kw: {})

    class _Cfg:
        hf_cache_dir = tmp_path / "hf"
        cache_dir = tmp_path / "cache"
        missing_mount_source_policy = "fail"
        ssh_user = "dgxuser"

        def get_registry_manager(self):
            return None

    class _Recipe:
        runtime = "stub"
        model = "stub-model"
        env = {}
        builder = ""
        builder_config = {}
        mods = []
        source_registry = None
        defaults = serve_defaults
        is_url_sourced = False
        cluster_config = None
        qualified_name = "stub-recipe"
        name = "stub-recipe"
        container = "base@sha256:" + "a" * 64
        model_revision = "commit"
        distribution_config = DistributionConfig.from_dict({})

        def build_config_chain(self, overrides=None):
            return {**self.defaults, **(overrides or {})}

    class _Strategy:
        name = "snapshot"

        def prepare_activation(self, context):
            return None

        def activate(self, context, receipt):
            return ActivationResult(0)

    launch_inference(
        recipe=_Recipe(),
        runtime=_StubRuntime(),
        host_list=["h1", "h2"],
        overrides={},
        config=_Cfg(),
        cluster=ClusterDefinition(name="prod", hosts=["h1", "h2"]),
        dry_run=False,
        sync_tuning=False,
        recipe_fingerprint="fp-1234",
        owner="supervisor",
        execution_context=object(),
        execution_strategy=_Strategy(),
        prepared_execution=PreparedExecution("snapshot", LaunchAssetPolicy()),
    )

    activation_write = writes[-1]
    assert activation_write["recipe_fingerprint"] == "fp-1234"
    assert activation_write["owner"] == "supervisor"
    assert activation_write["cluster_name"] == "prod"
    assert activation_write["ssh_user"] == "dgxuser"
    assert activation_write["serving_port"] == serve_defaults.get("port", 8000)
    assert "port" not in activation_write["overrides"]


# ---------------------------------------------------------------------------
# Platform validate_host warnings are logged but do not raise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reported", [False, True])
@pytest.mark.parametrize("hardware_source", ["inventory", "detected", "assumed"])
def test_launch_inference_logs_platform_warnings_without_raising(monkeypatch, tmp_path, caplog, hardware_source, reported):
    """validate_host warnings appear in the log at WARNING level but do not abort launch.

    When the caller already showed api.plan's assessment (``hardware_reported``)
    the launch does not log it a second time.
    """
    import logging

    from sparkrun.core import launcher
    from sparkrun.core.launcher import launch_inference

    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.resolve_auto_transfer_mode",
        lambda *a, **kw: type("R", (), {"mode": "local"})(),
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.distribute_from_config",
        lambda *a, **kw: (None, {}, {}, {}),
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.job_metadata.save_job_metadata",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.job_metadata.derive_cluster_id",
        lambda *a, **kw: "sparkrun_testabc12345",
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.primitives.build_ssh_kwargs",
        lambda *a, **kw: {},
    )
    monkeypatch.setattr(
        launcher,
        "resolve_effective_cache_dir",
        lambda *a, **kw: str(tmp_path),
    )
    monkeypatch.setattr("sparkrun.orchestration.primitives.try_clear_page_cache", lambda *a, **kw: None)
    monkeypatch.setattr(
        "sparkrun.orchestration.executor.resolve_executor",
        lambda **kw: type(
            "Ex",
            (),
            {
                "needs_image": True,
                "prepare_launch": lambda self, **kw: None,
                "bind_host_executors": lambda self, hosts: None,
                "resolve_target": lambda self, **kw: ExecutorTarget("docker"),
            },
        )(),
    )

    # Build a host with a GB10 accelerator but WITHOUT RoCEv2 — DgxSparkPlatform
    # will emit a warning about the missing capability.
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.hardware import AcceleratorSpec, HostHardware

    hw_no_roce = HostHardware(
        accelerators=[AcceleratorSpec(vendor="nvidia", model="gb10", capabilities=frozenset({"cuda"}))], source=hardware_source
    )
    cluster = ClusterDefinition(
        name="warn-test",
        hosts=["dgx-host"],
        hosts_hardware={"dgx-host": hw_no_roce},
    )

    class _Cfg:
        hf_cache_dir = tmp_path / "hf"
        cache_dir = tmp_path / "cache"
        missing_mount_source_policy = "fail"
        readiness_port_timeout_s = 240.0
        readiness_health_timeout_s = 600.0

        def get_registry_manager(self):
            return None

    class _Recipe:
        runtime = "stub"
        model = "stub-model"
        env = {}
        builder = None
        mods = []
        source_registry = None
        source_registry_url = None
        defaults = {"port": 8000}
        pre_exec = []
        post_exec = []
        post_commands = []
        layout = None
        stop_after_post = False
        executor = ""
        executor_config = None
        is_url_sourced = False
        cluster_config = None
        qualified_name = "stub-recipe"
        name = "stub-recipe"
        container = "stub:latest"
        model_revision = None
        distribution_config = DistributionConfig()
        requires_capability: frozenset = frozenset()

        def build_config_chain(self, overrides=None):
            class _CC:
                def get(self, k, default=None):
                    return (overrides or {}).get(k, self_outer.defaults.get(k, default))

            self_outer = self
            return _CC()

    runtime = _StubRuntime()
    from sparkrun.core.hardware_assessment import assess_launch_hardware

    with caplog.at_level(logging.WARNING, logger="sparkrun.core.launcher"):
        result = launch_inference(
            recipe=_Recipe(),
            runtime=runtime,
            host_list=["dgx-host"],
            overrides={},
            config=_Cfg(),
            cluster=cluster,
            is_solo=True,
            dry_run=True,
            sync_tuning=False,
            **(
                {"hardware_assessment": assess_launch_hardware(runtime, ["dgx-host"], cluster, None), "hardware_reported": True}
                if reported
                else {}
            ),
        )

    # Launch must succeed (return 0 from stub runtime)
    assert result.rc == 0

    # At least one warning mentioning the host and the missing capability
    warning_texts = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    if reported:
        assert not any("dgx-host" in w and ("rdma:roce-v2" in w or "hardware is assumed" in w) for w in warning_texts)
    elif hardware_source == "assumed":
        assert not any("rdma:roce-v2" in w for w in warning_texts)
        assert any("dgx-host" in w and "hardware is assumed" in w for w in warning_texts)
    else:
        assert any("dgx-host" in w and "rdma:roce-v2" in w for w in warning_texts), warning_texts


# ---------------------------------------------------------------------------
# post_launch_lifecycle: health-check / hook failure & stop paths
# ---------------------------------------------------------------------------


class _LifecycleRecipe:
    """Recipe stub for post_launch_lifecycle with configurable hook fields."""

    def __init__(self, *, post_exec=None, post_commands=None, stop_after_post=False, port=8000):
        self.post_exec = post_exec or []
        self.post_commands = post_commands or []
        self.stop_after_post = stop_after_post
        self.source_registry = None
        self._port = port

    # resolve_recipe_trust introspects these.
    is_url_sourced = False

    def build_config_chain(self, overrides=None):
        return {"port": self._port}


class _LifecycleRuntime:
    """Runtime stub recording stop() invocations.

    ``head_suffix`` mirrors the real split between naming schemes: native
    runtimes head a ``_node_0`` container, Ray runtimes a ``_head`` one.
    The readiness wait asks the runtime rather than reconstructing the
    name, because ``wait_for_port`` reads "that container isn't running"
    as proof the workload died.
    """

    runtime_name = "stub"

    def __init__(self, head_suffix="_node_0"):
        from sparkrun.orchestration.executors.docker import DockerExecutor

        self.executor = DockerExecutor()
        self.stop_calls: list[dict] = []
        self._head_suffix = head_suffix

    def get_head_container_name(self, cluster_id, is_solo=False):
        return cluster_id + ("_solo" if is_solo else self._head_suffix)

    def stop(self, **kwargs):
        self.stop_calls.append(dict(kwargs))
        return 0


def _make_launch_result(recipe, runtime):
    from sparkrun.core.launcher import LaunchResult

    class _Cfg:
        # Mirrors SparkrunConfig's readiness budgets, which
        # ``post_launch_lifecycle`` reads before waiting.
        readiness_port_timeout_s = 240.0
        readiness_health_timeout_s = 600.0

    return LaunchResult(
        rc=0,
        cluster_id="sparkrun_lifecyclecid",
        host_list=["localhost"],
        is_solo=True,
        runtime=runtime,
        recipe=recipe,
        overrides={},
        container_image="img:latest",
        effective_cache_dir="/tmp/cache",
        serve_port=8000,
        config=_Cfg(),
    )


def _patch_lifecycle_common(monkeypatch, *, port_ready=True, healthy=True):
    """Patch the orchestration helpers post_launch_lifecycle imports lazily.

    is_local_host -> True keeps head_ip on 127.0.0.1 (no detect_host_ip SSH).
    """
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda *a, **k: {})
    monkeypatch.setattr("sparkrun.utils.is_local_host", lambda host: True)
    monkeypatch.setattr("sparkrun.orchestration.docker.generate_container_name", lambda cid, suffix: "%s_%s" % (cid, suffix))
    monkeypatch.setattr("sparkrun.orchestration.docker.generate_node_container_name", lambda cid, rank: "%s_node_%d" % (cid, rank))
    monkeypatch.setattr("sparkrun.orchestration.health.wait_for_port", lambda *a, **k: port_ready)
    monkeypatch.setattr("sparkrun.orchestration.health.wait_for_healthy", lambda *a, **k: healthy)


def test_post_launch_lifecycle_port_timeout_exits_1(monkeypatch):
    """wait_for_port returning False -> SystemExit(1) with a port error."""
    from sparkrun.core.launcher import post_launch_lifecycle

    _patch_lifecycle_common(monkeypatch, port_ready=False)
    recipe = _LifecycleRecipe(post_commands=["echo hi"])
    runtime = _LifecycleRuntime()
    result = _make_launch_result(recipe, runtime)

    with pytest.raises(SystemExit) as exc:
        post_launch_lifecycle(result, remote_cache_dir="/tmp/cache")
    assert exc.value.code == 1
    # Stop must not have been called — we never reached stop_after_post.
    assert runtime.stop_calls == []


def test_post_launch_lifecycle_health_timeout_exits_1(monkeypatch):
    """wait_for_healthy returning False -> SystemExit(1) with a health error."""
    from sparkrun.core.launcher import post_launch_lifecycle

    _patch_lifecycle_common(monkeypatch, port_ready=True, healthy=False)
    recipe = _LifecycleRecipe(post_commands=["echo hi"])
    runtime = _LifecycleRuntime()
    result = _make_launch_result(recipe, runtime)

    with pytest.raises(SystemExit) as exc:
        post_launch_lifecycle(result, remote_cache_dir="/tmp/cache")
    assert exc.value.code == 1


def test_post_launch_lifecycle_hook_runtime_error_exits_1(monkeypatch):
    """A RuntimeError from a post hook surfaces as SystemExit(1)."""
    from sparkrun.core.launcher import post_launch_lifecycle

    _patch_lifecycle_common(monkeypatch)
    monkeypatch.setattr("sparkrun.orchestration.hooks.build_hook_context", lambda *a, **k: {})

    def _boom(*a, **k):
        raise RuntimeError("post_commands failed")

    monkeypatch.setattr("sparkrun.orchestration.hooks.run_post_commands", _boom)
    monkeypatch.setattr("sparkrun.orchestration.hooks.run_post_exec", lambda *a, **k: None)

    recipe = _LifecycleRecipe(post_commands=["false"])
    runtime = _LifecycleRuntime()
    result = _make_launch_result(recipe, runtime)

    with pytest.raises(SystemExit) as exc:
        post_launch_lifecycle(result, remote_cache_dir="/tmp/cache")
    assert exc.value.code == 1


def test_post_launch_lifecycle_happy_path_runs_hooks_no_exit(monkeypatch):
    """Port + health OK, hooks succeed, no stop_after_post -> returns normally."""
    from sparkrun.core.launcher import post_launch_lifecycle

    _patch_lifecycle_common(monkeypatch)
    monkeypatch.setattr("sparkrun.orchestration.hooks.build_hook_context", lambda *a, **k: {})

    exec_calls: list = []
    cmd_calls: list = []
    monkeypatch.setattr(
        "sparkrun.orchestration.hooks.run_post_exec",
        lambda *a, **k: exec_calls.append(k.get("trust")),
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.hooks.run_post_commands",
        lambda *a, **k: cmd_calls.append(k.get("trust")),
    )

    recipe = _LifecycleRecipe(post_exec=["echo inside"], post_commands=["echo outside"])
    runtime = _LifecycleRuntime()
    result = _make_launch_result(recipe, runtime)

    # Must NOT raise SystemExit (no stop_after_post).
    post_launch_lifecycle(result, remote_cache_dir="/tmp/cache")

    # Both hook runners fired; local recipe (source_registry=None) is trusted.
    assert exec_calls == [True]
    assert cmd_calls == [True]
    assert runtime.stop_calls == []


def test_post_launch_lifecycle_stop_after_post_stops_and_exits_0(monkeypatch):
    """stop_after_post -> runtime.stop is invoked and the process exits 0."""
    from sparkrun.core.launcher import post_launch_lifecycle

    _patch_lifecycle_common(monkeypatch)
    monkeypatch.setattr("sparkrun.orchestration.hooks.build_hook_context", lambda *a, **k: {})
    monkeypatch.setattr("sparkrun.orchestration.hooks.run_post_exec", lambda *a, **k: None)
    monkeypatch.setattr("sparkrun.orchestration.hooks.run_post_commands", lambda *a, **k: None)

    recipe = _LifecycleRecipe(post_commands=["echo hi"], stop_after_post=True)
    runtime = _LifecycleRuntime()
    result = _make_launch_result(recipe, runtime)

    with pytest.raises(SystemExit) as exc:
        post_launch_lifecycle(result, remote_cache_dir="/tmp/cache")
    assert exc.value.code == 0
    assert len(runtime.stop_calls) == 1
    assert runtime.stop_calls[0]["cluster_id"] == "sparkrun_lifecyclecid"


def test_post_launch_lifecycle_dry_run_skips_health_waits(monkeypatch):
    """dry_run=True skips the port/health waits entirely (no SystemExit)."""
    from sparkrun.core.launcher import post_launch_lifecycle

    # Make the health helpers explode if called — dry_run must not reach them.
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda *a, **k: {})
    monkeypatch.setattr("sparkrun.utils.is_local_host", lambda host: True)
    monkeypatch.setattr("sparkrun.orchestration.docker.generate_container_name", lambda cid, suffix: "%s_%s" % (cid, suffix))
    monkeypatch.setattr("sparkrun.orchestration.docker.generate_node_container_name", lambda cid, rank: "%s_node_%d" % (cid, rank))

    def _must_not_call(*a, **k):
        raise AssertionError("health wait must be skipped under dry_run")

    monkeypatch.setattr("sparkrun.orchestration.health.wait_for_port", _must_not_call)
    monkeypatch.setattr("sparkrun.orchestration.health.wait_for_healthy", _must_not_call)
    monkeypatch.setattr("sparkrun.orchestration.hooks.build_hook_context", lambda *a, **k: {})
    monkeypatch.setattr("sparkrun.orchestration.hooks.run_post_exec", lambda *a, **k: None)
    monkeypatch.setattr("sparkrun.orchestration.hooks.run_post_commands", lambda *a, **k: None)

    recipe = _LifecycleRecipe(post_commands=["echo hi"])
    runtime = _LifecycleRuntime()
    result = _make_launch_result(recipe, runtime)

    post_launch_lifecycle(result, remote_cache_dir="/tmp/cache", dry_run=True)


# ---------------------------------------------------------------------------
# launch_inference: best-effort metadata persistence (except blocks)
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("remote_cache_paths")
def test_launch_inference_metadata_failure_aborts_before_submission(monkeypatch, tmp_path):
    """An unrecordable workload must not be submitted and become unmanageable."""
    from sparkrun.core import launcher
    from sparkrun.core.launcher import launch_inference

    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.resolve_auto_transfer_mode",
        lambda *a, **kw: type("R", (), {"mode": "local"})(),
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.distribute_from_config",
        lambda *a, **kw: (None, {}, {}, {}),
    )

    save_calls: list = []

    def _save_boom(*a, **kw):
        save_calls.append(1)
        raise OSError("disk full")

    monkeypatch.setattr("sparkrun.orchestration.job_metadata.save_job_metadata", _save_boom)
    monkeypatch.setattr(
        "sparkrun.orchestration.job_metadata.derive_cluster_id",
        lambda *a, **kw: "sparkrun_metafailcid01",
    )
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda *a, **kw: {})
    monkeypatch.setattr(launcher, "resolve_effective_cache_dir", lambda *a, **kw: str(tmp_path))
    monkeypatch.setattr("sparkrun.orchestration.primitives.try_clear_page_cache", lambda *a, **kw: None)
    monkeypatch.setattr(
        "sparkrun.orchestration.executor.resolve_executor",
        lambda **kw: type(
            "Ex",
            (),
            {
                "needs_image": True,
                "prepare_launch": lambda self, **kw: None,
                "bind_host_executors": lambda self, hosts: None,
                "resolve_target": lambda self, **kw: ExecutorTarget("docker"),
            },
        )(),
    )
    # Tuning sync/distribute are best-effort too; stub them to no-ops.
    monkeypatch.setattr("sparkrun.tuning.sync.sync_registry_tuning", lambda *a, **kw: 0)
    monkeypatch.setattr("sparkrun.tuning.distribute.distribute_tuning_to_hosts", lambda *a, **kw: [])

    class _Cfg:
        hf_cache_dir = tmp_path / "hf"
        cache_dir = tmp_path / "cache"
        missing_mount_source_policy = "fail"
        readiness_port_timeout_s = 240.0
        readiness_health_timeout_s = 600.0

        def get_registry_manager(self):
            return None

    class _Recipe:
        runtime = "stub"
        model = "stub-model"
        env = {}
        builder = None
        mods = []
        source_registry = None
        source_registry_url = None
        defaults = {"port": 8000}
        pre_exec = []
        post_exec = []
        post_commands = []
        layout = None
        stop_after_post = False
        executor = ""
        executor_config = None
        is_url_sourced = False
        cluster_config = None
        qualified_name = "stub-recipe"
        name = "stub-recipe"
        container = "stub:latest"
        model_revision = None
        distribution_config = DistributionConfig()
        requires_capability: frozenset = frozenset()

        def build_config_chain(self, overrides=None):
            class _CC:
                def get(self, k, default=None):
                    return (overrides or {}).get(k, self_outer.defaults.get(k, default))

            self_outer = self
            return _CC()

    runtime = _StubRuntime()

    from unittest.mock import Mock

    runtime.run = Mock(side_effect=AssertionError("must not submit without metadata"))
    with pytest.raises(OSError, match="disk full"):
        launch_inference(
            recipe=_Recipe(),
            runtime=runtime,
            host_list=["nv-host"],
            overrides={},
            config=_Cfg(),
            is_solo=True,
            dry_run=False,
            sync_tuning=False,
        )
    assert save_calls == [1]
    runtime.run.assert_not_called()


def _stub_launch_inference(monkeypatch, tmp_path, *, recipe_attrs=None, registry_manager=None, tuning_sync=None, **launch_kwargs):
    """Run launch_inference against stubs; return the save_job_metadata kwargs.

    *recipe_attrs* override the stub recipe's attributes; *registry_manager*
    is what the stub config's ``get_registry_manager()`` returns;
    *tuning_sync* replaces ``sync_registry_tuning``.
    """
    from sparkrun.core import launcher
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.launcher import launch_inference

    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.resolve_auto_transfer_mode",
        lambda *a, **kw: type("R", (), {"mode": "local"})(),
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.distribute_from_config",
        lambda *a, **kw: (None, {}, {}, {}),
    )

    save_kwargs: list[dict] = []
    monkeypatch.setattr(
        "sparkrun.orchestration.job_metadata.save_job_metadata",
        lambda *a, **kw: save_kwargs.append(kw),
    )
    monkeypatch.setattr(
        "sparkrun.orchestration.job_metadata.derive_cluster_id",
        lambda *a, **kw: "sparkrun_identitycid01",
    )
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda *a, **kw: {})
    monkeypatch.setattr(launcher, "resolve_effective_cache_dir", lambda *a, **kw: str(tmp_path))
    monkeypatch.setattr("sparkrun.orchestration.primitives.try_clear_page_cache", lambda *a, **kw: None)
    monkeypatch.setattr(
        "sparkrun.orchestration.executor.resolve_executor",
        lambda **kw: type(
            "Ex",
            (),
            {
                "needs_image": True,
                "prepare_launch": lambda self, **kw: None,
                "bind_host_executors": lambda self, hosts: None,
                "resolve_target": lambda self, **kw: ExecutorTarget("docker"),
            },
        )(),
    )
    monkeypatch.setattr("sparkrun.tuning.sync.sync_registry_tuning", tuning_sync or (lambda *a, **kw: 0))
    monkeypatch.setattr("sparkrun.tuning.distribute.distribute_tuning_to_hosts", lambda *a, **kw: [])

    class _Cfg:
        hf_cache_dir = tmp_path / "hf"
        cache_dir = tmp_path / "cache"
        missing_mount_source_policy = "fail"
        readiness_port_timeout_s = 240.0
        readiness_health_timeout_s = 600.0
        # What api.run leaves on the config after folding in cluster.user.
        ssh_user = "cluster-user"

        def get_registry_manager(self):
            return registry_manager

    class _Recipe:
        runtime = "stub"
        model = "stub-model"
        env = {}
        builder = None
        mods = []
        source_registry = None
        source_registry_url = None
        defaults = {"port": 8000}
        pre_exec = []
        post_exec = []
        post_commands = []
        layout = None
        stop_after_post = False
        executor = ""
        executor_config = None
        is_url_sourced = False
        cluster_config = None
        qualified_name = "stub-recipe"
        name = "stub-recipe"
        container = "stub:latest"
        model_revision = None
        distribution_config = DistributionConfig()
        requires_capability: frozenset = frozenset()

        def build_config_chain(self, overrides=None):
            class _CC:
                def get(self, k, default=None):
                    return (overrides or {}).get(k, self_outer.defaults.get(k, default))

            self_outer = self
            return _CC()

    recipe = _Recipe()
    for key, value in (recipe_attrs or {}).items():
        setattr(recipe, key, value)
    kwargs = {
        "overrides": {},
        "config": _Cfg(),
        "cluster": ClusterDefinition(name="lab", hosts=["nv-host"]),
        "is_solo": True,
        "dry_run": False,
        "sync_tuning": False,
    }
    kwargs.update(launch_kwargs)
    launch_inference(recipe=recipe, runtime=_StubRuntime(), host_list=["nv-host"], **kwargs)
    return save_kwargs


@pytest.mark.usefixtures("remote_cache_paths")
@pytest.mark.parametrize(
    "defaults,overrides,auto_port,expected",
    [
        ({}, {"max_num_seqs": 4}, False, 8000),
        ({"port": 9001}, {"max_num_seqs": 4}, False, 9001),
        ({"port": 9001}, {"port": 9100}, False, 9100),
        ({}, {"max_num_seqs": 4}, True, 9200),
    ],
)
def test_launch_records_resolved_port_for_metrics_even_when_recipe_omits_it(
    monkeypatch, tmp_path, defaults, overrides, auto_port, expected
):
    monkeypatch.setattr("sparkrun.orchestration.primitives.find_available_port", lambda *a, **kw: 9200)
    requested = dict(overrides)
    writes = _stub_launch_inference(monkeypatch, tmp_path, recipe_attrs={"defaults": defaults}, overrides=overrides, auto_port=auto_port)
    assert writes and all(row["serving_port"] == expected for row in writes)
    if not auto_port:
        assert overrides == requested, "recording the effective endpoint must not change requested launch overrides"


@pytest.mark.usefixtures("remote_cache_paths")
def test_launch_inference_records_cluster_and_ssh_user(monkeypatch, tmp_path):
    """Every metadata write carries the launch's cluster name and SSH user.

    That is what lets ``stop`` / ``logs`` addressed by cluster_id connect the
    way the launch did instead of as the control node's own login (issue #277).
    Asserted across *all* the save calls because each one rewrites the file
    wholesale: a site that forgot to forward them would erase them a phase
    later, and the symptom (a teardown that can't authenticate) would look
    nothing like the cause.
    """
    save_kwargs = _stub_launch_inference(monkeypatch, tmp_path)

    assert save_kwargs, "save_job_metadata should have been called"
    for kwargs in save_kwargs:
        assert kwargs.get("cluster_name") == "lab"
        assert kwargs.get("ssh_user") == "cluster-user"


class _TuningSyncRecorder:
    """Records the calls a launch makes to sync_registry_tuning."""

    def __init__(self):
        self.calls = []

    def __call__(self, registry_mgr, runtime, **kw):
        self.calls.append((registry_mgr, kw.get("registry_name")))
        return 0


def _launch_recording_tuning(monkeypatch, tmp_path, **kwargs):
    recorder = _TuningSyncRecorder()
    _stub_launch_inference(monkeypatch, tmp_path, tuning_sync=recorder, **kwargs)
    return recorder.calls


@pytest.mark.usefixtures("remote_cache_paths")
def test_registry_tuning_syncs_for_a_recipe_without_mods(monkeypatch, tmp_path):
    """A registry recipe without mods still gets its registry's tuning (issue #351).

    The manager used to be resolved only inside the mods block and api.run
    passes none, so such recipes silently ran with untuned kernels since 0.3.0.
    """
    manager = object()
    calls = _launch_recording_tuning(
        monkeypatch, tmp_path, recipe_attrs={"source_registry": "reg"}, registry_manager=manager, sync_tuning=True
    )
    assert calls == [(manager, "reg")]


@pytest.mark.usefixtures("remote_cache_paths")
def test_registry_tuning_prefers_the_context_manager(monkeypatch, tmp_path):
    """The manager that resolved and trusted the recipe (sctx's) is the one that syncs."""
    from unittest.mock import MagicMock

    sctx = MagicMock()
    sctx.for_cluster.return_value = sctx
    sctx.registry_manager = object()
    calls = _launch_recording_tuning(
        monkeypatch,
        tmp_path,
        recipe_attrs={"source_registry": "reg"},
        registry_manager=None,
        sync_tuning=True,
        sctx=sctx,
    )
    assert calls == [(sctx.registry_manager, "reg")]


@pytest.mark.usefixtures("remote_cache_paths")
@pytest.mark.parametrize("kwargs", [{"sync_tuning": False}, {"sync_tuning": True, "dry_run": True}])
def test_registry_tuning_gates_still_apply(monkeypatch, tmp_path, kwargs):
    calls = _launch_recording_tuning(monkeypatch, tmp_path, recipe_attrs={"source_registry": "reg"}, registry_manager=object(), **kwargs)
    assert calls == []


# ---------------------------------------------------------------------------
# wait_for_serve_ready
# ---------------------------------------------------------------------------


def _patch_serve_ready(monkeypatch, *, port_ready=True, healthy=True):
    """Patch the probes wait_for_serve_ready imports lazily, recording calls."""
    calls: list[str] = []

    def _port(*_a, **_k):
        calls.append("port")
        return port_ready

    def _health(*_a, **_k):
        calls.append("health")
        return healthy

    monkeypatch.setattr("sparkrun.utils.is_local_host", lambda host: True)
    monkeypatch.setattr("sparkrun.orchestration.docker.generate_container_name", lambda cid, suffix: "%s_%s" % (cid, suffix))
    monkeypatch.setattr("sparkrun.orchestration.docker.generate_node_container_name", lambda cid, rank: "%s_node_%d" % (cid, rank))
    monkeypatch.setattr("sparkrun.orchestration.health.wait_for_port", _port)
    monkeypatch.setattr("sparkrun.orchestration.health.wait_for_healthy", _health)
    return calls


def test_wait_for_serve_ready_ready(monkeypatch):
    """Both probes passing -> ready, no reason, and a usable health URL."""
    from sparkrun.core.launcher import wait_for_serve_ready

    calls = _patch_serve_ready(monkeypatch)
    result = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime())

    readiness = wait_for_serve_ready(result)

    assert readiness.ready is True
    assert readiness.reason == ""
    assert readiness.head_ip == "127.0.0.1"
    assert readiness.health_url == "http://127.0.0.1:8000/v1/models"
    assert readiness.container == "sparkrun_lifecyclecid_solo"
    assert calls == ["port", "health"]


def test_wait_for_serve_ready_port_failure_skips_health(monkeypatch):
    """A dead port must short-circuit.

    wait_for_healthy treats consecutive connection refusals as "the server
    died", which is exactly what a still-initializing server looks like —
    so it is only sound once the port is confirmed listening.
    """
    from sparkrun.core.launcher import wait_for_serve_ready

    calls = _patch_serve_ready(monkeypatch, port_ready=False)
    result = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime())

    readiness = wait_for_serve_ready(result)

    assert readiness.ready is False
    assert readiness.reason == "port"
    assert calls == ["port"], "wait_for_healthy must not run before the port is up"


def test_wait_for_serve_ready_health_failure(monkeypatch):
    """Port up but never HTTP 200 -> reason='health'."""
    from sparkrun.core.launcher import wait_for_serve_ready

    calls = _patch_serve_ready(monkeypatch, healthy=False)
    result = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime())

    readiness = wait_for_serve_ready(result)

    assert readiness.ready is False
    assert readiness.reason == "health"
    assert calls == ["port", "health"]


def test_wait_for_serve_ready_dry_run_probes_nothing(monkeypatch):
    """--dry-run reports ready without touching the network."""
    from sparkrun.core.launcher import wait_for_serve_ready

    calls = _patch_serve_ready(monkeypatch, port_ready=False, healthy=False)
    result = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime())

    readiness = wait_for_serve_ready(result, dry_run=True)

    assert readiness.ready is True
    assert calls == []


def test_wait_for_serve_ready_uses_serve_port_not_recipe_port(monkeypatch):
    """The probed port is the *resolved* one.

    ``auto_port=True`` (how ``proxy load`` launches) can move the server off
    the recipe's declared port; probing the recipe value would poll a port
    nothing is listening on.
    """
    import dataclasses

    from sparkrun.core.launcher import wait_for_serve_ready

    probed: list[int] = []

    _patch_serve_ready(monkeypatch)
    monkeypatch.setattr(
        "sparkrun.orchestration.health.wait_for_port",
        lambda host, port, **_k: (probed.append(port), True)[1],
    )

    # Recipe declares 8000; auto_port moved the server to 8001.
    result = _make_launch_result(_LifecycleRecipe(port=8000), _LifecycleRuntime())
    result = dataclasses.replace(result, serve_port=8001)

    readiness = wait_for_serve_ready(result)

    assert probed == [8001]
    assert readiness.port == 8001


def test_wait_for_serve_ready_multinode_uses_head_container(monkeypatch):
    """A non-solo launch watches the rank-0 container, not the solo name."""
    import dataclasses

    from sparkrun.core.launcher import wait_for_serve_ready

    _patch_serve_ready(monkeypatch)
    result = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime())
    result = dataclasses.replace(result, is_solo=False, host_list=["h1", "h2"])

    readiness = wait_for_serve_ready(result)

    assert readiness.container == "sparkrun_lifecyclecid_node_0"
    assert readiness.head_host == "h1"


# ---------------------------------------------------------------------------
# Phase 2 (builder) error handling
# ---------------------------------------------------------------------------
#
# The builder phase tolerates exactly one failure: an *unknown* builder, which
# warns and skips. A gated builder and a failing prepare() must both abort the
# launch — for an environment builder (a venv the serve command depends on),
# "skipping" means serving under the wrong interpreter.


def _builder_phase_harness(monkeypatch, tmp_path):
    """Mock just enough of launch_inference's preamble to reach phase 2."""
    from sparkrun.core import launcher

    monkeypatch.setattr(
        "sparkrun.orchestration.distribution.resolve_auto_transfer_mode",
        lambda *a, **kw: type("R", (), {"mode": "local"})(),
    )
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda *a, **kw: {})
    monkeypatch.setattr("sparkrun.orchestration.job_metadata.derive_cluster_id", lambda *a, **kw: "sparkrun_test00000000")
    monkeypatch.setattr(launcher, "resolve_effective_cache_dir", lambda *a, **kw: str(tmp_path))

    class _Cfg:
        hf_cache_dir = tmp_path / "hf"
        cache_dir = tmp_path / "cache"
        missing_mount_source_policy = "fail"
        readiness_port_timeout_s = 240.0
        readiness_health_timeout_s = 600.0

        def get_registry_manager(self):
            return None

    class _Runtime:
        runtime_name = "stub"

        def resolve_container(self, recipe, *, host_hardware=None):
            return "stub:latest"

        def get_family(self):
            return "stub"

        def run(self, *a, **kw):
            return type("R", (), {"containers": {}, "head_host": "h1"})()

    class _Recipe:
        runtime = "stub"
        model = "stub-model"
        env = {}
        builder = "some-builder"
        builder_config = {}
        mods = []
        source_registry = None
        source_registry_url = None
        defaults = {"port": 8000}
        pre_exec = []
        post_exec = []
        post_commands = []
        layout = None
        stop_after_post = False
        executor = ""
        executor_config = None
        is_url_sourced = False
        cluster_config = None
        qualified_name = "stub-recipe"
        name = "stub-recipe"
        container = "stub:latest"
        model_revision = None
        distribution_config = DistributionConfig()

        def build_config_chain(self, overrides=None):
            merged = dict(self.defaults)
            merged.update(overrides or {})

            class _CC:
                def get(self, k, default=None):
                    return merged.get(k, default)

            return _CC()

        def __getstate__(self):
            return {}

    def _launch():
        from sparkrun.core.launcher import launch_inference

        return launch_inference(
            recipe=_Recipe(),
            runtime=_Runtime(),
            host_list=["h1"],
            overrides={},
            config=_Cfg(),
            cluster=None,
            is_solo=True,
            dry_run=True,
            sync_tuning=False,
        )

    return _launch


def test_builder_phase_reraises_a_gated_builder(monkeypatch, tmp_path):
    """A recipe naming a real-but-disabled builder aborts rather than warning."""
    from sparkrun.builders.base import BuilderUnavailableError

    launch = _builder_phase_harness(monkeypatch, tmp_path)

    def _gated(name, v=None):
        raise BuilderUnavailableError("Builder %r is disabled by feature flag 'x'." % name)

    monkeypatch.setattr("sparkrun.core.bootstrap.get_builder", _gated)
    with pytest.raises(BuilderUnavailableError):
        launch()


def test_builder_phase_does_not_swallow_a_prepare_failure(monkeypatch, tmp_path):
    """A ValueError out of prepare() is a build failure, not "builder not
    found" — reporting it as the latter launched the workload anyway."""
    launch = _builder_phase_harness(monkeypatch, tmp_path)

    class _Boom:
        def prepare(self, *a, **kw):
            raise ValueError("bad builder_config")

    monkeypatch.setattr("sparkrun.core.bootstrap.get_builder", lambda name, v=None: _Boom())
    with pytest.raises(ValueError, match="bad builder_config"):
        launch()


class _PastPhase2(Exception):
    """Sentinel: execution reached the step after the builder phase."""


def test_builder_phase_aborts_on_an_unknown_builder(monkeypatch, tmp_path):
    """A named builder that does not resolve is fatal, not skippable.

    This used to warn-and-continue, which meant the image or environment the
    recipe asked for was never built and the workload launched against
    whatever ``container:`` happened to pull — a clean-looking launch serving
    something the recipe did not describe (observed on an ``@spark-arena``
    recipe carrying ``builder: ursuciprian``).  Unlike an unknown serve flag
    there is no engine default to fall through to, so silence has no safe
    reading.  Peer of the gated case below.
    """
    from sparkrun.core import image_preparation

    launch = _builder_phase_harness(monkeypatch, tmp_path)

    def _unknown(name, v=None):
        raise ValueError("Unknown builder: %r" % name)

    real_prepare_images = image_preparation.prepare_images

    def _sentinel(*a, **kw):
        real_prepare_images(*a, **kw)
        raise _PastPhase2()

    monkeypatch.setattr("sparkrun.core.bootstrap.get_builder", _unknown)
    # Fires if phase 2 (image preparation) returned; reaching it at all is the failure.
    monkeypatch.setattr(image_preparation, "prepare_images", _sentinel)

    with pytest.raises(ValueError, match="Unknown builder"):
        launch()


# ---------------------------------------------------------------------------
# Readiness: container naming and stage timing
# ---------------------------------------------------------------------------


def test_wait_for_serve_ready_asks_the_runtime_for_the_head_container(monkeypatch):
    """Ray runtimes head a ``_head`` container, not ``_node_0``.

    ``wait_for_port`` treats "that container isn't running" as proof the
    workload died, so reconstructing the wrong name aborted the wait one
    retry interval in — every Ray launch reached through ``proxy load`` or
    a post-hook recipe reported a phantom startup failure.
    """
    import dataclasses

    from sparkrun.core.launcher import wait_for_serve_ready

    watched: list[str] = []

    def _port(_host, _port, **kwargs):
        watched.append(kwargs.get("container_name"))
        return True

    monkeypatch.setattr("sparkrun.orchestration.health.wait_for_port", _port)
    monkeypatch.setattr("sparkrun.orchestration.health.wait_for_healthy", lambda *a, **k: True)
    monkeypatch.setattr("sparkrun.utils.is_local_host", lambda host: True)

    ray = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime(head_suffix="_head"))
    ray = dataclasses.replace(ray, is_solo=False, host_list=["h1", "h2"])
    assert wait_for_serve_ready(ray).container == "sparkrun_lifecyclecid_head"

    native = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime())
    native = dataclasses.replace(native, is_solo=False, host_list=["h1", "h2"])
    assert wait_for_serve_ready(native).container == "sparkrun_lifecyclecid_node_0"

    assert watched == ["sparkrun_lifecyclecid_head", "sparkrun_lifecyclecid_node_0"]


def test_wait_for_serve_ready_times_both_stages_onto_the_launch_timeline(monkeypatch):
    """Port-open and health-ok are separate spans on the launch's timeline.

    They answer different questions — engine init versus weight load — and
    summing them is the containers-running → serving figure.
    """
    import dataclasses

    from sparkrun.core.launcher import wait_for_serve_ready
    from sparkrun.core.timing import Timeline

    _patch_serve_ready(monkeypatch)
    timeline = Timeline()
    result = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime())
    result = dataclasses.replace(result, timeline=timeline)

    readiness = wait_for_serve_ready(result)

    names = {s["name"]: s for s in timeline.export()["spans"]}
    assert names["serve.port_open"]["status"] == "ok"
    assert names["serve.health_ok"]["status"] == "ok"
    assert readiness.total_wait_s == pytest.approx(readiness.port_wait_s + readiness.health_wait_s)


def test_wait_for_serve_ready_marks_the_stage_that_failed(monkeypatch):
    import dataclasses

    from sparkrun.core.launcher import wait_for_serve_ready
    from sparkrun.core.timing import Timeline

    _patch_serve_ready(monkeypatch, port_ready=False)
    timeline = Timeline()
    result = _make_launch_result(_LifecycleRecipe(), _LifecycleRuntime())
    result = dataclasses.replace(result, timeline=timeline)

    readiness = wait_for_serve_ready(result)

    assert readiness.ready is False and readiness.reason == "port"
    names = {s["name"]: s for s in timeline.export()["spans"]}
    assert names["serve.port_open"]["status"] == "error"
    # The health stage never ran, so it must not appear at all — a zero-duration
    # span there would read as an instantaneous health check.
    assert "serve.health_ok" not in names


def test_core_launcher_requires_configuration_before_preparation(monkeypatch):
    from unittest.mock import Mock
    from sparkrun.core.launcher import launch_inference
    from sparkrun.runtimes.vllm_distributed import VllmDistributedRuntime

    prepare = Mock(side_effect=AssertionError("missing config must fail before preparation"))
    monkeypatch.setattr("sparkrun.core.image_preparation.prepare_images", prepare)
    with pytest.raises(ValueError, match="requires config or sctx"):
        launch_inference(
            recipe=Recipe.from_dict({"model": "test/model", "runtime": "vllm-distributed"}),
            runtime=VllmDistributedRuntime(),
            host_list=["localhost"],
            overrides={},
            dry_run=True,
        )
    prepare.assert_not_called()


@pytest.mark.parametrize("override_mount", [False, True])
def test_post_lifecycle_reuses_full_launch_cache_context(monkeypatch, tmp_path, override_mount):
    from sparkrun.core.launcher import ServeReadiness, post_launch_lifecycle
    from sparkrun.core.runtime_cache import RuntimeCacheMounts
    from sparkrun.orchestration.hooks import build_hook_env, build_hook_launch_context

    recipe = _LifecycleRecipe(post_exec=["true"], post_commands=["true"])
    result = _make_launch_result(recipe, _LifecycleRuntime())
    result.host_list = ["head", "worker-1", "worker-2"]
    result.is_solo = False
    leaf = str(tmp_path / "actual compilation cache")
    result.runtime_cache = RuntimeCacheMounts(leaf=leaf, family_root=str(tmp_path), volumes={leaf: "/cache/runtime"})
    if override_mount:
        result.hook_launch_context = build_hook_launch_context(
            result.host_list,
            {},
            runtime_cache=result.runtime_cache,
            volumes={leaf: "/elsewhere"},
        )
    seen = {}

    def capture(phase):
        def run(*args, launch_context, **kwargs):
            assert launch_context.runtime_cache is result.runtime_cache
            seen[phase] = build_hook_env(launch_context, phase, host="head", container_name="head-container")

        return run

    monkeypatch.setattr("sparkrun.orchestration.hooks.run_post_exec", capture("post_exec"))
    monkeypatch.setattr("sparkrun.orchestration.hooks.run_post_commands", capture("post_commands"))
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda *a, **k: {})

    def no_resolution(*a, **k):
        raise AssertionError("post hooks must not resolve the cache again")

    monkeypatch.setattr("sparkrun.core.runtime_cache.build_runtime_cache_mounts", no_resolution)
    monkeypatch.setattr("sparkrun.core.runtime_cache.resolve_runtime_cache_settings", no_resolution)
    post_launch_lifecycle(
        result,
        remote_cache_dir="/huggingface",
        readiness=ServeReadiness(True, "head", "10.0.0.1", 9001, "head-container"),
    )
    assert seen["post_exec"]["SPARKRUN_NODE_RANK"] == "0"
    assert seen["post_commands"]["SPARKRUN_NODE_RANK"] == ""
    assert seen["post_commands"]["SPARKRUN_RUNTIME_CACHE_DIR"] == ""
    for env in seen.values():
        assert env["SPARKRUN_NUM_NODES"] == "3"
        assert env["SPARKRUN_RUNTIME_CACHE_HOST_DIR"] == ("" if override_mount else leaf)
        assert env["SPARKRUN_RUNTIME_CACHE_HOST"] == ("" if override_mount else "head")
        assert env["SPARKRUN_BASE_URL"] == "http://10.0.0.1:9001/v1"
