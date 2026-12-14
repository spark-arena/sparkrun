"""Jetson hardware platforms (Orin, Thor).

Memory is measured on the target (``/proc/meminfo``): a family name never
implies a board capacity, since an Orin is anything from a 4 GB Nano to a
64 GB AGX. Compute capability is fixed per family and declared here, the
same rule as every other platform.

No image, runtime-flag or env defaults on purpose: Jetson software moves with
JetPack/L4T releases, so recipes name the container they were qualified with
rather than inheriting a platform guess.
"""

from __future__ import annotations

from sparkrun.core.hardware import AcceleratorSpec, HostHardware
from sparkrun.core.setup_plans import SetupPlan
from sparkrun.orchestration.collectives import NcclBackend
from sparkrun.platforms.base import HardwarePlatformPlugin

#: Capability tags every Jetson accelerator carries. ``unified-memory`` is what
#: lets core take measured ``MemTotal`` as the GPU's capacity and what recipe
#: ``overrides: when: {capability: unified-memory}`` selects on.
JETSON_CAPABILITIES = frozenset({"cuda", "unified-memory", "jetson"})


class _JetsonPlatform(HardwarePlatformPlugin):
    vendors = frozenset({"nvidia"})
    #: Accelerator model slugs this family answers to: the enricher's own
    #: ``platform_name`` plus the names an inventory may record.
    models: frozenset[str] = frozenset()
    #: Prefixes of ``nvidia-smi`` product names for this family's integrated GPU
    #: (``"Orin (nvgpu)"`` normalizes to ``orin-(nvgpu)``).
    smi_prefixes: tuple[str, ...] = ()
    family_compute_capability = ""
    # A positive, reviewed composition: steps added to core later join these
    # plans only when listed here. ``sudoers`` carries the drop-caches rule the
    # pre-launch page-cache drop needs, which an 8 GB board cannot do without.
    setup_plans = (
        SetupPlan(
            "docker",
            (
                "docker",
                "docker_group",
                "nvidia_container",
                "host_ipc",
                "sudoers",
                "ssh_identity",
                "ssh_mesh",
                "mgmt_interface",
                "jetson_stack",
            ),
        ),
        SetupPlan("local", ("host_ipc", "sudoers", "ssh_identity", "ssh_mesh", "mgmt_interface", "jetson_stack")),
    )

    def matches(self, host_hardware: HostHardware) -> bool:
        return any(self.matches_accelerator(accel) for accel in host_hardware.accelerators)

    def matches_accelerator(self, accelerator: AcceleratorSpec) -> bool:
        return accelerator.vendor == "nvidia" and accelerator.model in self.models

    def is_integrated_gpu(self, accelerator: AcceleratorSpec) -> bool:
        """Whether *accelerator* is this board's GPU as some probe named it."""
        if accelerator.vendor != "nvidia":
            return False
        return self.matches_accelerator(accelerator) or accelerator.model.startswith(self.smi_prefixes)

    def accelerator_vendor(self) -> str:
        return "nvidia"

    def collective_backend(self):
        # The CUDA collective provider; not a claim that multi-node works.
        return NcclBackend()

    def declared_capabilities(self, accelerator: AcceleratorSpec) -> frozenset[str]:
        return JETSON_CAPABILITIES if self.matches_accelerator(accelerator) else frozenset()

    def default_compute_capability(self, accelerator: AcceleratorSpec) -> str | None:
        return self.family_compute_capability if self.matches_accelerator(accelerator) else None

    def default_executor_config(self, executor_name: str) -> dict[str, object]:
        # The NVIDIA runtime is the one GPU path L4T accepts: its toolkit runs in
        # CSV mode and refuses the hook behind --gpus, and no CDI spec ships.
        return {"gpu_access_mode": "runtime"} if executor_name == "docker" else {}

    def default_max_gpu_memory_utilization(self, accelerator: AcceleratorSpec) -> float | None:
        # Scheduling and fit budget, not a serve flag: the OS and the container
        # runtime share the same memory as the GPU.
        return 0.8 if self.matches_accelerator(accelerator) else None

    def validate_host(self, host_hardware: HostHardware) -> list[str]:
        if not self.matches(host_hardware):
            return ["Expected %s accelerator metadata" % self.display_name]
        warnings = list(self.compute_capability_warnings(host_hardware))
        for accelerator in host_hardware.accelerators:
            if self.matches_accelerator(accelerator) and (accelerator.memory_gb is None or accelerator.memory_gb <= 0):
                warnings.append("Jetson shared-memory capacity is unknown; probe the target or set memory_gb explicitly")
        return warnings


class JetsonOrinPlatform(_JetsonPlatform):
    platform_name = "jetson-orin"
    display_name = "NVIDIA Jetson Orin"
    family_compute_capability = "8.7"
    models = frozenset({"jetson-orin", "orin", "jetson-agx-orin", "jetson-orin-nx", "jetson-orin-nano"})
    smi_prefixes = ("orin",)


class JetsonThorPlatform(_JetsonPlatform):
    platform_name = "jetson-thor"
    display_name = "NVIDIA Jetson Thor"
    family_compute_capability = "11.0"
    models = frozenset({"jetson-thor", "thor", "jetson-agx-thor", "jetson-t5000", "jetson-t4000"})
    smi_prefixes = ("thor",)


PLATFORMS = (JetsonOrinPlatform, JetsonThorPlatform)
