"""Jetson readiness checks. Host software installation remains explicit."""

from __future__ import annotations

from sparkrun.core.setup_models import CheckItem, OK, WARN, FAIL
from sparkrun.core.setup_steps import SetupStep

PROBE_SCRIPT = r"""
# These presence checks belong to the Jetson stack assessment. Core CDI repair
# and its stale-path scan are not part of the platform's setup plan.
command -v nvidia-ctk >/dev/null 2>&1 && echo "CHECK_NVIDIA_CTK=1" || echo "CHECK_NVIDIA_CTK=0"
[ -s /etc/cdi/nvidia.yaml ] && echo "CHECK_CDI_SPEC=1" || echo "CHECK_CDI_SPEC=0"
if [ -r /etc/nv_tegra_release ]; then
    echo "CHECK_JETSON_L4T=$(head -n 1 /etc/nv_tegra_release)"
fi
if command -v dpkg-query >/dev/null 2>&1; then
    echo "CHECK_JETSON_JETPACK=$(dpkg-query --show --showformat='${Version}' nvidia-jetpack 2>/dev/null || true)"
fi
command -v nvidia-container-runtime >/dev/null 2>&1 && echo "CHECK_JETSON_RUNTIME=1" || echo "CHECK_JETSON_RUNTIME=0"
# Whether dockerd has the runtime registered (daemon.json "runtimes"), which
# `--runtime nvidia` needs; unknown when docker is not usable yet.
if docker_runtimes=$(docker info --format '{{json .Runtimes}}' 2>/dev/null); then
    case "$docker_runtimes" in *'"nvidia"'*) echo "CHECK_JETSON_DOCKER_RUNTIME=1" ;; *) echo "CHECK_JETSON_DOCKER_RUNTIME=0" ;; esac
fi
"""


def _check_release(state, context):
    l4t = state.facts.get("CHECK_JETSON_L4T", "")
    jetpack = state.facts.get("CHECK_JETSON_JETPACK", "")
    return CheckItem(
        "jetson_release",
        "Jetson software release",
        OK if l4t else WARN,
        (l4t + ("; JetPack " + jetpack if jetpack else "")) if l4t else "L4T release could not be identified",
        "Select a container qualified for this target's JetPack/L4T release; setup does not install or upgrade JetPack",
    )


def _check_container(state, context):
    if context.executor_names.get(state.host) != "docker":
        return None
    mode = context.gpu_access_modes.get(state.host)
    if mode == "cdi":
        available = state.facts.get("CHECK_NVIDIA_CTK") == "1" and state.facts.get("CHECK_CDI_SPEC") == "1"
        return CheckItem(
            "jetson_container",
            "Jetson container access (CDI)",
            WARN,
            "CDI spec present; target compatibility still needs validation" if available else "CDI requested but toolkit/spec unavailable",
            "Validate CDI with a container qualified for this JetPack/L4T release; automatic CDI generation is not enabled for Jetson",
        )
    if mode == "gpus":
        return CheckItem(
            "jetson_container",
            "Jetson container GPU access",
            FAIL,
            "gpu_access_mode gpus: the L4T toolkit (CSV mode) refuses the hook --gpus uses",
            "Use gpu_access_mode runtime (the Jetson default): -o gpu_access_mode=runtime, or remove the override",
        )
    if state.facts.get("CHECK_JETSON_RUNTIME") != "1":
        return CheckItem(
            "jetson_container",
            "Jetson container runtime",
            FAIL,
            "nvidia-container-runtime not found",
            "Install the NVIDIA container runtime appropriate for the target's JetPack/L4T release",
        )
    registered = state.facts.get("CHECK_JETSON_DOCKER_RUNTIME")
    if registered == "0":
        return CheckItem(
            "jetson_container",
            "Jetson container runtime",
            FAIL,
            "Docker has no 'nvidia' runtime registered",
            "Register it with: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker",
        )
    return CheckItem(
        "jetson_container",
        "Jetson container runtime",
        OK if registered == "1" else WARN,
        "nvidia runtime registered with Docker" if registered == "1" else "runtime present; Docker's registered runtimes unknown",
        "Make Docker usable without sudo so the registration can be checked",
    )


JETSON_SETUP_STEP = SetupStep(
    "jetson_stack",
    "Jetson software and containers",
    checks=(_check_release, _check_container),
    feature_flag="setup.steps.jetson_stack",
    probe_script=PROBE_SCRIPT,
    order=35,
)
