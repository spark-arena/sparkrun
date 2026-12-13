"""Read-only Jetson detection, run inside core's hardware probe.

Identifies the family from the device tree (model string, then module IDs in
``compatible``), never from a hostname or a bare Tegra SoC id (DRIVE platforms
are Tegra too). No sudo, no Python or CUDA on the target, no tegrastats.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import replace

from sparkrun.core.hardware import AcceleratorSpec, HostHardware

from .platforms import PLATFORMS, JetsonOrinPlatform, JetsonThorPlatform

# Run on the target by core's fingerprint and combined probes; emit() is core's.
PROBE_SCRIPT = r"""
jetson_dt=/proc/device-tree
if [[ ! -d "$jetson_dt" ]]; then
    jetson_dt=/sys/firmware/devicetree/base
fi
if [[ -r "$jetson_dt/model" || -r "$jetson_dt/compatible" ]]; then
    if [[ -r "$jetson_dt/model" ]]; then
        emit JETSON_DEVICE_MODEL "$(tr '\000\n\r' '   ' < "$jetson_dt/model")"
    fi
    if [[ -r "$jetson_dt/compatible" ]]; then
        emit JETSON_DEVICE_COMPATIBLE "$(tr '\000\n\r' '   ' < "$jetson_dt/compatible")"
    fi
    if [[ -r /proc/meminfo ]]; then
        emit JETSON_MEMORY_KIB "$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo)"
    fi
    if [[ -r /etc/nv_tegra_release ]]; then
        emit JETSON_L4T "$(head -n 1 /etc/nv_tegra_release)"
    fi
    if command -v dpkg-query >/dev/null 2>&1; then
        emit JETSON_JETPACK "$(dpkg-query --show --showformat='${Version}' nvidia-jetpack 2>/dev/null || true)"
    fi
fi
"""

# Module identifiers from NVIDIA's Jetson Linux documentation.
_MODULE_IDS = ((r"nvidia,p(?:3701|3767)(?:-|\b)", JetsonOrinPlatform), (r"nvidia,p3834(?:-|\b)", JetsonThorPlatform))


def _family(parsed: Mapping[str, str], hardware: HostHardware):
    model = parsed.get("JETSON_DEVICE_MODEL", "").lower()
    compatible = parsed.get("JETSON_DEVICE_COMPATIBLE", "").lower()
    found = set()
    if "jetson" in model:
        if re.search(r"\borin\b", model):
            found.add(JetsonOrinPlatform)
        if re.search(r"\b(thor|t5000|t4000)\b", model):
            found.add(JetsonThorPlatform)
    for pattern, platform in _MODULE_IDS:
        if re.search(pattern, compatible):
            found.add(platform)
    for platform in PLATFORMS:
        if platform().matches(hardware):
            found.add(platform)
    if len(found) > 1:
        raise ValueError("Conflicting Jetson family identifiers in target probe")
    return next(iter(found)) if found else None


def enrich_hardware(parsed: Mapping[str, str], hardware: HostHardware) -> HostHardware:
    """Replace the board's GPU, however ``nvidia-smi`` named it, with one Jetson accelerator."""
    if parsed.get("OS", "Linux") != "Linux" or parsed.get("ARCH", "aarch64") not in {"aarch64", "arm64"}:
        return hardware
    platform_type = _family(parsed, hardware)
    if platform_type is None:
        return hardware
    platform = platform_type()
    integrated = [accel for accel in hardware.accelerators if platform.is_integrated_gpu(accel)]
    if sum(accel.count for accel in integrated) > 1:
        raise ValueError("Jetson probe reported multiple integrated GPUs; shared memory must not be counted twice")

    try:
        meminfo_gb = float(parsed.get("JETSON_MEMORY_KIB", "0")) / (1024 * 1024)
    except ValueError:
        meminfo_gb = 0.0
    capacities = [meminfo_gb, *(accel.memory_gb for accel in integrated if accel.memory_gb is not None)]
    capacities = [capacity for capacity in capacities if math.isfinite(capacity) and capacity > 0]
    if not capacities:
        raise ValueError("Jetson identified but shared-memory capacity is unavailable; supply explicit hardware metadata")
    # The smaller measured limit, if the GPU and the OS report different totals.
    memory_gb = round(min(capacities), 2)

    capabilities = frozenset({"cuda", "unified-memory", "jetson", "cuda:sm_" + platform.family_compute_capability.replace(".", "")})
    if parsed.get("IB_PRESENT") == "1":
        capabilities |= {"rdma:roce-v2"}
    # Keep what nvidia-smi probed: the platform declaration outranks it, and
    # compute_capability_warnings reports any disagreement.
    probed_cc = next((accel.compute_capability for accel in integrated if accel.compute_capability), None)
    accelerator = AcceleratorSpec(
        vendor="nvidia",
        model=platform.platform_name,
        memory_gb=memory_gb,
        capabilities=capabilities,
        compute_capability=probed_cc,
    )

    accelerators = []
    inserted = False
    for existing in hardware.accelerators:
        if platform.is_integrated_gpu(existing):
            if not inserted:
                accelerators.append(accelerator)
                inserted = True
        else:
            accelerators.append(existing)
    if not inserted:
        accelerators.append(accelerator)

    facts = [hardware.notes, parsed.get("JETSON_DEVICE_MODEL") or platform.display_name]
    for key, label in (("JETSON_L4T", "L4T"), ("JETSON_JETPACK", "JetPack")):
        if parsed.get(key):
            facts.append("%s: %s" % (label, parsed[key]))
    return replace(hardware, accelerators=accelerators, notes="; ".join(fact for fact in facts if fact))
