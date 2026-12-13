"""NVIDIA Jetson support: detection, platforms, setup checks and recipe registries.

Contributes, as one removable unit:

* :mod:`.probe`: a read-only device-tree probe run inside core's hardware
  probe, turning the board's integrated GPU into one Jetson accelerator with
  measured shared memory;
* :mod:`.platforms`: the ``jetson-orin`` and ``jetson-thor`` platforms,
  registered ahead of the generic NVIDIA platform;
* :mod:`.setup`: the ``jetson_stack`` readiness check;
* the ``jetson-orin`` and ``jetson-orin-experimental`` registries: the
  ``jetson-orin/`` tree of the Spark Arena recipe registry, kept apart from its
  top-level (DGX Spark) recipes.

On for the alpha channel (feature flag ``platform.jetson``).
"""

from __future__ import annotations

from sparkrun import __version__ as __version__

SPARKRUN_PLUGIN_API_VERSION = 1

FEATURE_FLAG = "platform.jetson"
REGISTRY_URL = "https://github.com/spark-arena/recipe-registry"
OWNER = "jetson"


def register(v) -> None:
    from sparkrun.core.hardware_probe_extensions import register_hardware_probe
    from sparkrun.core.registry import RegistryEntry
    from sparkrun.core.registry_defaults import register_default_registry
    from sparkrun.core.setup_steps import register_setup_step
    from sparkrun.platforms import register_platform

    from .platforms import PLATFORMS
    from .probe import PROBE_SCRIPT, enrich_hardware
    from .setup import JETSON_SETUP_STEP

    register_setup_step(JETSON_SETUP_STEP)
    for platform in PLATFORMS:
        # Ahead of nvidia-generic, which claims every NVIDIA accelerator.
        register_platform(platform(), prepend=True)
    register_hardware_probe("jetson", script=PROBE_SCRIPT, enrich=enrich_hardware)
    register_default_registry(
        RegistryEntry(
            name="jetson-orin",
            url=REGISTRY_URL,
            subpath="jetson-orin/official-recipes",
            description="Official Spark Arena recipes for NVIDIA Jetson Orin",
            trusted=True,
        ),
        owner=OWNER,
    )
    register_default_registry(
        RegistryEntry(
            name="jetson-orin-experimental",
            url=REGISTRY_URL,
            subpath="jetson-orin/experimental-recipes",
            description="Experimental Spark Arena recipes for NVIDIA Jetson Orin",
            visible=False,
            trusted=True,
        ),
        owner=OWNER,
    )
