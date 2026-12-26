"""Feature flags — channel-aware gating for experimental plugins and behavior.

A feature flag is a named boolean whose *default* value can vary per release
channel (``stable`` / ``beta`` / ``alpha``, see :mod:`sparkrun.core.channels`).
This lets an experimental capability ship on by default for the ``alpha`` train
while staying off for ``stable`` users, without a code change per release.

Resolution precedence (highest first):

1. Environment override — ``<APP_PREFIX>_FEATURE_<NAME>`` (dots/dashes → underscores,
   upper-cased). Handy for CI and one-off debugging.
2. Explicit config override — ``features.<name>: true|false`` in ``config.yaml``.
3. Application profile default for its release channel (``feature_channel_defaults``).
4. Application profile baseline (``feature_defaults``).
5. Core feature-channel default declared on the flag (``channel_defaults``).
6. The flag's baseline ``default`` (used when the core channel isn't listed).
7. Unknown flag → ``False`` (fail closed).

Application defaults follow the configured self-update channel. The independent
core feature channel comes from the profile (stable for alternate applications;
following self-update for Sparkrun) and can be overridden via ``features.channel`` (see
:attr:`sparkrun.core.config.SparkrunConfig.feature_channel`).

Plugins opt into gating by declaring ``required_feature_flag = "<flag-name>"``; the
bootstrap discovery loop skips registering a plugin whose flag resolves off (see
:func:`sparkrun.core.bootstrap.init_sparkrun`).
"""

from __future__ import annotations

from sparkrun.core.registration import enlist_registry_state

import os
from dataclasses import dataclass, field
from typing import Mapping, TYPE_CHECKING

from scitrera_app_framework import ext_parse_bool

from sparkrun.core.channels import CHANNEL_ALPHA, CHANNEL_BETA, CHANNEL_STABLE, normalize_feature_channel

if TYPE_CHECKING:
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.core.plugin_identity import PluginIdentity

_ENV_PREFIX = "SPARKRUN_FEATURE_"


def _env_key(name: str) -> str:
    """Return the environment-variable key that overrides feature *name*."""
    from sparkrun.core.application_profile import env_name

    return env_name("FEATURE_") + name.upper().replace(".", "_").replace("-", "_")


@dataclass(frozen=True)
class FeatureFlag:
    """Definition of a single feature flag.

    Args:
        name: Dotted flag identifier (e.g. ``"executor.k8s"``).
        description: Human-facing one-liner shown by ``setup features list``.
        channel_defaults: Per-channel default overrides, keyed by canonical
            channel name. Channels omitted here fall back to ``default``.
        default: Baseline default used when the active channel is not present
            in ``channel_defaults``.
    """

    name: str
    description: str
    channel_defaults: Mapping[str, bool] = field(default_factory=dict)
    default: bool = False

    def default_for_channel(self, channel: str | None) -> bool:
        """Return the default value of this flag for *channel*."""
        return bool(self.channel_defaults.get(normalize_feature_channel(channel), self.default))


# --------------------------------------------------------------------------
# Registry — the single source of truth for known flags and their defaults.
# --------------------------------------------------------------------------

FEATURE_FLAGS: dict[str, FeatureFlag] = {}
FEATURE_OWNERS: dict[str, PluginIdentity] = {}
DECLARED_FEATURE_OWNERS: dict[str, PluginIdentity] = {}

enlist_registry_state(globals(), "FEATURE_FLAGS", "FEATURE_OWNERS", "DECLARED_FEATURE_OWNERS")


def register_feature(flag: FeatureFlag) -> FeatureFlag:
    """Register *flag* in the global registry and return it.

    Registering an equal flag from the same owner again is a no-op.

    Raises:
        PluginConflictError: The name is already registered with a different
            definition or by a different owner (core counts as an owner).
    """
    from sparkrun.core.plugin_identity import current_registration_owner, PluginIdentity
    from sparkrun.core.registration import claim_registration

    owner = current_registration_owner()
    owner = owner if isinstance(owner, PluginIdentity) else None
    existing = (FEATURE_FLAGS[flag.name], FEATURE_OWNERS.get(flag.name)) if flag.name in FEATURE_FLAGS else None
    if claim_registration(existing, (flag, owner), description="Feature flag", key=flag.name):
        return FEATURE_FLAGS[flag.name]
    FEATURE_FLAGS[flag.name] = flag
    if owner is not None:
        FEATURE_OWNERS[flag.name] = owner
    return flag


def declare_plugin_features(identity, declarations):
    """Remember static ownership without registering disabled capabilities."""
    for name in declarations.get("features", {}):
        if name in FEATURE_FLAGS and name not in FEATURE_OWNERS:
            raise ValueError("Feature %r belongs to core" % name)
    for name in declarations.get("features", {}):
        DECLARED_FEATURE_OWNERS.setdefault(name, identity)


def get_feature(name: str) -> FeatureFlag | None:
    """Return the :class:`FeatureFlag` registered under *name*, or ``None``."""
    return FEATURE_FLAGS.get(name)


def all_features() -> list[FeatureFlag]:
    """Return all registered flags, sorted by name."""
    from sparkrun.core.plugin_policy import LEGACY_PLUGIN_FLAGS

    return [FEATURE_FLAGS[n] for n in sorted(FEATURE_FLAGS) if n not in LEGACY_PLUGIN_FLAGS.values()]


# --------------------------------------------------------------------------
# Resolution.
# --------------------------------------------------------------------------


def _env_override(name: str, env: Mapping[str, str]) -> bool | None:
    """Return the env-var override for *name*, or ``None`` when unset."""
    from sparkrun.core.application_profile import product_env

    raw = product_env("FEATURE_" + name.upper().replace(".", "_").replace("-", "_"), environ=env)
    if raw is None:
        return None
    try:
        return bool(ext_parse_bool(raw))
    except Exception:  # pragma: no cover - ext_parse_bool is permissive
        return None


def _application_default(name: str, config: "SparkrunConfig | None") -> tuple[bool | None, str]:
    """Resolve application policy without coupling it to core feature maturity."""
    from sparkrun.core.application_profile import get_application_profile

    profile = get_application_profile()
    if profile.feature_channel_defaults:
        channel = config.self_update_channel if config is not None else profile.default_channel
        defaults = profile.feature_channel_defaults.get(channel, {})
        if name in defaults:
            return defaults[name], "distribution-channel"
    if name in profile.feature_defaults:
        return profile.feature_defaults[name], "distribution"
    return None, "unset"


def _raw_feature_enabled(
    name: str,
    *,
    config: "SparkrunConfig | None" = None,
    channel: str | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve whether feature *name* is enabled.

    See the module docstring for the full precedence order. Unknown flags
    (no registered definition and no explicit override) resolve to ``False``.
    """
    env = os.environ if env is None else env

    override = _env_override(name, env)
    if override is not None:
        return override

    if config is not None:
        cfg_override = config.feature_override(name)
        if cfg_override is not None:
            return bool(cfg_override)

    default, _source = _application_default(name, config)
    if default is not None:
        return default

    if channel is None:
        channel = config.feature_channel if config is not None else CHANNEL_STABLE

    flag = get_feature(name)
    if flag is not None:
        return flag.default_for_channel(channel)

    # Unknown flag, no override anywhere — fail closed.
    return False


def is_feature_enabled(name: str, *, config=None, channel=None, env=None) -> bool:
    from sparkrun.core.plugin_policy import LEGACY_PLUGIN_FLAGS, plugin_state, policy_source

    for plugin, alias in LEGACY_PLUGIN_FLAGS.items():
        if name == alias:
            from sparkrun.core.plugin_identity import registered_plugin_by_id

            identity = registered_plugin_by_id(plugin)
            source = policy_source(identity.source[0]) if identity else "in-tree"
            return plugin_state(plugin, config, source=source, env=env, channel=channel).enabled
    if name.startswith("gateway.") and not _raw_feature_enabled("gateway", config=config, channel=channel, env=env):
        return False
    owner = FEATURE_OWNERS.get(name) or DECLARED_FEATURE_OWNERS.get(name)
    if owner is not None and (
        name not in FEATURE_FLAGS or not plugin_state(owner.plugin_id, config, source=policy_source(owner.source[0]), env=env).enabled
    ):
        return False
    return _raw_feature_enabled(name, config=config, channel=channel, env=env)


def clear_plugin_features():
    for name in FEATURE_OWNERS:
        FEATURE_FLAGS.pop(name, None)
    FEATURE_OWNERS.clear()
    DECLARED_FEATURE_OWNERS.clear()


def feature_gate_enabled(feature: str, v=None) -> bool:
    """Resolve *feature* for a plugin self-gate at registration time.

    Called from ``Plugin.is_multi_extension`` (which SAF evaluates when a
    plugin registers, before any ``SparkrunContext`` exists), so the config
    is loaded from the standard path rather than an ``sctx``. Environment
    overrides (``SPARKRUN_FEATURE_*``) short-circuit before the file is read.
    """
    config = _gate_config(v)
    return is_feature_enabled(feature, config=config)


def _gate_config(v=None):
    """Load a :class:`SparkrunConfig` for gate resolution (best-effort).

    Read-only — this must never write. Returns ``None`` when a config can't
    be built, in which case resolution falls back to env + channel defaults.
    """
    try:
        from sparkrun.core.config import SparkrunConfig, resolve_config_path

        return SparkrunConfig(resolve_config_path(v))
    except Exception:  # pragma: no cover - defensive; gate degrades to defaults
        return None


def feature_source(
    name: str,
    *,
    config: "SparkrunConfig | None" = None,
    channel: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return where the effective value of *name* comes from.

    One of ``"env"``, ``"config"``, ``"distribution-channel"``,
    ``"distribution"``, ``"channel"``, or ``"unset"``. Used by the
    ``setup features list`` command to explain why a flag is on or off.
    """
    env = os.environ if env is None else env
    if _env_override(name, env) is not None:
        return "env"
    if config is not None and config.feature_override(name) is not None:
        return "config"
    default, source = _application_default(name, config)
    if default is not None:
        return source
    if get_feature(name) is not None:
        return "channel"
    return "unset"


# --------------------------------------------------------------------------
# Built-in flags.
# --------------------------------------------------------------------------

# The docker executor is the default backend and ships ENABLED on every
# channel (``default=True``, no channel overrides). It carries a flag purely for
# uniformity — so every executor self-gates the same way — and to leave the door
# open to disabling docker on hosts/clusters that don't need it. A user can turn
# it off explicitly via ``features.executor.docker: false`` (or the env
# override); unlike the experimental executors below, it is never off by default.
FEATURE_EXECUTOR_DOCKER = register_feature(
    FeatureFlag(
        name="executor.docker",
        description="Default Docker executor (enabled on all channels; disable to drop docker where it isn't needed)",
        default=True,
    )
)


# Runtime gates. Every in-tree runtime can be switched off, so an install can
# offer only the engines it supports; a disabled runtime is hidden from the
# runtime listing and a recipe naming it fails with the flag to enable. One
# flag per engine family: runtime.vllm covers vllm-ray, vllm-distributed and
# eugr-vllm. tokenary is experimental, so it is opt-in on every channel.
def _runtime_flag(engine: str, description: str, *, default: bool = True) -> FeatureFlag:
    return register_feature(FeatureFlag(name="runtime.%s" % engine, description=description, default=default))


FEATURE_RUNTIME_VLLM = _runtime_flag("vllm", "vLLM runtimes (vllm-ray, vllm-distributed, eugr-vllm)")
FEATURE_RUNTIME_SGLANG = _runtime_flag("sglang", "SGLang runtime")
FEATURE_RUNTIME_LLAMA_CPP = _runtime_flag("llama_cpp", "llama.cpp runtime")
FEATURE_RUNTIME_TRTLLM = _runtime_flag("trtllm", "TensorRT-LLM runtime")
FEATURE_RUNTIME_ATLAS = _runtime_flag("atlas", "Atlas runtime")
FEATURE_RUNTIME_MODULAR_MAX = _runtime_flag("modular_max", "Modular MAX runtime")
FEATURE_RUNTIME_TOKENARY = _runtime_flag("tokenary", "tokenary runtime (experimental; off by default)", default=False)
FEATURE_RUNTIME_TENSORFOLD = _runtime_flag("tensorfold", "TensorFold native CUDA runtime")

# The experimental executors are off by default on every channel; users opt
# in explicitly via ``features.executor.*`` in config.yaml (or the
# ``SPARKRUN_FEATURE_*`` env override). The per-channel default mechanism
# (``channel_defaults``) remains available for future flags that want it.
FEATURE_EXECUTOR_LOCAL = register_feature(
    FeatureFlag(
        name="executor.local",
        description="Experimental native (no-container) executor",
        default=False,
    )
)

# The uv-venv builder provisions a Python venv on the target hosts (running
# `uv` and installing packages there) instead of preparing a container image.
# That is real host-side mutation outside a container, so stable keeps it off;
# beta/alpha get it by default since it is the only way to run vllm-class
# runtimes where nested `docker run` doesn't work.
FEATURE_BUILDER_UV_VENV = register_feature(
    FeatureFlag(
        name="builder.uv_venv",
        description="uv-venv environment builder (provisions a host-side Python venv; pairs with executor: local)",
        channel_defaults={CHANNEL_BETA: True, CHANNEL_ALPHA: True},
        default=False,
    )
)

FEATURE_INTEGRATION_K8S = register_feature(
    FeatureFlag(
        name="integration.k8s",
        description="Kubernetes plugin: executor, cluster setup, and JobSet launches",
        channel_defaults={CHANNEL_ALPHA: True},
        default=False,
    )
)

FEATURE_INTEGRATION_ARENA = register_feature(
    FeatureFlag(name="integration.arena", description="Spark Arena commands and benchmark submissions", default=True)
)

FEATURE_CLI_TUNE = register_feature(
    FeatureFlag(
        name="cli.tune",
        description="Runtime kernel tuning commands",
        default=True,
    )
)

FEATURE_CLI_SETUP_TAILSCALE = register_feature(
    FeatureFlag(
        name="cli.setup.tailscale",
        description="Experimental 'sparkrun setup tailscale' command group (join nodes / publish endpoint on a tailnet)",
        default=False,
    )
)

# These two gate *maturity*, not blast radius — which is why they are split at
# the suite boundary rather than at "does it need the container".
#
# The perftest suite has field mileage: it is the common "did my cable work?"
# check, and gating it was friction exactly when a user's networking is already
# broken. So it ships on every channel, and the flag remains only as a kill
# switch (the ``executor.docker`` shape: ``default=True``, no channel
# overrides).
FEATURE_CLI_SETUP_RDMA_TEST = register_feature(
    FeatureFlag(
        name="cli.setup.rdma_test",
        description="'sparkrun setup rdma-test' command (per-link RDMA bandwidth and latency)",
        default=True,
    )
)

# The collective does not have that mileage yet: mpirun across containers, the
# purpose-built nccl-tests image, and a verdict derived from bus bandwidth are
# all young. It rides alpha until they are proven. Note this *narrows* beta,
# which had the collective under the single flag.
#
# Deliberately not gated on "pulls the image": the perftest suite falls back to
# the container when a host lacks perftest, and refusing that would break the
# proven check on non-DGX-OS hosts for no gain. Maturity is the axis; the
# image is incidental to it.
FEATURE_CLI_SETUP_RDMA_TEST_NCCL = register_feature(
    FeatureFlag(
        name="cli.setup.rdma_test.nccl",
        description="Experimental NCCL collective suite for 'setup rdma-test' (--suite nccl/all)",
        channel_defaults={CHANNEL_ALPHA: True},
        default=False,
    )
)

# Loading out-of-tree plugins from ``plugins.paths`` executes user-supplied
# Python at startup; keep it off by default on every channel so a stock install
# never reads (let alone imports) external plugin directories unless the user
# opts in explicitly. See ``sparkrun.core.external_plugins``.
FEATURE_CORE_EXTERNAL_PLUGINS = register_feature(
    FeatureFlag(
        name="core.external_plugins",
        description="Load out-of-tree plugins from 'plugins.paths' in config.yaml at startup",
        default=False,
    )
)

# Visibility-only flag: the 'setup features' group is always functional, but is
# hidden from `setup --help` unless this resolves on. On by default for the beta
# and alpha channels (where poking at flags is expected), off for stable.
FEATURE_CLI_SETUP_FEATURES = register_feature(
    FeatureFlag(
        name="cli.setup.features",
        description="Show the 'sparkrun setup features' group in --help (always functional; on by default for beta/alpha)",
        channel_defaults={CHANNEL_BETA: True, CHANNEL_ALPHA: True},
        default=False,
    )
)


# Keep the gates for separately installed plugins. A flag never installs code.
FEATURE_PLUGIN_COLDSNAP = register_feature(
    FeatureFlag(
        name="plugins.coldsnap",
        description="ColdSnap capture, restore, and materialization (requires the separately installed plugin)",
        default=False,
    )
)


FEATURE_PLATFORM_JETSON = register_feature(
    FeatureFlag(
        name="platform.jetson",
        description="NVIDIA Jetson support: detection, platforms, setup checks and the jetson-orin registries (on for alpha)",
        channel_defaults={CHANNEL_ALPHA: True},
        default=False,
    )
)

FEATURE_SETUP_JETSON_STACK = register_feature(
    FeatureFlag("setup.steps.jetson_stack", "Check Jetson L4T and NVIDIA container prerequisites", default=True)
)


FEATURE_REGISTRY_LIL = register_feature(
    FeatureFlag(
        name="registry.lil",
        description="The @lil registry: lil-catalog launch manifests translated for the B12X vLLM image (opt-in)",
        default=False,
    )
)


# Setup policy is shared by readiness checks and the wizard. Hardware support
# remains a separate prerequisite; these flags never qualify an unknown target.
register_feature(FeatureFlag("cli.setup.wizard", "Guided hardware-aware host setup", default=True))
for _setup_step, _setup_description in {
    "docker": "Check Docker installation",
    "docker_group": "Configure Docker access",
    "nvidia_container": "Check NVIDIA Container Toolkit",
    "nvidia_cdi": "Configure required NVIDIA CDI spec",
    "host_ipc": "Check host IPC lifetime",
    "earlyoom": "Configure earlyoom OOM protection",
    "sudoers": "Configure scoped sudoers rules",
    "ssh_identity": "Check for duplicate SSH host keys and machine IDs",
    "ssh_mesh": "Configure peer SSH access",
    "mgmt_interface": "Report the management interface each host will use",
    "cx7": "Configure Spark CX7 networking",
    "rdma": "Check RDMA fabric readiness",
}.items():
    register_feature(FeatureFlag("setup.steps." + _setup_step, _setup_description, default=True))


FEATURE_PLUGIN_OCI_RELAY = register_feature(
    FeatureFlag(
        name="plugins.oci_relay",
        description="OCI Relay image distribution",
        default=True,
    )
)

register_feature(FeatureFlag("daemon", "Local durable API service", channel_defaults={CHANNEL_ALPHA: True}))

FEATURE_GATEWAY = register_feature(FeatureFlag("gateway", "Inference gateway support and proxy commands", default=True))
