"""Common inference launch pipeline.

Shared by ``sparkrun run``, ``sparkrun benchmark``, and
``sparkrun proxy load``.  Callers are responsible for recipe loading,
host resolution, override building, and node trimming *before*
calling :func:`launch_inference`.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Mapping

from sparkrun.core.model_distribution import model_distribution_operation
from sparkrun.core.image_distribution import image_distribution_operation, resolve_distributed_image
from sparkrun.core.progress import PROGRESS
from sparkrun.core.timing import ROOT as TIMELINE_ROOT, STATUS_ERROR, Timeline, timed
from sparkrun.core.readiness import DEFAULT_PORT_READY_TIMEOUT_S, DEFAULT_HEALTH_READY_TIMEOUT_S, resolve_readiness_settings
from sparkrun.core.readiness import (
    OPENAI_CHAT_STREAM,
    ReadinessObserver,
    ReadinessCancellation,
    ObservationUnavailable,
    resolve_inference_style,
    validate_readiness_policy,
)

if TYPE_CHECKING:
    from sparkrun.core.hardware import HostHardware
    from sparkrun.core.hardware_assessment import HardwareAssessment
    from sparkrun.core.backend_select import BackendBundle
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.core.context import SparkrunContext
    from sparkrun.core.progress import LaunchProgress
    from sparkrun.core.recipe import Recipe
    from sparkrun.core.runtime_cache import RuntimeCacheMounts
    from sparkrun.core.registry import RegistryEntry, RegistryManager
    from sparkrun.orchestration.comm_env import ClusterCommEnv
    from sparkrun.orchestration.hooks import HookLaunchContext
    from sparkrun.runtimes.base import RuntimePlugin
    from sparkrun.builders.base import BuilderPlugin
    from sparkrun.core.execution import ExecutionContext, PreparedExecution, RecipeExecutionStrategy

logger = logging.getLogger(__name__)


@dataclass
class LaunchResult:
    """Result of :func:`launch_inference`."""

    rc: int
    cluster_id: str
    host_list: list[str]
    is_solo: bool
    runtime: RuntimePlugin
    recipe: Recipe
    overrides: dict[str, Any]
    container_image: str
    effective_cache_dir: str
    serve_port: int
    config: SparkrunConfig
    recipe_ref: str | None = None
    comm_env: "ClusterCommEnv | None" = None
    ib_ip_map: dict[str, str] = field(default_factory=dict)
    ib_iface_map: dict[str, str] = field(default_factory=dict)
    serve_command: str = ""
    runtime_info: dict[str, str] = field(default_factory=dict)
    builder: BuilderPlugin | None = None
    backends: dict[str, "BackendBundle"] = field(default_factory=dict)
    """Per-host backend bundles resolved from fingerprint/hardware metadata.

    Covers all participating hosts. A single-rank target without a collective
    provider carries an explicit no-provider bundle. Missing maps in direct
    runtime calls are resolved from selected hardware.
    """
    timeline: Timeline | None = None
    """Launch-stage span timeline.

    Covers up to the point containers are running; the readiness wait that
    follows is recorded by :func:`wait_for_serve_ready` onto the same
    timeline, so a consumer reading it after readiness sees the whole
    launch-to-serving story."""
    startup_observation: dict[str, Any] = field(default_factory=dict)
    runtime_cache: RuntimeCacheMounts | None = None
    """Exact compilation-cache mount plan used for launch, retained for hooks."""
    hook_launch_context: HookLaunchContext | None = None
    """Runtime snapshot including final volumes; older/provider launches may omit it."""
    recipe_trusted: bool | None = None
    """The hook trust verdict this launch ran under, reused by the post-launch
    hooks so pre_exec and post_exec/post_commands decide once.  ``None`` when
    the producer recorded none (the post-launch path then resolves it)."""


#: Recipe surfaces that execute commands, in the order a launch runs them.
#: ``mods`` become ``pre_exec`` entries during the launch, so they are gated
#: with the hooks rather than after the fact.
RECIPE_HOOK_KINDS = ("pre_exec", "mods", "post_exec", "post_commands")


def recipe_hook_commands(recipe: Recipe) -> dict[str, tuple[str, ...]]:
    """Return the recipe's hook commands by kind, omitting empty kinds.

    Mapping entries (``copy`` / ``command`` with ``timeout``) are rendered
    as one line each by :func:`~sparkrun.orchestration.hooks.describe_hook_entry`.
    """
    from sparkrun.utils.text import coerce_command_list

    from sparkrun.orchestration.hooks import describe_hook_entry

    hooks: dict[str, tuple[str, ...]] = {}
    for kind in RECIPE_HOOK_KINDS:
        entries = [describe_hook_entry(entry) for entry in coerce_command_list(getattr(recipe, kind, None))]
        if entries:
            hooks[kind] = tuple(entries)
    return hooks


def resolve_recipe_trust(
    recipe: Recipe, trust_cli: bool, *, registry_entry: RegistryEntry | None = None, sctx: SparkrunContext | None = None
) -> bool:
    """Decide whether recipe hooks (pre_exec/mods/post_exec/post_commands) are trusted.

    A recipe is trusted when any of these hold:

    * the user passed ``--trust`` on the CLI (``trust_cli=True``);
    * the recipe was loaded from a local filesystem path (no
      ``source_registry`` *and* not fetched from a URL);
    * the recipe came from a registry that the local ``registries.yaml``
      marks as ``trusted: true`` (per-registry opt-in stored in
      :class:`sparkrun.core.registry.RegistryEntry`), with a URL matching
      the source recorded when the recipe was loaded. A missing recorded URL
      requires reloading the recipe or explicit caller trust.

    Recipes fetched from a remote URL (``recipe.is_url_sourced``) are
    **never** auto-trusted, even though they carry no ``source_registry``:
    a "run this link" recipe must not silently execute its hooks. They
    require ``--trust`` or interactive confirmation.

    Trust is a **local** decision: it lives in the user's
    ``~/.config/sparkrun/registries.yaml``.  A manifest in the source
    repository cannot grant itself trust; the user must opt in either via
    the bootstrap defaults (registries shipped as ``trusted=True`` in
    :data:`sparkrun.core.registry.FALLBACK_DEFAULT_REGISTRIES`) or
    explicitly via ``sparkrun registry trust <name>`` /
    ``sparkrun registry add --trust <url>``.

    Args:
        recipe: The loaded recipe (used for ``source_registry``
            introspection).
        trust_cli: CLI ``--trust`` flag value.
        registry_entry: Already-resolved entry from this operation's inventory,
            used without another lookup. Do not reuse it across operations.
        sctx: Optional shared context for local registry inventory. Trust lookup
            never starts manifest discovery or registry synchronization.

    Returns:
        True when the hook commands may run without per-launch
        confirmation, False when they should be gated by an interactive
        prompt.
    """
    if trust_cli:
        return True
    # An included base contributes hooks, mounts and executor_config just as
    # the including recipe does, so the chain is only as trusted as its least
    # trusted member: a local wrapper must not launder a third-party base.
    if not _include_chain_trusted(recipe, sctx=sctx):
        return False
    # URL-sourced recipes carry no source_registry but must not be
    # auto-trusted — they are the least-trustworthy source.  Direct
    # attribute access (not getattr-with-default) so a future rename
    # fails loudly in tests rather than silently auto-trusting.
    if recipe.is_url_sourced:
        return False
    if recipe.source_registry is None:
        return True  # local filesystem recipe
    # Any failure to consult the local registries.yaml → untrusted.
    try:
        from sparkrun.core.config import SparkrunConfig
        from sparkrun.core.registry import RegistryError

        entry = registry_entry
        if entry is None:
            mgr = sctx.registry_manager if sctx is not None else SparkrunConfig().get_registry_manager()
            entry = mgr.get_registry(recipe.source_registry, allow_discovery=False)
        return bool(
            recipe.source_registry_url
            and entry.name == recipe.source_registry
            and entry.url == recipe.source_registry_url
            and entry.enabled
            and entry.trusted
        )
    except RegistryError:
        return False
    except Exception:
        logger.debug("resolve_recipe_trust: failed to consult registries.yaml", exc_info=True)
        return False


def _include_chain_trusted(recipe: Recipe, *, sctx: SparkrunContext | None = None) -> bool:
    """True when every registry-sourced base in ``recipe.include_chain`` is trusted.

    Sibling includes (no registry recorded) share the source of the recipe
    that included them, so the outer recipe's own check covers them.
    """
    chain = getattr(recipe, "include_chain", None) or ()
    registry_sources = [source for source in chain if getattr(source, "registry", None)]
    if not registry_sources:
        return True
    try:
        from sparkrun.core.config import SparkrunConfig

        mgr = sctx.registry_manager if sctx is not None else SparkrunConfig().get_registry_manager()
        for source in registry_sources:
            entry = mgr.get_registry(source.registry, allow_discovery=False)
            if not (entry.url == source.registry_url and entry.enabled and entry.trusted):
                return False
        return True
    except Exception:
        logger.debug("resolve_recipe_trust: could not verify include chain", exc_info=True)
        return False


#: ``executor_config`` keys an untrusted recipe must not set.  Each maps to a
#: ``docker run`` flag that can break container isolation or expose host state:
#: ``privileged``/``cap_add``/``security_opt`` defeat the rootless hardening;
#: ``devices`` grants raw device access (``/dev/mem``, ``/dev/sda``); ``user``
#: can run the container as root; ``volumes`` bind-mounts host paths.  Honouring
#: any of these for a "run this link" recipe is a host-takeover primitive, so we
#: fail closed unless the recipe is trusted.  Innocuous resource knobs
#: (``shm_size``, ``network``, ``memory_limit``, ``ulimit``, ``restart_policy``,
#: ``auto_remove``, ``labels`` …) are intentionally absent.  ``ipc`` is gated on
#: its *value* instead — see :data:`_UNTRUSTED_IPC_MODES`.
_TRUST_GATED_EXECUTOR_KEYS = frozenset({"privileged", "cap_add", "security_opt", "devices", "user", "volumes"})

#: ``ipc`` modes an untrusted recipe may select: the ones that put the container
#: in a **fresh** IPC namespace of its own.  ``""`` is included because an empty
#: value emits no ``--ipc`` flag at all, leaving Docker's own ``private``.
#:
#: This is an allowlist, not a denylist of ``host``, because more than one value
#: reaches out of the container and the set is open-ended: ``host`` shares the
#: host's IPC namespace and ``/dev/shm`` (read/write access to every other
#: tenant's POSIX shared memory and semaphores on that machine, and the ability
#: to delete them), while ``container:<name>`` joins one specific other
#: workload's namespace — and sparkrun container names are derivable from a
#: cluster_id, so that is a targeted lateral read rather than a lucky one.
#: An unrecognised or non-string value therefore fails closed too.
#:
#: This was an ungated resource knob while ``host`` was the default, when
#: setting it changed nothing.  It is an escalation now that the default is a
#: container-owned namespace (see ``docker.DOCKER_IPC_DEFAULT``): an untrusted
#: recipe asking for ``host`` is asking to leave the sandbox it was granted.
#: Narrowing it (``shareable`` → ``private``) stays free, as it should.
_UNTRUSTED_IPC_MODES = frozenset({"", "none", "private", "shareable"})

#: Executors an untrusted recipe is allowed to select.  Only the Docker executor
#: runs the workload inside a rootless, namespaced container — the sandbox that
#: justifies running a registry/URL recipe's serve ``command`` without a prompt.
#: ``local`` runs the command natively via ``setsid bash -c`` (no container at
#: all) and ``k8s`` wedges it into ``kubectl run``; selecting either from an
#: untrusted recipe is arbitrary host code execution, so they require trust.
_TRUSTED_DEFAULT_EXECUTORS = frozenset({"", "docker"})


def recipe_isolation_overrides(recipe: Recipe) -> list[str]:
    """Describe each container-isolation override *recipe* declares, in gate order.

    The pure half of :func:`_enforce_recipe_mount_trust`: an untrusted recipe
    with any of these is refused, and ``--trust`` (or answering yes at the CLI's
    trust prompt) authorizes all of them, so the prompt lists them too.
    """
    from sparkrun.core.recipe import is_local_model_path

    problems: list[str] = []

    # Direct attribute access (not getattr-with-default): these are always set
    # by ``Recipe.__init__`` / ``__setstate__``, so a rename should raise loudly
    # here rather than silently disabling the security gate.
    cc = recipe.cluster_config
    if cc is not None and not cc.is_empty():
        problems.append(
            "This recipe sets cluster_config host/path overrides (pre-placed model "
            "path or cache-dir redirection), which can expose host paths to the "
            "container. They are only honoured for trusted recipes; re-run with "
            "--trust after auditing this recipe."
        )

    # An absolute path in ``model:`` is sugar for ``resolved_model_path``: it
    # identity-mounts that host directory into the container (see
    # ``resolved_model_volume``).  Same host-exposure risk as the cluster_config
    # hatch above, so gate it the same way — an untrusted "run this link" recipe
    # must not be able to mount an arbitrary host path via ``model:``.
    if is_local_model_path(recipe.model):
        problems.append(
            "This recipe's model is an absolute host path (%r), which identity-mounts "
            "that host directory into the container. It is only honoured for trusted "
            "recipes; re-run with --trust after auditing this recipe." % recipe.model
        )
    exec_cfg = recipe.executor_config
    if isinstance(exec_cfg, dict):
        # Gate on *presence* of the key, not truthiness: ``security_opt: []`` is a
        # deliberate attempt to clear the no-new-privileges hardening, so an empty
        # list must be caught too.
        gated = sorted(k for k in _TRUST_GATED_EXECUTOR_KEYS if k in exec_cfg)
        if gated:
            problems.append(
                "This recipe sets privileged executor_config keys %s, which can "
                "break container isolation (extra host bind mounts, --privileged, "
                "raw --device access, or running as root). They are only honoured "
                "for trusted recipes; re-run with --trust after auditing this "
                "recipe." % gated
            )

        # ``ipc`` is gated on its value, not its presence: a recipe may narrow
        # the namespace freely, but reaching *out* of the container's own is an
        # escalation. See _UNTRUSTED_IPC_MODES.
        raw_ipc = exec_cfg.get("ipc")
        if raw_ipc is not None and str(raw_ipc).strip().lower() not in _UNTRUSTED_IPC_MODES:
            problems.append(
                "This recipe sets executor_config ipc=%r, which places the workload "
                "outside its own IPC namespace — sharing the host's /dev/shm (every "
                "other tenant's POSIX shared memory and semaphores on that machine), "
                "or joining another container's. Only %s are honoured for untrusted "
                "recipes; re-run with --trust after auditing this recipe."
                % (raw_ipc, ", ".join(sorted(m for m in _UNTRUSTED_IPC_MODES if m)))
            )

    # The executor *selector* is itself an isolation control: only ``docker``
    # runs the serve command inside a rootless container.  ``local`` runs it
    # natively (``setsid bash -c``) and ``k8s`` via ``kubectl run`` — both with
    # no container boundary — so an untrusted recipe selecting either is direct
    # host code execution.  Check both the dedicated ``executor`` field and the
    # selector smuggled through ``executor_config`` (``executor`` /
    # ``executor_type``, the same keys ``ExecutorConfig.from_chain`` reads).
    # ``Recipe.__init__`` always stores ``executor`` as a str; the isinstance
    # guard only keeps non-str sentinels (e.g. test mocks) from being coerced
    # into a spurious selector — a real untrusted recipe cannot reach here with
    # a non-str executor.
    raw_selected = recipe.executor if isinstance(recipe.executor, str) else ""
    selected = raw_selected.strip().lower()
    if isinstance(exec_cfg, dict):
        smuggled = exec_cfg.get("executor") or exec_cfg.get("executor_type")
        if smuggled and not selected and isinstance(smuggled, str):
            selected = smuggled.strip().lower()
    if selected not in _TRUSTED_DEFAULT_EXECUTORS:
        problems.append(
            "This recipe selects the %r executor, which runs the workload outside "
            "a Docker container (no rootless / namespace isolation). It is only "
            "honoured for trusted recipes; re-run with --trust after auditing this "
            "recipe." % selected
        )
    return problems


def _enforce_recipe_mount_trust(recipe: Recipe, trusted: bool) -> None:
    """Reject untrusted recipes that try to escape container isolation.

    Several recipe-controlled surfaces can expose host state to the workload
    container or defeat the rootless-by-default hardening:

    * ``cluster_config`` — the (undocumented) ``resolved_model_path`` /
      ``remote_cache_dir`` / ``local_cache_dir`` launch overrides, which
      identity-mount a host directory and repoint the serve argument at it;
    * ``executor_config`` privilege keys (:data:`_TRUST_GATED_EXECUTOR_KEYS`) —
      ``privileged``/``cap_add``/``security_opt``/``devices``/``user``/``volumes``.
      These sit *above* the executor's rootless ``apply_runtime_adjustments``
      layer in :func:`resolve_executor`'s chain, so a recipe that sets them wins
      over the hardening (e.g. ``privileged: true`` → ``docker run --privileged``);
    * ``executor_config.ipc``, gated on its **value** rather than its presence
      (:data:`_UNTRUSTED_IPC_MODES`) — narrowing the namespace is free, leaving
      it for the host's or another container's is not.

    All are infra-level escape hatches.  Honouring them for an untrusted
    (registry- or URL-sourced) recipe would let "run this link" mount ``/``,
    grant ``--privileged``, or pass through ``/dev/mem`` and take over the host.
    They are allowed only for trusted recipes (local, default-registry, or
    ``--trust``); an untrusted recipe that sets them fails closed here, at the
    single launch choke point shared by ``run``/``benchmark``/``proxy``.

    Raises:
        RecipeError: when an untrusted recipe declares any gated surface (the
            first one, as :func:`recipe_isolation_overrides` orders them).
    """
    if trusted:
        return
    from sparkrun.core.recipe import RecipeError

    problems = recipe_isolation_overrides(recipe)
    if problems:
        raise RecipeError(problems[0])


def _format_missing_mounts(missing: dict, keep: set) -> str:
    """Render ``{host: [path, ...]}`` as ``host: a, b; host2: c``, filtered to *keep*."""
    parts = []
    for host, paths in sorted(missing.items()):
        relevant = [p for p in paths if p in keep]
        if relevant:
            parts.append("%s: %s" % (host, ", ".join(sorted(relevant))))
    return "; ".join(parts)


def _verify_mount_sources(recipe, hosts, ssh_kwargs, *, runtime, cluster, config, overrides, host_executors=None) -> None:
    """Fail fast when host paths the launch will bind are missing on the targets.

    Two path sets, probed in **one** pass because they share a substrate and an
    SSH fan-out, but reported separately because they mean different things:

    * **Pre-placed model weights** — an absolute-path ``model:`` or
      ``cluster_config.resolved_model_path`` promises the weights already exist
      on every node, so download + distribution are *skipped*.  Verifying that
      promise before committing to the skip is unconditional: there is no
      configuration under which serving weights that aren't there is what the
      user meant.
    * **``executor_config.volumes`` sources** — extra bind mounts the recipe or
      cluster asked for.  Governed by ``mounts.missing_source`` (default
      ``fail``); see :attr:`SparkrunConfig.missing_mount_source_policy` for why
      failing is the default and when ``warn`` is the honest setting.

    Which volumes count is the **executor's** answer
    (:meth:`~sparkrun.orchestration.executors._base.Executor.bind_mount_sources`),
    not a read of ``executor_config`` here — the ``local`` executor mounts
    nothing, so its ``volumes:`` are inert and checking them would fail a
    working launch.

    *host_executors* (host → executor) is what ``launch_inference`` passes: the
    very executors the launch will run with, so ``--executor`` and CLI
    ``executor_config`` reach the probe.  Hosts whose executors are of one
    type and bind the same sources share one probe.  Without it, one executor
    is resolved from *overrides* for every host.

    Best-effort and non-fatal by design: an unresolvable executor (e.g. a
    gated-off provider) or an unreachable/unverifiable host is *skipped* rather
    than blocking the launch — only a *confirmed*-missing path raises.  The
    caller guards ``dry_run`` (no SSH).
    """
    from sparkrun.core.recipe import RecipeError
    from sparkrun.orchestration.primitives import resolved_model_volume

    model_paths = list(resolved_model_volume(recipe))  # identity-mount source path(s)

    if host_executors is None:
        from sparkrun.orchestration.executor import resolve_executor

        try:
            executor = resolve_executor(recipe=recipe, cluster=cluster, runtime=runtime, config=config, cli_overrides=overrides)
        except Exception:
            # If the executor can't be resolved here, the runtime will surface the
            # real error at launch — don't pre-empt it with a preflight failure.
            logger.debug("mount-source preflight: executor unresolvable; skipping probe", exc_info=True)
            return
        host_executors = dict.fromkeys(hosts, executor)

    policy = config.missing_mount_source_policy if config is not None else "fail"
    # (executor type, volume paths) → (executor, hosts): one probe per group.
    groups: dict[tuple, tuple] = {}
    for host in hosts:
        executor = host_executors.get(host)
        if executor is None:
            continue
        volumes: list[str] = []
        if policy != "ignore":
            try:
                volumes = [p for p in (executor.bind_mount_sources() or []) if p not in model_paths]
            except Exception:
                logger.debug("mount-source preflight: bind_mount_sources failed; skipping volumes", exc_info=True)
        groups.setdefault((type(executor), tuple(volumes)), (executor, []))[1].append(host)

    volume_paths: set[str] = set()
    missing: dict[str, list[str]] = {}
    for (_type, volumes), (executor, group_hosts) in groups.items():
        probe = model_paths + list(volumes)
        if not probe:
            continue
        volume_paths.update(volumes)
        try:
            missing.update(executor.verify_mount_sources(probe, group_hosts, ssh_kwargs=ssh_kwargs) or {})
        except Exception:
            logger.debug("mount-source preflight: probe failed; skipping", exc_info=True)
    if not missing:
        return

    model_detail = _format_missing_mounts(missing, set(model_paths))
    if model_detail:
        raise RecipeError(
            "Pre-placed model weights were not found on the target host(s). The model "
            "path must already exist on every node (download + distribution are skipped "
            "for on-disk weights). Missing — %s" % model_detail
        )

    volume_detail = _format_missing_mounts(missing, set(volume_paths))
    if not volume_detail:
        return

    message = (
        "Bind mount source(s) from executor_config.volumes do not exist on the target host(s). Docker "
        "creates a missing source as an empty root-owned directory instead of failing, and sparkrun runs "
        "the container as the SSH user by default — so the workload would start without the content it "
        "expects, or die with a permission error from inside the container. Missing — %s. Create the "
        "path(s) on every host, package the content as a `mods:` entry (copied into the container at "
        "launch, so it needs no host path), bake it into the image, or set `mounts.missing_source: warn` "
        "in config.yaml to launch anyway." % volume_detail
    )
    if policy == "warn":
        logger.warning(message)
        return
    raise RecipeError(message)


def builder_transforms_image(recipe, v=None) -> bool:
    """Backward-compatible facade for shared image preparation."""
    from sparkrun.core.image_preparation import builder_transforms_image as _shared_check

    return _shared_check(recipe, v)


def _verify_image_command_passthrough(
    recipe,
    image,
    hosts,
    ssh_kwargs,
    *,
    runtime,
    cluster,
    config,
    executor_config,
    rootless,
    auto_user,
    host_hardware,
    v,
    executor=None,
) -> None:
    """Fail fast when the image's ENTRYPOINT would swallow sparkrun's command.

    sparkrun appends its launcher as CMD *arguments*, so an image whose
    ENTRYPOINT consumes them (``ENTRYPOINT ["vllm","serve"]``) runs a different
    program than intended — while the passthrough wrappers most NGC images ship
    (``/opt/nvidia/nvidia_entrypoint.sh``, ending in ``exec "$@"``) are fine and
    must be left alone.  Only a probe can tell them apart; see
    :meth:`~sparkrun.orchestration.executors._base.Executor.verify_command_passthrough`.

    Fails closed rather than auto-clearing the ENTRYPOINT.  The probe does
    establish that clearing it *works*, but not that clearing it is *harmless* —
    a consuming entrypoint may also perform setup the workload needs — so this
    names both supported fixes and leaves the choice to the operator.

    ``launch_inference`` passes the probe host's own launch *executor*, so the
    probe container starts under exactly the launch's accelerator flags
    (``host_hardware`` is what pins DGX Spark to ``--gpus`` over CDI) and
    executor overrides.  Without one, it is resolved with the same arguments.

    Best-effort, matching :func:`_verify_pre_placed_model`: an unresolvable
    executor, an unreachable host, or any probe error is skipped rather than
    blocking.  Only a *confirmed* consuming entrypoint raises.
    """
    from sparkrun.core.recipe import RecipeError

    if not image or not hosts:
        return

    if executor is None:
        from sparkrun.orchestration.executor import resolve_executor

        try:
            executor = resolve_executor(
                recipe=recipe,
                cluster=cluster,
                runtime=runtime,
                config=config,
                cli_overrides=executor_config if isinstance(executor_config, dict) else None,
                rootless=rootless,
                auto_user=auto_user,
                host_hardware=host_hardware,
                v=v,
            )
        except Exception:
            logger.debug("image entrypoint preflight: executor unresolvable; skipping probe", exc_info=True)
            return

    try:
        probe = executor.verify_command_passthrough(image, hosts, ssh_kwargs=ssh_kwargs)
    except Exception:
        logger.debug("image entrypoint preflight: probe failed; skipping", exc_info=True)
        return

    if probe is None or not probe.consumes_command:
        return

    raise RecipeError(
        "Container image %s declares ENTRYPOINT %s, which consumes the command sparkrun "
        "appends rather than running it, so the workload would never start — the image's "
        "own program parses sparkrun's launcher as its flags. Verified on %s: the same "
        "command runs correctly once the entrypoint is cleared.\n"
        "\n"
        "Fix it in the recipe:\n"
        "\n"
        "    executor_config:\n"
        '      entrypoint: ""\n'
        "\n"
        "or for a one-off run, pass:  -o entrypoint=''" % (image, probe.entrypoint or "(unknown)", probe.host)
    )


def resolve_effective_runtime_cache_dir(
    host_list: list[str],
    ssh_kwargs: dict,
    config: SparkrunConfig,
    dry_run: bool = False,
    cluster: ClusterDefinition | None = None,
) -> str:
    """Resolve the target hosts' sparkrun cache dir for the runtime cache.

    Same shape and the same reasoning as :func:`resolve_effective_cache_dir`:
    the compilation cache lives on the *targets*, so its root must resolve
    against their ``$HOME``, not the control machine's.  A probe failure
    degrades to the control machine's path rather than raising — the runtime
    cache is an optimization, and a wrong guess costs a recompile (the
    directory simply won't pre-exist) while an exception would cost the launch.
    """
    configured = getattr(cluster, "sparkrun_cache_dir", None)
    if configured:
        return str(configured)

    from sparkrun.utils import is_local_host
    from sparkrun.orchestration.primitives import probe_remote_sparkrun_cache

    head = host_list[0] if host_list else None
    ssh_user = ssh_kwargs.get("ssh_user")
    cross_user = ssh_user is not None and ssh_user != os.environ.get("USER", "root")

    if head and not dry_run and (not is_local_host(head) or cross_user):
        try:
            return probe_remote_sparkrun_cache(head, **ssh_kwargs)
        except Exception:
            logger.debug("runtime_cache: cache-dir probe failed on %s; using local default", head, exc_info=True)

    return str(config.cache_dir)


def resolve_launch_runtime_cache(
    *,
    runtime: RuntimePlugin,
    recipe: Recipe,
    overrides: dict | None,
    config: SparkrunConfig,
    cluster: ClusterDefinition | None,
    host_list: list[str],
    ssh_kwargs: dict,
    image: str,
    cli_override: dict | None = None,
    probe_image: bool = True,
    dry_run: bool = False,
) -> RuntimeCacheMounts | None:
    """Resolve the runtime (compilation / autotune) cache mounts for a launch.

    Shared by the launch and ``api.materialize`` so both report the same
    ``/cache/runtime`` mount and env. ``dry_run=True`` makes it read-only: no
    cache-dir probe and no image-identity probe (both fall back as documented
    on :func:`resolve_effective_runtime_cache_dir` and
    :func:`~sparkrun.core.runtime_cache.probe_image_identity`).

    Wholly best-effort: any failure degrades to ``None`` ("no cache") rather
    than failing a launch that would otherwise work.
    """
    try:
        from sparkrun.core.runtime_cache import (
            build_runtime_cache_mounts,
            probe_image_identity,
            resolve_runtime_cache_root,
            resolve_runtime_cache_settings,
            runtime_cache_disabled_by_env,
        )
        from sparkrun.orchestration.job_metadata import derive_recipe_fingerprint

        settings = resolve_runtime_cache_settings(
            runtime=runtime,
            config=config,
            cluster=cluster,
            recipe=recipe,
            cli_override=cli_override,
            env_disabled=runtime_cache_disabled_by_env(),
        )
        if not settings.enabled:
            return None
        root = resolve_runtime_cache_root(
            settings,
            resolve_effective_runtime_cache_dir(host_list, ssh_kwargs, config, dry_run=dry_run, cluster=cluster),
        )
        # Derived *after* the platform runtime flags are folded in, deliberately.
        # The fingerprint then reflects the platform flags this hardware
        # actually gets — which is what a per-configuration autotuner cache
        # wants, since those tactics are hardware-specific anyway.  It is
        # stable across relaunches on the same cluster, so hits still land.
        return build_runtime_cache_mounts(
            runtime=runtime,
            recipe=recipe,
            settings=settings,
            root=root,
            image=image,
            # Only probed when the key needs it — see probe_image_identity.
            image_identity=(
                probe_image_identity(image, host_list, ssh_kwargs, dry_run=dry_run) if settings.key_by_image and probe_image else None
            ),
            fingerprint=derive_recipe_fingerprint(recipe, overrides),
        )
    except Exception:
        logger.debug("runtime_cache: resolution failed; launching without it", exc_info=True)
        return None


def resolve_effective_cache_dir(
    cache_dir: str | None,
    host_list: list[str],
    ssh_kwargs: dict,
    config: SparkrunConfig,
    dry_run: bool = False,
) -> str:
    """Resolve the remote HF cache path to a concrete absolute string.

    - If *cache_dir* is given (cluster ``cache_dir`` or CLI override), use it
      as-is.
    - Otherwise, when targeting a remote host (or running cross-user), probe
      the head node via SSH so the resolved path reflects the SSH login user's
      ``$HOME`` / ``HF_HOME`` rather than the control machine's.
    - For the single-localhost same-user fast path, fall back to the control
      machine's HF cache.

    Returning a concrete path here avoids embedding shell-expansion expressions
    downstream, where ``shlex.quote``-aware code paths (volume mounts, ssh
    quoted commands) would prevent the expansion from running.
    """
    if cache_dir:
        return cache_dir

    from sparkrun.utils import is_local_host
    from sparkrun.orchestration.primitives import probe_remote_hf_cache

    head = host_list[0] if host_list else None
    ssh_user = ssh_kwargs.get("ssh_user")
    cross_user = ssh_user is not None and ssh_user != os.environ.get("USER", "root")

    if head and not is_local_host(head):
        return probe_remote_hf_cache(head, dry_run=dry_run, **ssh_kwargs)
    if head and cross_user:
        return probe_remote_hf_cache(head, dry_run=dry_run, **ssh_kwargs)

    return str(config.hf_cache_dir)


def resolve_platform_runtime_flags(runtime_name, host_hardware, overrides) -> dict[str, object]:
    """Common command defaults, qualified across every assigned host/device."""
    from sparkrun.platforms import accelerator_defaults

    result = {}
    for host, hw in host_hardware.items():
        defaults = accelerator_defaults(hw, lambda p, a: p.default_runtime_flags(runtime_name, a), overrides=overrides)
        for key, value in defaults.items():
            if key in result and result[key] != value:
                raise ValueError("Conflicting platform runtime flag %r at %s; set it explicitly or change placement" % (key, host))
            result[key] = value
    return result


#: A ``{placeholder}`` in a recipe ``command:`` template or in another
#: default's value.  Matches the name only; the surrounding-brace rules live
#: in :func:`sparkrun.utils.text.mask_non_placeholder_braces`.
_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _is_internal_config_key(key: str) -> bool:
    """True for keys excluded from the unmapped-key report regardless of runtime.

    A leading underscore marks a value sparkrun injects into the config chain
    mid-launch (``_gguf_model_path``, ``_mmproj_path``); a routed prefix
    (``-o env.KEY=VALUE``) is handled outside the config chain. A dotted path
    (``speculative_config.method``) is *not* internal: an override is judged by
    its root (:func:`_config_key_root`), since a typo'd root drops it as surely
    as an unknown whole key.
    """
    from sparkrun.core.dotted_overrides import ROUTED_PREFIXES

    return key.startswith("_") or key.startswith(ROUTED_PREFIXES)


def _config_key_root(key: str) -> str:
    """The config key *key* reaches: its root for a dotted override, else itself."""
    from sparkrun.core.dotted_overrides import dotted_root, is_dotted_override

    return dotted_root(key) if is_dotted_override(key) else key


def _referenced_placeholders(recipe: Recipe) -> set[str]:
    """Names a recipe resolves through ``{placeholder}`` substitution.

    Covers the ``command:`` template and the *values* of ``defaults`` and
    ``env`` — ``render_template`` iterates, so one default may legitimately
    exist only to be interpolated into another (``base_url:
    "http://localhost:{port}"``), which is a use even though no flag map
    lists it.
    """
    found: set[str] = set()
    sources = [recipe.command or ""]
    sources.extend(str(val) for val in recipe.defaults.values() if isinstance(val, str))
    sources.extend(str(val) for val in (recipe.env or {}).values() if isinstance(val, str))
    for text in sources:
        if "{" in text:
            found.update(_TEMPLATE_PLACEHOLDER_RE.findall(text))
    from sparkrun.core.env_templates import validate_env_template

    for template in (getattr(recipe, "env_templates", None) or {}).values():
        found.update(validate_env_template(template))
    return found


@image_distribution_operation
def _offline_preflight(
    recipe: Recipe,
    runtime: RuntimePlugin,
    host_list: list[str],
    *,
    cluster,
    launch_hardware,
    config,
    v,
    ssh_kwargs: dict,
    transfer_result,
    cache_dir: str | None,
    local_cache_dir: str | None,
    skip_model: bool,
    skip_images: bool,
    shared_model_cache: bool,
) -> None:
    """Refuse an offline launch that would have to fetch anything, before any side effect.

    Resolves what the launch would run without running anything (the image
    plan, through the builder's side-effect-free ``pull_ref``) and checks each
    image and the model against the hosts and this transfer mode's copy
    sources (:func:`sparkrun.core.offline.find_offline_gaps`). One error lists
    every gap. Distribution refuses to fetch regardless; this exists so the
    answer comes first and complete, not one transfer failure at a time.
    """
    from sparkrun.core.offline import OfflineUnavailableError, find_offline_gaps

    if recipe.builder_config and recipe.builder_config.get("rebuild"):
        raise OfflineUnavailableError([], reason="--rebuild fetches a fresh image or rebuilds it; drop --rebuild or use --online")
    images: dict[str, list[str]] = {}
    heterogeneous = False
    if not skip_images:
        from sparkrun.core.images import resolve_runtime_image_plan

        plan = resolve_runtime_image_plan(recipe, runtime, list(host_list), cluster=cluster, host_hardware=launch_hardware)
        heterogeneous = plan.heterogeneous
        builder = None
        if recipe.builder:
            from sparkrun.core.bootstrap import get_builder

            builder = get_builder(recipe.builder, v)
        for host, image in zip(host_list, plan.images_by_node, strict=True):
            ref = (builder.pull_ref(image, recipe, config) if builder is not None else image) or image
            images.setdefault(ref, []).append(host)

    model = None if skip_model else recipe.model
    revision = recipe.model_revision

    def image_present_on(image: str, hosts: list[str]) -> set[str]:
        from sparkrun.containers.distribute import _check_remote_image_identities

        groups: dict[str, list[str]] = {}
        for host in hosts:
            resolved = resolve_distributed_image(image, host, ssh_kwargs=ssh_kwargs)
            groups.setdefault(resolved, []).append(host)
        return {
            host
            for reference, targets in groups.items()
            for host in _check_remote_image_identities(
                reference,
                targets,
                ssh_user=ssh_kwargs.get("ssh_user"),
                ssh_key=ssh_kwargs.get("ssh_key"),
                ssh_options=ssh_kwargs.get("ssh_options"),
            )
        }

    def image_on_control(image: str) -> bool:
        from sparkrun.containers.registry import image_exists_locally

        return image_exists_locally(resolve_distributed_image(image, None))

    def model_present_on(hosts: list[str]) -> set[str]:
        from sparkrun.models.revision import hosts_with_snapshot

        return hosts_with_snapshot(recipe.model, revision, hosts, ssh_kwargs=ssh_kwargs, cache_dir=cache_dir)

    def model_on_control() -> bool:
        from sparkrun.models.download import is_model_cached

        return is_model_cached(recipe.model, local_cache_dir or cache_dir, revision)

    gaps = find_offline_gaps(
        images=images,
        model=model,
        model_hosts=list(host_list[:1] if shared_model_cache else host_list),
        head=host_list[0],
        transfer_mode=transfer_result.mode,
        auto_delegated=transfer_result.auto_delegated,
        heterogeneous=heterogeneous,
        image_present_on=image_present_on,
        image_on_control=image_on_control,
        model_present_on=model_present_on,
        model_on_control=model_on_control,
    )
    if gaps:
        raise OfflineUnavailableError(gaps)
    logger.log(PROGRESS, "Offline: every image and model is present or copyable within the cluster")


def _resident_digest(image: str | None, hosts: list[str], ssh_kwargs: dict) -> str | None:
    """The registry digest of *image* as resident on *hosts*, or ``None`` (best effort, offline launches)."""
    if not image:
        return None
    from sparkrun.containers.digest import DigestResolutionError, is_pinned, resolve_host_digest
    from sparkrun.utils.images import parse_image_ref

    if is_pinned(image):
        return parse_image_ref(image).digest
    try:
        return resolve_host_digest(image, list(hosts), ssh_kwargs)
    except DigestResolutionError as error:
        logger.debug("Could not record the resident digest of %s: %s", image, error)
        return None


def report_unmapped_config_keys(
    recipe: Recipe,
    runtime: RuntimePlugin,
    overrides: dict[str, Any] | None = None,
    *,
    log: bool = True,
) -> list[str]:
    """Warn about ``defaults:`` / ``-o`` keys that reach nothing.

    A structured runtime renders its serve command by iterating a flag map,
    so a key the map doesn't list is not passed through — it is *dropped*,
    with no error, no warning, and no trace in the rendered command.  The
    engine then falls back to its own default, which is exactly what a
    recipe pinning ``lm_head_dtype: bf16`` for correctness was trying to
    prevent (issue #276; ``--disable-tool-grammar`` in #221 was the same
    gap).  Nothing about the resulting deployment looks wrong.

    A key counts as reaching something when it is any of:

    * listed in :meth:`~sparkrun.runtimes.base.RuntimePlugin.known_config_keys`
      (the runtime's flag map plus whatever it consumes outside it),
    * in :data:`~sparkrun.runtimes.base.BASE_CONSUMED_CONFIG_KEYS`,
    * referenced as a ``{placeholder}`` in the recipe's ``command:``
      template — the documented escape hatch for runtime-specific keys
      (RECIPES.md), and the reason this cannot just diff against the flag
      map,
    * internal or prefix-routed (see :func:`_is_internal_config_key`).

    A dotted override (``-o speculative_config.method=…``) counts by its root;
    a dotted ``defaults:`` key is never folded, so it is reported.

    Returns the warning lines (logged too unless *log* is False — the
    ``recipe validate`` path renders them itself and would otherwise emit
    each one twice).  Empty when the runtime does
    not declare ``known_config_keys`` — silence is the safe default for a
    runtime whose consumed-key set has not been established.

    Warns rather than raises deliberately: recipes are fetched from
    registries that version independently of sparkrun, so a key this build
    doesn't know is routinely a *newer* recipe rather than a broken one,
    and hard-failing would strand a user between two published artifacts.
    The report names the launch's runtime because the same recipe key can
    be live under one runtime and dead under another.
    """
    from sparkrun.runtimes.base import BASE_CONSUMED_CONFIG_KEYS

    # This report is advisory; a failing diagnostic hook must not block launch.
    try:
        known = runtime.known_config_keys()
    except Exception:
        logger.debug("Runtime %r known_config_keys raised", getattr(runtime, "runtime_name", "?"), exc_info=True)
        return []
    if known is None:
        return []

    # Keys read only by an `overrides[].when.config` predicate are consumed:
    # a selector-only knob (e.g. `speculator`) never reaches the command.
    override_keys_of: Callable[[], set[str]] | None = getattr(recipe, "override_config_keys", None)
    override_keys = set(override_keys_of()) if callable(override_keys_of) else set()
    consumed = set(known) | BASE_CONSUMED_CONFIG_KEYS | _referenced_placeholders(recipe) | override_keys

    def _unmapped(keys, *, by_root: bool = False) -> list[str]:
        return sorted(k for k in keys if not _is_internal_config_key(k) and (_config_key_root(k) if by_root else k) not in consumed)

    # An override is reported separately from a recipe default: it was typed
    # at this invocation, so "did nothing" is a failed instruction rather
    # than an inherited defect, and the fix is the user's to make.
    # Only overrides fold dotted paths into their root; a dotted `defaults:` key
    # is looked up whole, so nothing consumes it.
    override_keys = _unmapped(overrides or {}, by_root=True)
    default_keys = _unmapped(k for k in recipe.defaults if k not in (overrides or {}))

    messages: list[str] = []
    if default_keys:
        messages.append(
            "Recipe '%s' sets defaults the '%s' runtime does not understand, so they are dropped from the serve "
            "command and the engine will use its own default instead: %s. Remove them, or reference them from the "
            "recipe's 'command:' template if this build of sparkrun predates the engine flag."
            % (recipe.name, runtime.runtime_name, ", ".join(default_keys))
        )
    if override_keys:
        messages.append(
            "Override(s) %s have no effect: the '%s' runtime does not understand %s, so nothing is added to the "
            "serve command."
            % (", ".join("-o %s" % k for k in override_keys), runtime.runtime_name, "them" if len(override_keys) > 1 else "it")
        )

    if log:
        for message in messages:
            logger.warning(message)
    return messages


def selector_only_config_keys(recipe: Recipe, runtime: RuntimePlugin) -> set[str]:
    """Defaults that exist only to feed an ``overrides[].when.config`` predicate.

    Once the overrides are baked in (a realized export), nothing reads these,
    and :func:`report_unmapped_config_keys` would report them as dropped. Empty
    when the runtime does not declare ``known_config_keys``, for the same
    reason that report stays silent then.
    """
    from sparkrun.runtimes.base import BASE_CONSUMED_CONFIG_KEYS

    try:
        known = runtime.known_config_keys()
    except Exception:
        logger.debug("Runtime %r known_config_keys raised", getattr(runtime, "runtime_name", "?"), exc_info=True)
        return set()
    if known is None:
        return set()
    consumed = set(known) | BASE_CONSUMED_CONFIG_KEYS | _referenced_placeholders(recipe)
    return {k for k in recipe.override_config_keys() if k not in consumed and not _is_internal_config_key(k)}


def resolve_platform_env_by_host(
    runtime: RuntimePlugin,
    hardware_by_host: Mapping[str, HostHardware | None],
    declared_env: Mapping[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    """Return each host's platform container-env defaults for *runtime*.

    Resolves the platform of every assigned device and asks it for
    :meth:`~sparkrun.platforms.base.HardwarePlatformPlugin.default_env`, passing
    both the runtime's name and its family (``get_family()``) so a platform can
    target one variant or a whole family (``"vllm"``).

    Keys present in *declared_env* (cluster ``env`` plus recipe ``env``) are
    omitted: a user can override a platform default with any value, including
    an empty one. The result is the lowest tier of
    :func:`~sparkrun.core.launch_env.compose_launch_env`. Shared by the launch
    and ``api.materialize``. Policy hook errors and conflicting device defaults
    are surfaced.
    """
    from sparkrun.platforms import accelerator_defaults

    family = getattr(runtime, "get_family", lambda: None)()

    def _env(hw) -> dict[str, str]:
        if hw is None:
            return {}
        env = accelerator_defaults(
            hw, lambda p, a: p.default_env(runtime.runtime_name, a, runtime_family=family), overrides=declared_env or {}
        )
        return {str(k): str(value) for k, value in env.items()}

    return {host: _env(hw) for host, hw in hardware_by_host.items()}


def resolve_per_host_backends(
    host_list, cluster=None, *, host_hardware=None, placement=None, require_collectives=True
) -> dict[str, "BackendBundle"]:
    """Resolve every selected target; required groups never fall back to NCCL."""
    from sparkrun.core.backend_select import NoMatchingBackendError, BackendBundle, select_backends, validate_collective_backends
    from sparkrun.core.hardware import resolve_host_hardware
    from sparkrun.orchestration.collectives.base import NoCollectiveBackend
    from sparkrun.orchestration.executor import accelerator_vendor_for

    hardware = host_hardware if host_hardware is not None else resolve_host_hardware(host_list, cluster, placement)
    backends = {}
    for host in host_list:
        hw = hardware[host]
        try:
            bundle = select_backends(hw)
            if not require_collectives:
                bundle.collective.env_for_host({}, topology=None)
        except (NoMatchingBackendError, NotImplementedError):
            if require_collectives:
                raise
            vendor = accelerator_vendor_for(hw) or "none"
            bundle = BackendBundle(vendor, NoCollectiveBackend(vendor))
        backends[host] = bundle
    if require_collectives:
        validate_collective_backends(backends)
    return backends


@image_distribution_operation
@model_distribution_operation
def launch_inference(
    *,
    recipe: Recipe,
    runtime: RuntimePlugin,
    host_list: list[str],
    overrides: dict[str, Any],
    config: SparkrunConfig | None = None,
    v=None,
    is_solo: bool = False,
    cache_dir: str | None = None,
    local_cache_dir: str | None = None,
    transfer_mode: str | None = None,
    transfer_interface: str | None = None,
    # Model-distribution preferences.  ``None`` → derive from the resolved
    # ``cluster`` def; an explicit bool overrides (used by the benchmark path
    # which launches with explicit hosts and loses the named cluster).
    preserve_model_perms: bool | None = None,
    skip_model_fan_out: bool | None = None,
    recipe_ref: str | None = None,
    registry_mgr: RegistryManager | None = None,
    auto_port: bool = False,
    sync_tuning: bool = True,
    dry_run: bool = False,
    detached: bool = True,
    follow: bool = True,
    # Runtime-specific kwargs forwarded to runtime.run()
    ray_port: int | None = None,
    dashboard_port: int | None = None,
    dashboard: bool | None = None,
    init_port: int | None = None,
    topology: str | None = None,
    cluster_id_override: str | None = None,
    # Executor config (dict for config chain layering)
    executor_config: dict | None = None,
    extra_docker_opts: list[str] | None = None,
    # note: transition to rootless by default
    rootless: bool = True,
    auto_user: bool = True,
    progress: LaunchProgress | None = None,
    # Phase X threading: named cluster definition (carries per-host hardware
    # metadata).  When None, the runtime falls back to the legacy
    # host-list-only path (1 GPU / host, no per-host hardware lookups).
    cluster=None,
    # Precomputed placement from ``sparkrun.api.run`` (single source of
    # truth for "what runs where").  When provided, the runtime layer
    # uses it verbatim; when ``None``, the runtime recomputes locally
    # for back-compat with callers that haven't been threaded yet.
    placement=None,
    # Explicit authorization for recipe hooks (pre_exec / mods here,
    # post_exec / post_commands in post_launch_lifecycle) and host-path
    # overrides; folded into the verdict by resolve_recipe_trust().
    trust: bool = False,
    # The caller's already-decided trust verdict (``sparkrun.api.run`` resolves
    # it once, with its own context).  ``None`` resolves it here.  Carried on
    # the LaunchResult so the post-launch hooks reuse the same decision.
    recipe_trusted: bool | None = None,
    # Called once, immediately before the runtime starts containers — after
    # every step that can fail cheaply (distribution, model download, tuning)
    # has succeeded.  ``sparkrun.api.run`` uses it to evict the deployments
    # this launch supersedes, so an interrupted or failed launch cannot tear
    # down a running workload it never got close to replacing.  Not called on
    # ``dry_run``.
    before_start: "Callable[[], None] | None" = None,
    # Highest-precedence layer of the runtime-cache settings chain (the CLI's
    # --runtime-cache / --no-runtime-cache lands here as ``{"enabled": bool}``).
    # ``None`` means "nothing was asked for" and defers to recipe / cluster /
    # config / runtime defaults.
    runtime_cache_override: dict | None = None,
    # Span collector for launch-stage timing.  ``None`` creates one, so every
    # caller of this function gets timings without wiring anything; pass one
    # to widen the window beyond this call (e.g. to include planning) or to
    # share a timeline across several launches.
    timeline: "Timeline | None" = None,
    # Provenance persisted into job metadata.  ``recipe_fingerprint`` must be
    # derived *before* this call when the caller needs to match on it later:
    # folding resolve_platform_runtime_flags() into recipe.defaults below, so
    # a digest taken after that point is host-dependent and no caller can
    # reproduce it.  ``owner`` tags the component that created the job.
    recipe_fingerprint: str | None = None,
    owner: str | None = None,
    # The caller's own executor layer (``-o entrypoint=''``, ``--executor``),
    # recorded in job metadata so an export of the job reproduces it.  Not
    # read for resolution: ``executor_config`` above carries it, merged with
    # connection settings the export must not freeze.
    executor_overrides: dict | None = None,
    # Optional recipe-local execution strategy.  The shared launcher still
    # owns asset preparation and the before_start replacement barrier; only
    # final activation is delegated.
    execution_context: "ExecutionContext | None" = None,
    execution_strategy: "RecipeExecutionStrategy | None" = None,
    prepared_execution: "PreparedExecution | None" = None,
    hardware_observations: "Mapping[str, HostHardware] | None" = None,
    # api.plan's assessment of the same cluster + placement. With
    # ``hardware_reported`` (the caller already showed it) only hosts a
    # strategy observed beyond it are logged here; the checks still re-run,
    # since they are pure and the refusal must hold for every caller.
    hardware_assessment: "HardwareAssessment | None" = None,
    hardware_reported: bool = False,
    sctx: SparkrunContext | None = None,
    # Offline (sparkrun.core.offline): no internet egress. A preflight at the
    # end of phase 1 proves every image and model is present or copyable
    # before anything runs, and distribution refuses to fetch.
    offline: bool = False,
) -> LaunchResult:
    """Launch an inference workload.

    This is the shared pipeline used by ``run``, ``benchmark``, and
    ``proxy load``.  It handles:

    1. Job metadata persistence
    2. Builder phase (if recipe defines a builder)
    3. Runtime preparation
    4. Resource distribution (container image + model)
    5. Tuning config sync and distribution
    6. GGUF model resolution
    7. Serve command generation
    8. Page cache clear
    9. ``runtime.run()``

    Args:
        recipe: Loaded and validated recipe.
        runtime: Resolved runtime plugin.
        host_list: Resolved and trimmed host list.
        overrides: Merged overrides dict (from recipe_override_options + extras).
        config: SparkrunConfig instance; required unless sctx supplies one.
        v: SAF Variables instance (optional, uses singleton if None).
        is_solo: Whether to launch in solo mode.
        cache_dir: Remote/cluster cache dir (None = resolve from config).
        local_cache_dir: Control-machine cache dir for downloads (None = same as cache_dir).
        transfer_mode: Resource transfer mode override (None = "auto").
        transfer_interface: Network interface for transfers (cx7 or mgmt; None = cx7 default).
        recipe_ref: Simplified recipe reference for display (e.g. @spark-arena/UUID).
        registry_mgr: Optional registry manager for mods and registry tuning sync.
            Resolved from *sctx* or *config* when omitted; both are skipped only
            when neither can supply one.
        auto_port: If True, auto-increment port when the desired port is in use.
        sync_tuning: Whether to sync tuning configs from registries.
        dry_run: Show what would be done without executing.
        detached: Run containers in detached mode.
        follow: whether to follow logs
        ray_port: Ray GCS port (forwarded to runtime.run).
        dashboard_port: Ray dashboard port (forwarded to runtime.run).
        dashboard: Tri-state Ray dashboard toggle, forwarded verbatim to
            runtime.run. ``True``/``False`` force it; ``None`` lets the Ray
            runtime resolve it against ``recipe.runtime_config.dashboard``
            (defaulting on).
        init_port: Distributed init port (forwarded to runtime.run).
        executor_config: Executor config
        rootless: Run containers in rootless mode (applies defaults to executor_config)
        auto_user: Automatically set user and group IDs to match host. (applies defaults to executor_config)


    Returns:
        LaunchResult with the outcome and all resolved context.
    """
    from sparkrun.core.installed_plugins import require_integrations
    from sparkrun.core.version import require_recipe_version

    require_recipe_version(recipe)
    require_integrations()

    from sparkrun.orchestration.job_metadata import derive_cluster_id, save_job_metadata
    from sparkrun.orchestration.primitives import build_ssh_kwargs

    # Resolve config, v, and progress from sctx when provided
    if sctx is not None:
        if config is None:
            config = sctx.config
        if v is None:
            v = sctx.variables
        if progress is None:
            progress = sctx.progress
    if config is None:
        raise ValueError("launch_inference requires config or sctx")
    # The runtime is a process-wide SAF singleton; this launch binds its
    # executor on its own copy (see RuntimePlugin.executor).
    runtime = copy.copy(runtime)
    p = progress  # short alias
    if execution_strategy is not None:
        from sparkrun.core.execution import validate_strategy_environment

        validate_strategy_environment(recipe, execution_strategy)
    elif getattr(recipe, "env_templates", None) and runtime.is_delegating_runtime():
        raise ValueError(
            "templated env requires the standard launch pipeline; external-script runtimes "
            "do not provide its prepared asset/mount context (this does not restrict --transfer-mode delegated)"
        )
    validate_readiness_policy(config=config, recipe=recipe, runtime=runtime)

    # Resolve the span collector and attach it to the progress tracker, whose
    # phase/step brackets are already exactly where the timings belong.
    if timeline is None:
        timeline = (sctx.timing if sctx is not None else None) or (p.timeline if p is not None else None) or Timeline()
    launch_span = timeline.begin(
        "launch",
        recipe=getattr(recipe, "qualified_name", None) or getattr(recipe, "name", ""),
        runtime=runtime.runtime_name,
        hosts=len(host_list),
        dry_run=dry_run,
    )
    if p is not None:
        p.timeline = timeline
        p.set_root_span(launch_span)

    if (execution_strategy is None) != (prepared_execution is None):
        raise ValueError("execution_strategy and prepared_execution must be provided together")
    if execution_strategy is not None and execution_context is None:
        raise ValueError("execution_context is required with an execution strategy")
    # api.run overlays observations before setting up replacement. Direct
    # launcher callers need the same policy-preserving view; reapplying this
    # pure overlay performs no probe and leaves placement/identity intact.
    if prepared_execution is not None and prepared_execution.host_hardware:
        from sparkrun.core.hardware_observations import apply_hardware_observations

        if execution_context is None:
            raise ValueError("hardware observations require an execution context")
        cluster = apply_hardware_observations(
            cluster or execution_context.plan.cluster, prepared_execution.host_hardware, host_list, placement
        )
        sctx = (sctx or execution_context.sctx).for_cluster(cluster)
        config = sctx.config
        execution_context = replace(execution_context, plan=replace(execution_context.plan, cluster=cluster), sctx=sctx)
    asset_policy = prepared_execution.assets if prepared_execution is not None else None

    from sparkrun.orchestration.distribution import resolve_auto_transfer_mode

    # -- Phase 1: Prepare --
    if p:
        p.phase(1)

    # One trust verdict per launch, shared by pre_exec / mods (here) and
    # post_exec / post_commands (post_launch_lifecycle, via the LaunchResult).
    if recipe_trusted is None:
        recipe_trusted = resolve_recipe_trust(recipe, trust, sctx=sctx)
    recipe_trusted = bool(recipe_trusted)

    # Security: host-path overrides let a recipe grant the container access to
    # arbitrary host paths.  Untrusted (registry/URL-sourced) recipes must not
    # be able to do this — fail closed before any of them is applied.
    _enforce_recipe_mount_trust(recipe, recipe_trusted)

    # Untrusted hooks are decided *now*, before any side effect and above all
    # before ``before_start`` evicts the deployment this launch replaces: a
    # confirmation declined after eviction would leave neither running.
    # ``api.run`` refuses before reaching here; this covers direct callers.
    if not recipe_trusted and not dry_run:
        untrusted_hooks = recipe_hook_commands(recipe)
        if untrusted_hooks:
            from sparkrun.orchestration.hooks import _confirm_hook_execution

            for kind, commands in untrusted_hooks.items():
                _confirm_hook_execution(kind, commands, False)
            recipe_trusted = True

    # Internal recipe escape hatch: ``cluster_config`` launch overrides
    # (undocumented).  Applied at this single launch choke point so both the
    # CLI and ``api.run`` honour them.  Recipe-level values take precedence
    # over cluster/global config.  See :class:`sparkrun.core.recipe.LaunchOverrides`.
    from sparkrun.core.recipe import is_local_model_path

    _cluster_config = recipe.cluster_config
    _resolved_model_path: str | None = None
    if _cluster_config is not None:
        if _cluster_config.remote_cache_dir:
            cache_dir = _cluster_config.remote_cache_dir
        if _cluster_config.local_cache_dir:
            local_cache_dir = _cluster_config.local_cache_dir
        if _cluster_config.resolved_model_path:
            _resolved_model_path = _cluster_config.resolved_model_path
            # ``launch_inference`` is the shared run/benchmark/proxy pipeline and
            # the caller may reuse the same recipe/overrides across launches, so
            # repoint the serve argument on shallow copies rather than mutating
            # the caller's objects in place.
            recipe = copy.copy(recipe)
            overrides = dict(overrides)
            # Preserve a clean served-model name (default to the original repo
            # id) before repointing the serve argument at the on-disk weights.
            if recipe.model and "served_model_name" not in overrides and "served_model_name" not in (recipe.defaults or {}):
                overrides["served_model_name"] = recipe.model
            # Every runtime reads ``recipe.model`` for the serve argument, so
            # repoint it at the pre-placed weights.  Download + distribution are
            # skipped below; the path is identity-mounted into the container.
            recipe.model = _resolved_model_path
            logger.info(
                "cluster_config.resolved_model_path set; serving on-disk weights at %s (skipping model download/distribution)",
                _resolved_model_path,
            )

    # User-facing sugar for the same behaviour: an absolute path in ``model:``
    # is pre-placed on-disk weights.  ``recipe.model`` already *is* the path
    # (no repoint needed) and ``resolved_model_volume`` picks up the identity
    # mount from it; here we only need to skip download/distribution and give
    # the served model a clean name (the directory basename, not the full path).
    if not _resolved_model_path and is_local_model_path(recipe.model):
        _resolved_model_path = recipe.model
        overrides = dict(overrides)
        if "served_model_name" not in overrides and "served_model_name" not in (recipe.defaults or {}):
            overrides["served_model_name"] = os.path.basename(recipe.model.rstrip("/")) or recipe.model
        logger.info(
            "model is an absolute path; serving on-disk weights at %s (skipping model download/distribution)",
            recipe.model,
        )
    _skip_model_distribution = bool(_resolved_model_path)

    ssh_kwargs = build_ssh_kwargs(config)

    effective_local_cache = local_cache_dir or str(config.hf_cache_dir)
    effective_cache_dir = resolve_effective_cache_dir(
        cache_dir,
        host_list,
        ssh_kwargs,
        config,
        dry_run=dry_run,
    )
    # Management interface pinned by the cluster, threaded into every host
    # probe this launch performs (see ClusterDefinition.mgmt_interface).
    # ``None`` for host-list-only launches, which detect per host.
    mgmt_interface = cluster.mgmt_interface if cluster is not None else None

    # Collective backends per host, resolved before the comm env is derived
    # from this launch's observations: a comm env built without them falls
    # back to the NCCL generator, and once it is "pre-detected" no later step
    # applies the backends -- a non-NVIDIA host would get NCCL settings.
    from sparkrun.core.hardware import resolve_host_hardware
    from sparkrun.core.parallelism import extract_parallelism

    config_chain = recipe.build_config_chain(overrides)
    launch_hardware = resolve_host_hardware(host_list, cluster, placement)
    parallelism = extract_parallelism(config_chain)
    backends = resolve_per_host_backends(
        host_list,
        host_hardware=launch_hardware,
        require_collectives=not is_solo or parallelism.world_size() > 1,
    )

    launch_observations = dict(hardware_observations or {})
    if prepared_execution is not None:
        launch_observations.update(prepared_execution.host_hardware)
    observed_ib = None
    if launch_observations:
        from sparkrun.orchestration.infiniband import ib_detection_from_observations

        observations = {host: hw.ib_info for host, hw in launch_observations.items() if hw.ib_info is not None}
        if set(observations) == set(host_list):
            observed_ib = ib_detection_from_observations(host_list, observations, topology=topology, backends=backends)
    transfer_result = resolve_auto_transfer_mode(
        transfer_mode or "auto",
        host_list,
        ssh_kwargs=ssh_kwargs,
        dry_run=dry_run,
        topology=topology,
        mgmt_interface=mgmt_interface,
        **({"observed_ib": observed_ib} if observed_ib is not None else {}),
    )
    effective_transfer_mode = transfer_result.mode

    # Derive the deterministic cluster_id from recipe + (trimmed) hosts.
    #
    # This MUST precede port resolution below.  ``generate_intent_id`` hashes
    # the port, and the ``auto_port`` probe rewrites ``overrides["port"]`` in
    # place — so deriving afterwards would make the workload's *identity*
    # depend on whichever port happened to be free at launch.  Every lookup
    # path (``stop`` / ``logs`` / ``--ensure`` / proxy discovery) derives from
    # the recipe's *requested* port, so the identity must too, or none of them
    # can find the running job.  The identity is declarative (what was asked
    # for); the *actual* bound port is factual and travels in job metadata.
    cluster_id = cluster_id_override or derive_cluster_id(recipe, host_list, overrides=overrides)
    if not dry_run:
        from sparkrun.models.usage import begin_workload

        begin_workload(cluster_id, ssh_kwargs)

    # -- Port resolution --
    from sparkrun.utils.data import integer_setting

    desired_port = integer_setting(config_chain.get("port") or 8000, key="port")
    if auto_port:
        from sparkrun.orchestration.primitives import find_available_port

        head_host = host_list[0]
        serve_port = find_available_port(
            head_host,
            desired_port,
            ssh_kwargs=ssh_kwargs,
            dry_run=dry_run,
        )
        overrides["port"] = serve_port
    else:
        serve_port = desired_port

    from sparkrun.orchestration.executor import resolve_executor

    host_executors = {
        host: resolve_executor(
            recipe=recipe,
            cluster=cluster,
            runtime=runtime,
            config=config,
            cli_overrides=executor_config if isinstance(executor_config, dict) else None,
            rootless=rootless,
            auto_user=auto_user,
            host_hardware=hw,
            v=v,
        )
        for host, hw in launch_hardware.items()
    }
    executor = host_executors[host_list[0]]
    executor.bind_host_executors(host_executors)
    runtime.executor = executor
    if not dry_run:
        from sparkrun.models.usage import set_workload_executor

        # One name for every host, or none: a mixed launch keeps the
        # conservative unrecorded-executor treatment in reconcile.
        names = {getattr(ex, "executor_name", None) for ex in host_executors.values()}
        set_workload_executor(names.pop() if len(names) == 1 else None)

    # Preflight: verify the host paths this launch will bind actually exist on
    # the substrate where the workload runs — pre-placed weights (whose
    # presence is what licenses skipping download + distribution) and the
    # executor's own bind-mount sources from ``executor_config.volumes``.
    # Probed through the launch's own per-host executors, so ``--executor`` and
    # CLI ``executor_config`` volumes are what gets checked (host → SSH
    # ``test -e``; provider executors probe their own volumes). Runs before
    # any side effect (builder, distribution, eviction). Best-effort: skipped
    # on dry-run, and an unreachable host never blocks.
    if not dry_run:
        _verify_mount_sources(
            recipe,
            host_list,
            ssh_kwargs,
            runtime=runtime,
            cluster=cluster,
            config=config,
            overrides=overrides,
            host_executors=host_executors,
        )

    # Global serve flags must agree across assigned devices. Explicit runtime
    # settings win over the platform tier and resolve conflicting defaults.
    from sparkrun.core.hardware_assessment import assess_launch_hardware
    from sparkrun.runtimes.compatibility import IncompatibleHardwareError

    assessment = assess_launch_hardware(runtime, host_list, cluster, placement, launch_observations)
    if hardware_assessment is not None and hardware_reported:
        # The caller showed the plan's assessment. Strategy preparation may
        # have observed hosts the plan did not; report only those.
        for host, line in assessment.evidence.items():
            if host not in hardware_assessment.evidence:
                logger.log(PROGRESS, "Host %s hardware: %s", host, line)
    else:
        for host, line in assessment.evidence.items():
            logger.log(PROGRESS, "Host %s hardware: %s", host, line)
        for warning in [*assessment.warnings, *assessment.assumed_warnings()]:
            logger.warning("%s", warning)
    if assessment.errors:
        raise IncompatibleHardwareError(runtime.runtime_name, list(assessment.errors))
    recipe.defaults.update(resolve_platform_runtime_flags(runtime.runtime_name, launch_hardware, config_chain))
    report_unmapped_config_keys(recipe, runtime, overrides)

    # Per-machine images (``containers:``) are gated *before* any side effect —
    # the guards must fire before the builder runs, the image is pulled, or the
    # model is synced.  The plan itself is resolved after the builder phase,
    # since a builder may rewrite the fallback image ref.
    #
    # The check reads ``containers`` with getattr, not attribute access: this
    # path is reached with objects that only duck-type as recipes (see
    # extract_served_model_name_from_command for the same accommodation), and a
    # launch must not die on a missing optional field.
    from sparkrun.core.image_preparation import validate_image_configuration

    if executor.needs_image and (asset_policy is None or asset_policy.images_by_node is None):
        validate_image_configuration(
            recipe,
            runtime,
            v=v,
            run_builder=asset_policy is None or asset_policy.run_builder,
            transform_check=builder_transforms_image,
        )

    # Resolve recipe.mods to pre_exec entries (builder-agnostic).
    # Part of preparation — surfaces resolution failures before any
    # builder/distribution work, and keeps the builder ignorant of mods.
    # Resolved once, for both consumers: mods here and the registry tuning sync
    # in phase 4.  It used to be resolved only inside this mods block, and
    # api.run passes none, so a registry recipe without mods silently ran with
    # untuned kernels since 0.3.0 (issue #351).  Building one does no I/O.
    if registry_mgr is None:
        if sctx is not None:
            registry_mgr = sctx.registry_manager
        elif config is not None:
            registry_mgr = config.get_registry_manager()

    if recipe.mods:
        if registry_mgr is not None:
            from sparkrun.core.mods import resolve_and_inject_mods

            resolve_and_inject_mods(
                recipe,
                registry_mgr,
                config=config,
                transfer_mode=effective_transfer_mode,
                head=host_list[0] if host_list else None,
                ssh_kwargs=ssh_kwargs,
                dry_run=dry_run,
            )
        else:
            logger.warning("Cannot resolve recipe.mods: no RegistryManager available")

    # What phase 3 will move, decided once so the offline preflight checks
    # exactly the set distribution would transfer.
    #
    # Cluster-level model-distribution preferences (shared/NFS caches).
    # Explicit kwargs win (used by the benchmark path, which launches with
    # explicit hosts and so loses the named cluster identity); otherwise
    # fall back to the resolved cluster's prefs.  Anonymous/explicit-hosts
    # clusters carry the safe defaults (preserve_perms=True,
    # skip_fan_out=False).
    from sparkrun.core.cluster_manager import ModelDistributionPrefs

    _dist_model = getattr(getattr(cluster, "distribution", None), "model", None)
    _model_prefs = ModelDistributionPrefs(
        preserve_perms=(preserve_model_perms if preserve_model_perms is not None else getattr(_dist_model, "preserve_perms", True)),
        skip_fan_out=(skip_model_fan_out if skip_model_fan_out is not None else getattr(_dist_model, "skip_fan_out", False)),
    )
    # Skip model download + distribution when the cluster disables it
    # (``distribution.model.enabled: false``) or a recipe points at
    # pre-placed weights (``cluster_config.resolved_model_path``).
    _skip_model = (
        _skip_model_distribution
        or not getattr(_dist_model, "enabled", True)
        or (asset_policy is not None and not asset_policy.prepare_model)
    )
    _skip_container = not executor.needs_image or (asset_policy is not None and not asset_policy.distribute_images)

    if offline and not dry_run:
        _offline_preflight(
            recipe,
            runtime,
            host_list,
            cluster=cluster,
            launch_hardware=launch_hardware,
            config=config,
            v=v,
            ssh_kwargs=ssh_kwargs,
            transfer_result=transfer_result,
            # Host-side checks read the *targets'* cache (probed from the
            # head), never the control machine's; the control-side check
            # reads the same local cache distribution would copy from.
            cache_dir=effective_cache_dir,
            local_cache_dir=effective_local_cache,
            skip_model=_skip_model,
            skip_images=_skip_container,
            shared_model_cache=_model_prefs.skip_fan_out,
        )

    if p:
        p.phase_end()

    # -- Phase 2: shared image preparation / optional builder --
    #
    # The builder call and the per-node image plan are one step because the
    # plan's fallback is the builder's *output*: a builder that rewrites the
    # image ref must be reflected before `containers:` is resolved against it.
    # `prepare_images` owns both, so an integration that stages images without
    # launching resolves them identically instead of reimplementing the order.
    _run_builder = asset_policy is None or asset_policy.run_builder
    if recipe.builder and _run_builder:
        if p:
            p.phase(2)
    else:
        if p:
            p.phase_skip(2, "execution strategy" if recipe.builder else "no builder")

    from sparkrun.core.image_preparation import prepare_images

    prepared_images = prepare_images(
        recipe,
        runtime,
        host_list,
        config=config,
        v=v,
        cluster=cluster,
        dry_run=dry_run,
        transfer_mode=effective_transfer_mode,
        ssh_kwargs=ssh_kwargs,
        run_builder=_run_builder,
        needs_image=executor.needs_image,
        host_hardware=launch_hardware,
        images_by_node=(asset_policy.images_by_node if asset_policy is not None else None),
        # Already gated above, before the builder could run.
        validate=False,
        builder_context={"offline": True} if offline else None,
    )
    builder = prepared_images.builder
    image_plan = prepared_images.image_plan
    # Container-less executors ignore the runtime's image argument.
    container_image = prepared_images.head_image or ""
    if recipe.builder and _run_builder and p:
        p.phase_end()

    # How this launch reaches its hosts, recorded with every metadata write
    # below so ``stop`` / ``logs`` addressed by cluster_id can connect the same
    # way (issue #277).  ``config.ssh_user`` is what the SSH layer will use for
    # this launch — ``api.run`` has already folded the cluster's user into it —
    # and stays ``None`` when nothing configured one, which is the signal not
    # to record it.
    job_cluster_name = getattr(cluster, "name", "") or ""
    job_ssh_user = getattr(config, "ssh_user", None)

    # Pre-launch preparation (post-container builds)
    if asset_policy is None or asset_policy.prepare_runtime:
        runtime.prepare(
            recipe,
            host_list,
            config=config,
            dry_run=dry_run,
            transfer_mode=effective_transfer_mode,
            overrides=overrides,
        )

    # -- Phase 3: Distribution --
    comm_env = None
    ib_ip_map: dict[str, str] = {}
    mgmt_ip_map: dict[str, str] = {}
    ib_iface_map: dict[str, str] = {}
    if not runtime.is_delegating_runtime():
        if p:
            p.phase(3)
        from sparkrun.orchestration.distribution import distribute_from_config

        # Preflight: does this image actually run the command sparkrun appends?
        # Runs from the distribution hook — i.e. once the image is resident on
        # every target but *before* the model sync — because that is the only
        # point where the image can be probed on the substrate and the launch
        # has not yet paid for the long, routinely-interrupted transfer.
        # Skipped on dry-run (no SSH) and for container-less executors.
        def _probe_image_entrypoint() -> None:
            if _skip_container:
                return
            # Bind before probing: every executor carries its own host's Docker
            # ID, while the recipe/image plan retains the requested registry pin.
            bound_images = {}
            for image_host, requested in zip(host_list, prepared_images.images_by_node, strict=True):
                resolved = resolve_distributed_image(requested, image_host, ssh_kwargs=ssh_kwargs, dry_run=dry_run)
                bound_images[image_host, requested] = resolved
                if resolved != requested:
                    host_executors[image_host].bind_image_references({requested: resolved})
            if dry_run or (asset_policy is not None and not asset_policy.probe_images):
                return

            def _probe(img: str, hs: list[str]) -> None:
                for probe_host in hs:
                    _verify_image_command_passthrough(
                        recipe,
                        bound_images.get((probe_host, img), img),
                        [probe_host],
                        ssh_kwargs,
                        runtime=runtime,
                        cluster=cluster,
                        config=config,
                        executor_config=executor_config,
                        rootless=rootless,
                        auto_user=auto_user,
                        host_hardware=launch_hardware[probe_host],
                        v=v,
                        executor=host_executors[probe_host],
                    )

            # One probe per *distinct* image.  The single-image shortcut used to
            # be the whole story — the verdict is a property of the image, and
            # distribution had established every host carried the same one.  With
            # per-machine images that premise is gone, so each image is probed on
            # a host that actually runs it.
            groups: dict[str, list[str]] = {}
            # strict=False: the ENTRYPOINT probe is fail-open by contract, so a
            # skew must cost at most an unprobed host — never a raised launch.
            for _host, _img in zip(host_list, prepared_images.images_by_node, strict=False):
                groups.setdefault(_img, []).append(_host)

            if len(groups) <= 1:
                _probe(container_image, host_list)
                return

            from concurrent.futures import ThreadPoolExecutor as _TPE, as_completed as _as_completed

            errors: list[Exception] = []
            with _TPE(max_workers=min(len(groups), 8)) as pool:
                futures = [pool.submit(_probe, img, hs) for img, hs in groups.items()]
                for future in _as_completed(futures):
                    try:
                        future.result()
                    except Exception as e:  # RecipeError from a confirmed bad image
                        errors.append(e)
            if errors:
                raise errors[0]

        comm_env, ib_ip_map, mgmt_ip_map, ib_iface_map = distribute_from_config(
            recipe,
            container_image,
            host_list,
            effective_cache_dir,
            config,
            dry_run,
            recipe_name=recipe.name,
            transfer_mode=effective_transfer_mode,
            transfer_interface=transfer_interface,
            local_cache_dir=effective_local_cache,
            pre_ib=transfer_result,
            topology=topology,
            mgmt_interface=mgmt_interface,
            prefs=_model_prefs,
            skip_model=_skip_model,
            skip_container=_skip_container,
            container_distribution=prepared_images.container_distribution,
            after_container_sync=_probe_image_entrypoint,
            timeline=timeline,
            job_cluster_id=cluster_id,
            cluster_name=getattr(cluster, "name", "") or "",
            offline=offline,
        )
        if p:
            p.phase_end()
    else:
        if p:
            p.phase_skip(3, "delegating runtime")

    # Distribution yields no comm env when it had nothing to distribute (a solo
    # launch on this machine) or was skipped (delegating runtime).  The
    # observations already describe these hosts, so hand them on rather than
    # letting the runtime run IB detection a second time.  Address maps
    # distribution did return win: they carry its reachability decisions.
    if comm_env is None and observed_ib is not None:
        comm_env = observed_ib.comm_env
        ib_ip_map = ib_ip_map or dict(observed_ib.ib_ip_map)
        mgmt_ip_map = mgmt_ip_map or dict(observed_ib.mgmt_ip_map)
        ib_iface_map = ib_iface_map or dict(observed_ib.ib_iface_map)

    # -- Phase 4: Tuning --
    _strategy_tuning = asset_policy is None or asset_policy.sync_tuning
    _needs_tuning = _strategy_tuning and ((sync_tuning and not dry_run) or not runtime.is_delegating_runtime())
    if _needs_tuning:
        if p:
            p.phase(4)
    else:
        if p:
            p.phase_skip(4, "disabled")

    if _strategy_tuning:
        from sparkrun.core.asset_preparation import prepare_tuning

        prepare_tuning(
            recipe,
            runtime,
            host_list,
            cluster=cluster,
            registry_mgr=registry_mgr,
            sync_tuning=sync_tuning,
            dry_run=dry_run,
            transfer_mode=effective_transfer_mode,
            ssh_kwargs=ssh_kwargs,
        )

    if _needs_tuning and p:
        p.phase_end()

    # GGUF model resolution
    from sparkrun.models.download import is_gguf_model, resolve_gguf_container_path
    from sparkrun.core.model_distribution import prepared_model
    from sparkrun.models.runtime import bind_runtime_models, validate_runtime_command
    from sparkrun.orchestration.primitives import build_volumes, resolved_model_volume

    _preflight_local_model = _resolved_model_path if asset_policy is None or asset_policy.prepare_model else None
    _local_model_format = "opaque"
    if _preflight_local_model and not dry_run:
        _local_model_format = "hf" if runtime.get_family() in {"vllm", "sglang", "atlas", "modular-max"} else "opaque"
        from sparkrun.core.model_distribution import validation_policy
        from sparkrun.models.preparation import validate_preplaced

        policy = validation_policy(config)
        validate_preplaced(
            recipe.model,
            host_list,
            model_path=_preflight_local_model,
            ssh_kwargs=ssh_kwargs,
            checksums=policy == "checksum",
            model_format=_local_model_format,
        )

    if prepared_model(recipe.model, host_list[0]) is not None:
        bind_runtime_models(
            recipe,
            overrides,
            runtime,
            host_list,
            host_executors,
            build_volumes(effective_cache_dir, extra={**runtime.get_extra_volumes(), **resolved_model_volume(recipe)}),
        )

    if is_gguf_model(recipe.model) and not dry_run and not _resolved_model_path and prepared_model(recipe.model, host_list[0]) is None:
        gguf_container_path = resolve_gguf_container_path(
            recipe.model,
            effective_cache_dir,
        )
        if gguf_container_path:
            overrides["_gguf_model_path"] = gguf_container_path
            overrides["model"] = gguf_container_path
            logger.info("GGUF model pre-synced, container path: %s", gguf_container_path)

        # Runtime-specific companions of the resident GGUF (llama.cpp's mmproj).
        overrides.update(runtime.presynced_gguf_overrides(recipe, effective_cache_dir))

    # Generate serve command
    serve_command = runtime.generate_command(
        recipe=recipe,
        overrides=overrides,
        is_cluster=not is_solo,
        num_nodes=len(host_list),
        head_ip=None,  # determined during launch
    )
    if not isinstance(serve_command, str) or not serve_command.strip():
        raise ValueError("Runtime %r must generate a non-empty serve command" % runtime.runtime_name)
    validate_runtime_command(recipe, overrides, runtime, serve_command)

    # Best-effort page cache clear
    if not runtime.is_delegating_runtime() and (asset_policy is None or asset_policy.clear_page_cache):
        from sparkrun.orchestration.primitives import try_clear_page_cache

        try_clear_page_cache(host_list, ssh_kwargs=ssh_kwargs, dry_run=dry_run)

    # -- Phase 5: Launch runtime --
    if p:
        from sparkrun.utils.cli_formatters import RUNTIME_DISPLAY

        _rt_display = RUNTIME_DISPLAY.get(runtime.runtime_name, runtime.runtime_name)
        p.phase(5, "Launching %s runtime" % _rt_display)

    # Direct launcher callers need the same recoverable destination as api.plan.
    # Resolve implicit users before submission and retain the chosen principal
    # in both runtime transport and metadata; never mutate the caller's config.
    from sparkrun.core._executor_destination import resolve_destination_user

    target = executor.resolve_target(dry_run=dry_run)
    if target.user_scoped:
        job_ssh_user = resolve_destination_user(target, host_list, ssh_kwargs)
        ssh_kwargs = {**ssh_kwargs, "ssh_user": job_ssh_user}
        config = copy.copy(config)
        config.ssh_user = job_ssh_user
        if cluster is not None:
            cluster = replace(cluster, user=job_ssh_user)

    metadata_cache_dir = str(config.cache_dir)

    def record_launch_metadata(runtime_info=None):
        if not dry_run:
            from sparkrun.models.usage import activate_workload, workload_claims

            activate_workload()
            save_job_metadata(
                cluster_id,
                recipe,
                host_list,
                overrides=overrides,
                serving_port=serve_port,
                cache_dir=metadata_cache_dir,
                ib_ip_map=ib_ip_map,
                mgmt_ip_map=mgmt_ip_map,
                recipe_ref=recipe_ref,
                runtime_info=runtime_info,
                container_image=container_image,
                container_images=(image_plan.images_by_node if image_plan is not None and image_plan.heterogeneous else None),
                container_digest=_resident_digest(container_image, host_list, ssh_kwargs) if offline else None,
                runtime=runtime,
                backends=backends,
                recipe_fingerprint=recipe_fingerprint,
                owner=owner,
                cluster_name=job_cluster_name,
                ssh_user=job_ssh_user,
                executor=executor,
                executor_overrides=executor_overrides,
                placement=placement,
                model_cache_claims=workload_claims(),
                sctx=sctx,
            )

    # A strategy gets one final prepare-only call with sparkrun's resolved
    # transport and resident image/model state.  It must complete before the
    # core-owned eviction barrier below: everything slow and interruptible is
    # behind us, so this is the last point at which failing costs nothing.
    # Normal runtime launches retain their existing sequence.
    if execution_strategy is not None:
        # The related inputs were validated together before preparation.
        assert execution_context is not None and prepared_execution is not None
        from sparkrun.core.execution import ActivationContext

        activation_context = ActivationContext(
            execution=execution_context,
            prepared=prepared_execution,
            cluster_id=cluster_id,
            hosts=tuple(host_list),
            container_image=container_image,
            images_by_node=prepared_images.images_by_node,
            effective_cache_dir=effective_cache_dir,
            serve_port=serve_port,
            serve_command=serve_command,
            comm_env=comm_env,
            ib_ip_map=ib_ip_map,
            ib_iface_map=ib_iface_map,
        )
        from sparkrun.orchestration.hooks import hook_timeout_scope

        # Strategies may run hooks themselves (run_pre_exec is plugin surface).
        with (
            timed(timeline, "execution.prepare_activation", strategy=prepared_execution.strategy),
            hook_timeout_scope(getattr(config, "hook_timeout_s", None)),
        ):
            activation_receipt = execution_strategy.prepare_activation(activation_context)
        if not dry_run and (prepared_model(recipe.model, host_list[0]) is not None or _preflight_local_model):
            from sparkrun.models.runtime import verify_workload_access

            verify_workload_access(
                host_list,
                host_executors,
                prepared_images.images_by_node,
                build_volumes(effective_cache_dir, extra={**runtime.get_extra_volumes(), **resolved_model_volume(recipe)}),
                ssh_kwargs,
                extra_opts=(runtime.get_extra_docker_opts() or []) + (extra_docker_opts or []),
                local_model_path=_preflight_local_model,
                local_model_format=_local_model_format,
            )
        # The barrier stays core-owned. A strategy never decides when the
        # deployment it replaces is torn down.
        if before_start is not None and not dry_run:
            before_start()
        record_launch_metadata()
        with (
            timed(timeline, "execution.activate", strategy=prepared_execution.strategy),
            hook_timeout_scope(getattr(config, "hook_timeout_s", None)),
        ):
            activation_result = execution_strategy.activate(activation_context, activation_receipt)
        rc = int(activation_result.rc)
        runtime_info = dict(activation_result.runtime_info)
        runtime_info.setdefault("execution_strategy", prepared_execution.strategy)
        try:
            record_launch_metadata(runtime_info)
        except Exception:
            logger.warning("Could not update execution-strategy metadata for %s", cluster_id, exc_info=True)
        if p:
            p.phase_end()
        timeline.end(launch_span, status=STATUS_ERROR if rc else "ok", rc=rc, cluster_id=cluster_id)
        return LaunchResult(
            rc=rc,
            cluster_id=cluster_id,
            host_list=host_list,
            is_solo=is_solo,
            runtime=runtime,
            recipe=recipe,
            overrides=overrides,
            container_image=container_image,
            effective_cache_dir=effective_cache_dir,
            serve_port=serve_port,
            config=config,
            recipe_ref=recipe_ref,
            comm_env=comm_env,
            ib_ip_map=ib_ip_map,
            ib_iface_map=ib_iface_map,
            serve_command=serve_command,
            runtime_info=runtime_info,
            startup_observation=dict(getattr(activation_result, "startup_observation", {}) or {}),
            builder=builder,
            backends=backends,
            timeline=timeline,
            recipe_trusted=recipe_trusted,
        )

    for host_executor in host_executors.values():
        host_executor.prepare_launch(extra_opts=(runtime.get_extra_docker_opts() or []) + (extra_docker_opts or []))

    # Build runtime.run() kwargs — include runtime-specific options only
    # when they were explicitly provided.
    run_kwargs: dict[str, Any] = {"follow": follow}
    if ray_port is not None:
        run_kwargs["ray_port"] = ray_port
    if dashboard_port is not None:
        run_kwargs["dashboard_port"] = dashboard_port
    # Forward the tri-state dashboard toggle verbatim (True / False / None). The
    # Ray runtime resolves None against the recipe and emits --include-dashboard
    # accordingly; non-Ray runtimes ignore it via run()'s **kwargs.
    run_kwargs["dashboard"] = dashboard
    if init_port is not None:
        run_kwargs["init_port"] = init_port
    if topology is not None:
        run_kwargs["topology"] = topology

    # -- Runtime (compilation / autotune) cache --
    #
    # Mount a persistent host dir at /cache/runtime so torch.compile, Inductor,
    # Triton, FlashInfer and the TRT-LLM autotuner survive the `--rm` container
    # (issue #256).  Resolution order and the keying rules live in
    # :mod:`sparkrun.core.runtime_cache`; the short version is that the
    # directory key is *hygiene* (disk footprint, hit rate) and never
    # correctness, so a disabled or mis-keyed cache costs a recompile at worst.
    #
    # Wholly best-effort: any failure here degrades to "no cache" rather than
    # failing a launch that would otherwise work.
    runtime_cache_mounts = resolve_launch_runtime_cache(
        runtime=runtime,
        recipe=recipe,
        overrides=overrides,
        config=config,
        cluster=cluster,
        host_list=host_list,
        ssh_kwargs=ssh_kwargs,
        image=container_image,
        cli_override=runtime_cache_override,
        probe_image=executor.needs_image,
        dry_run=dry_run,
    )

    if runtime_cache_mounts is not None:
        logger.debug("runtime cache: %s -> /cache/runtime", runtime_cache_mounts.leaf)
        if not dry_run:
            # Create + stamp + sweep on the substrate.  Docker would otherwise
            # materialize a missing -v source as root-owned, and `local` has no
            # daemon to create it at all.
            try:
                for host in host_list:
                    host_executors[host].ensure_runtime_cache(runtime_cache_mounts, [host], ssh_kwargs=ssh_kwargs)
            except Exception:
                logger.debug("runtime_cache: host preparation failed; continuing", exc_info=True)

    # Declared container env: cluster env / env_file (e.g. CONTAINER_*
    # imported from a legacy spark-vllm-docker .env) under recipe env (which
    # already carries any -e CLI override). The runtime composes it with the
    # platform, runtime-cache and runtime tiers through
    # ``core.launch_env.compose_launch_env``, which documents the full order.
    cluster_env = cluster.resolve_env() if (cluster is not None and getattr(cluster, "env", None)) else {}
    effective_env = {**cluster_env, **(recipe.env or {})}
    platform_env_by_host = resolve_platform_env_by_host(runtime, launch_hardware, effective_env)

    # Resolve requested model fields after distribution; validate env before
    # replacing a running workload. Rendering is reused at final runtime mounts.
    from sparkrun.core.env_templates import prepare_env_templates, env_template_scope

    env_template_plan = prepare_env_templates(
        recipe,
        overrides,
        host_list,
        cluster_id,
        effective_cache_dir,
        ssh_kwargs,
        dry_run=dry_run,
        extra_docker_opts=(runtime.get_extra_docker_opts() or []) + (extra_docker_opts or []),
    )
    if env_template_plan is not None or prepared_model(recipe.model, host_list[0]) is not None or (_preflight_local_model and not dry_run):
        from sparkrun.orchestration.primitives import build_volumes, resolved_model_volume

        template_volumes = build_volumes(
            effective_cache_dir,
            extra={
                **(runtime_cache_mounts.volumes if runtime_cache_mounts else {}),
                **runtime.get_extra_volumes(),
                **resolved_model_volume(recipe),
            },
        )
        if not dry_run and (prepared_model(recipe.model, host_list[0]) is not None or _preflight_local_model):
            from sparkrun.models.runtime import verify_workload_access

            verify_workload_access(
                host_list,
                host_executors,
                prepared_images.images_by_node,
                template_volumes,
                ssh_kwargs,
                extra_opts=(runtime.get_extra_docker_opts() or []) + (extra_docker_opts or []),
                local_model_path=_preflight_local_model,
                local_model_format=_local_model_format,
            )
        if env_template_plan is not None:
            for host in host_list:
                env_template_plan.render(host, template_volumes, runtime_cache_mounts, host_executors[host])
        if (
            env_template_plan is not None
            and not is_solo
            and not runtime.supports_per_node_env
            and any(values != env_template_plan.rendered[host_list[0]] for values in env_template_plan.rendered.values())
        ):
            raise ValueError("MPI launches do not support env templates with different values per node")

    # Commit only after all preparation and the replacement callback succeed.
    # Persist before submission so an interrupted start remains recoverable.
    if before_start is not None and not dry_run:
        before_start()
    record_launch_metadata()

    # Capture the runtime's final mount mapping without storing launch state on
    # the reusable runtime plugin or recomputing cache settings for post hooks.
    from sparkrun.orchestration.hooks import capture_hook_launch_contexts, hook_timeout_scope

    with (
        capture_hook_launch_contexts() as hook_launch_contexts,
        env_template_scope(env_template_plan),
        hook_timeout_scope(getattr(config, "hook_timeout_s", None)),
    ):
        rc = runtime.run(
            hosts=host_list,
            image=container_image,
            images_by_node=(image_plan.images_by_node if image_plan is not None and image_plan.heterogeneous else None),
            serve_command=serve_command,
            recipe=recipe,
            overrides=overrides,
            cluster_id=cluster_id,
            env=effective_env,
            cache_dir=effective_cache_dir,
            config=config,
            dry_run=dry_run,
            detached=detached,
            comm_env=comm_env,
            ib_ip_map=ib_ip_map,
            ib_iface_map=ib_iface_map,
            executor=executor,
            progress=progress,
            extra_docker_opts=extra_docker_opts,
            cluster=cluster,
            placement=placement,
            backends=backends or None,
            trust=recipe_trusted,
            runtime_cache=runtime_cache_mounts,
            platform_env_by_host=platform_env_by_host,
            **run_kwargs,
        )

    if p:
        p.phase_end()

    # Collect runtime version info from the head container (non-blocking)
    runtime_info: dict[str, str] = {}
    # Foreground returns after the server exits, potentially after a same-id
    # replacement. Do not inspect it or overwrite its launch metadata here.
    if rc == 0 and not dry_run and detached:
        try:
            head_host = host_list[0] if host_list else "localhost"
            head_container = runtime.get_head_container_name(cluster_id, is_solo=is_solo)
            # Resolve builder for version info collection
            ver_builder = None
            if recipe.builder:
                from sparkrun.core.bootstrap import get_builder

                try:
                    ver_builder = get_builder(recipe.builder, v)
                except ValueError:
                    pass
            # noinspection PyProtectedMember
            runtime_info = runtime._collect_runtime_info(
                head_host,
                head_container,
                ssh_kwargs,
                dry_run=False,
                builder=ver_builder,
            )
            # Collect container image labels (separate docker inspect call)
            if ver_builder:
                try:
                    label_info = ver_builder.collect_container_labels(
                        head_container,
                        head_host,
                        ssh_kwargs,
                    )
                    # Merge without overwriting existing keys
                    for k, lv in label_info.items():
                        if k not in runtime_info:
                            runtime_info[k] = lv
                except Exception:
                    logger.debug("Container label collection failed", exc_info=True)
            if runtime_info:
                try:
                    record_launch_metadata(runtime_info)
                except Exception:
                    logger.debug("Failed to save runtime_info to job metadata", exc_info=True)
        except Exception:
            logger.debug("Runtime info collection failed", exc_info=True)

    # A raise between here and the top leaves ``launch`` open; ``export()``
    # reports open spans as ``status="open"`` so the failing phase is still
    # visible.  Callers that need the timeline on the failure path must pass
    # ``timeline=`` in — the LaunchResult below never gets built.
    timeline.end(launch_span, status=STATUS_ERROR if rc else "ok", rc=rc, cluster_id=cluster_id)

    return LaunchResult(
        rc=rc,
        cluster_id=cluster_id,
        host_list=host_list,
        is_solo=is_solo,
        runtime=runtime,
        recipe=recipe,
        overrides=overrides,
        container_image=container_image,
        effective_cache_dir=effective_cache_dir,
        serve_port=serve_port,
        config=config,
        recipe_ref=recipe_ref,
        comm_env=comm_env,
        ib_ip_map=ib_ip_map,
        ib_iface_map=ib_iface_map,
        serve_command=serve_command,
        runtime_info=runtime_info,
        builder=builder,
        backends=backends,
        timeline=timeline,
        runtime_cache=runtime_cache_mounts,
        hook_launch_context=hook_launch_contexts[0] if hook_launch_contexts else None,
        recipe_trusted=recipe_trusted,
    )


@dataclass(frozen=True)
class ServeReadiness:
    """Outcome of waiting for a launched workload's head endpoint.

    ``reason`` is empty when ready, else ``"port"`` (never started
    listening / container exited), ``"health"`` (listening but never
    returned HTTP 200), ``"inference"`` (streaming readiness failed), or
    ``"cancelled"`` (the caller abandoned the wait).

    ``"cancelled"`` is deliberately not folded into the other two: they
    say the workload is broken, this one says only that we stopped
    looking.  Rendering "the server never came up" because the user
    pressed Ctrl-C would be a lie about the cluster.
    """

    ready: bool
    head_host: str
    head_ip: str
    port: int
    container: str
    reason: str = ""
    port_wait_s: float = 0.0
    """Seconds from the start of the wait until the head port was listening.

    Covers engine init / distributed rendezvous — an inference server
    refuses connections outright until then."""
    health_wait_s: float = 0.0
    """Seconds waiting for HTTP readiness after observing the listening port.

    The legacy check uses ``/v1/models``; streaming readiness uses ``/health``.
    Docker-start metrics live separately in ``startup_observation``."""
    startup_observation: dict[str, Any] = field(default_factory=dict)

    @property
    def health_url(self) -> str:
        return "http://%s:%d/v1/models" % (self.head_ip, self.port)

    @property
    def total_wait_s(self) -> float:
        """Time spent waiting for port/health; not a TTFT measurement."""
        return self.port_wait_s + self.health_wait_s


def wait_for_serve_ready(
    result: LaunchResult,
    *,
    ssh_kwargs: dict | None = None,
    dry_run: bool = False,
    port_timeout_s: float | None = None,
    port_retry_interval: int = 2,
    health_timeout_s: float | None = None,
    health_retry_interval: int = 5,
    timeline: "Timeline | None" = None,
    cancel: ReadinessCancellation | None = None,
    parent: int | None = None,
) -> ServeReadiness:
    """Apply the effective recipe/global policy to a launched workload.

    Explicit function timeout arguments remain caller budget overrides; normal
    CLI paths omit them so all policy fields resolve through the same chain.
    """
    settings = resolve_readiness_settings(config=getattr(result, "config", None), recipe=getattr(result, "recipe", None))
    if port_timeout_s is not None:
        settings = replace(settings, port_timeout_s=port_timeout_s)
    if health_timeout_s is not None:
        settings = replace(settings, health_timeout_s=health_timeout_s)
    observation = getattr(result, "startup_observation", None)
    style = resolve_inference_style(settings, result.runtime, recipe=getattr(result, "recipe", None))
    executor = getattr(result.runtime, "executor", None)
    get_observer = getattr(executor, "readiness_observer", None)
    observer = get_observer() if callable(get_observer) else None
    if not isinstance(observer, ReadinessObserver):
        observer = None
    health_path = getattr(result.runtime, "readiness_health_path", None)
    accepted = (getattr(result, "runtime_info", {}) or {}).get("inference_readiness") == "accepted" and style in (None, OPENAI_CHAT_STREAM)
    if not dry_run and (
        observation or (not accepted and observer is not None and isinstance(health_path, str) and (style or not settings.inference))
    ):
        from sparkrun.orchestration.startup import observe_launch

        try:
            return observe_launch(
                result,
                ssh_kwargs=ssh_kwargs,
                cancel=cancel,
                timeline=timeline if timeline is not None else result.timeline,
                parent=parent,
                settings=settings,
                style=style,
                observer=observer,
            )
        except ObservationUnavailable as error:
            logger.info("Startup observation unavailable: %s; using endpoint readiness", error)
    return wait_for_endpoint_ready(
        runtime=result.runtime,
        cluster_id=result.cluster_id,
        host_list=result.host_list,
        is_solo=result.is_solo,
        port=result.serve_port,
        ssh_kwargs=ssh_kwargs,
        dry_run=dry_run,
        port_timeout_s=settings.port_timeout_s,
        port_retry_interval=port_retry_interval,
        health_timeout_s=settings.health_timeout_s,
        health_retry_interval=health_retry_interval,
        timeline=timeline if timeline is not None else result.timeline,
        cancel=cancel,
        parent=parent,
    )


def wait_for_endpoint_ready(
    *,
    runtime: RuntimePlugin,
    cluster_id: str,
    host_list: list[str],
    is_solo: bool,
    port: int,
    ssh_kwargs: dict | None = None,
    dry_run: bool = False,
    port_timeout_s: float = DEFAULT_PORT_READY_TIMEOUT_S,
    port_retry_interval: int = 2,
    health_timeout_s: float = DEFAULT_HEALTH_READY_TIMEOUT_S,
    health_retry_interval: int = 5,
    timeline: "Timeline | None" = None,
    cancel: ReadinessCancellation | None = None,
    parent: int | None = None,
) -> ServeReadiness:
    """Wait for a detached launch's head endpoint to answer ``/v1/models``.

    ``launch_inference(detached=True)`` returns once the *containers* are
    up, which for a large model is minutes before the server accepts a
    request.  Callers that need to act on a serving endpoint must wait
    for it explicitly.

    Two stages, and the order matters: an inference server refuses
    connections outright until its engine has finished initializing, so
    the entire startup is indistinguishable from a crash when probing
    the URL alone.  :func:`wait_for_port` polls the head *host* for a
    listening socket and aborts early if the head container has exited;
    only then is :func:`wait_for_healthy`'s connection-refused-means-dead
    heuristic sound.

    This is the field-based form, callable when there is no
    :class:`LaunchResult` — a workload found already serving by ``--ensure``
    still has to be waited on, and it never produced one.

    Args:
        runtime: Runtime plugin, asked for the head container name.
        cluster_id: Cluster id of the workload.
        host_list: Hosts the workload runs on; the first is the head.
        is_solo: Whether the workload launched in solo mode.
        port: Inference HTTP port on the head.
        ssh_kwargs: SSH parameters for probing the head host.
        dry_run: Report ready without waiting.
        port_timeout_s: Wall-clock budget for the port stage
            (:data:`DEFAULT_PORT_READY_TIMEOUT_S`). ``math.inf`` polls
            until cancelled.
        port_retry_interval: Seconds between port polls.
        health_timeout_s: Wall-clock budget for the health stage
            (:data:`DEFAULT_HEALTH_READY_TIMEOUT_S`).
        health_retry_interval: Seconds between health polls.
        timeline: Span collector for the two waits.  Pass the launch's own so
            the readiness spans join its phases in one artifact.
        cancel: Set to abandon the wait.  Yields ``reason="cancelled"`` and
            leaves the in-flight span *open*, so a rendered timeline shows
            "did not finish" rather than claiming a stage failed.
        parent: Span to record the two stages under.  ``None`` inherits from
            the timeline's open-span stack, which is what nests them inside
            phase 6 when ``post_launch_lifecycle`` is the caller.  A caller
            running this **off the main thread** must not inherit — pass a
            span id or :data:`~sparkrun.core.timing.ROOT`.

    Returns:
        A :class:`ServeReadiness` describing the head endpoint, whether it
        became ready, and how long each stage took.
    """
    from sparkrun.orchestration.health import wait_for_healthy, wait_for_port
    from sparkrun.orchestration.primitives import detect_host_ip
    from sparkrun.utils import is_local_host

    head_host = host_list[0] if host_list else "localhost"

    # Ask the runtime, don't reconstruct.  ``wait_for_port`` treats "that
    # container isn't running" as proof the workload died, so a name that
    # merely doesn't match aborts the wait one interval in — and the two
    # naming schemes differ: a Ray runtime's head is ``<id>_head`` while
    # native ones use ``<id>_node_0``.  The runtime also routes the name
    # through the resolved executor, which the docker generators cannot.
    container = runtime.get_head_container_name(cluster_id, is_solo=is_solo)

    if is_local_host(head_host):
        head_ip = "127.0.0.1"
    else:
        try:
            head_ip = detect_host_ip(head_host, ssh_kwargs=ssh_kwargs, dry_run=dry_run)
        except RuntimeError:
            head_ip = head_host

    base = ServeReadiness(True, head_host, head_ip, port, container)
    if dry_run:
        return base

    # Recorded onto the launch's own timeline so the phases and the readiness
    # wait land in one artifact.  Parenting is the caller's to state: from
    # ``post_launch_lifecycle`` these nest inside phase 6, and from the
    # background ``ReadinessWatcher`` they must be explicitly rooted rather
    # than inheriting whatever the main thread has open.
    tl = timeline

    def cancelled() -> bool:
        return cancel is not None and cancel.is_set()

    t0 = time.monotonic()
    port_span = tl.begin("serve.port_open", parent=parent, host=head_host, port=port) if tl else None
    port_ready = wait_for_port(
        head_host,
        port,
        timeout_s=port_timeout_s,
        retry_interval=port_retry_interval,
        ssh_kwargs=ssh_kwargs,
        dry_run=dry_run,
        container_name=container,
        cancel=cancel,
        executor=runtime.executor,
    )
    port_wait_s = time.monotonic() - t0
    # Checked before the span is closed: the waiters report cancellation and
    # genuine failure with the same ``False``, and closing this ``error``
    # would put "the port never opened" in the artifact for a workload that
    # was merely still starting when we stopped watching.
    if not port_ready and cancelled():
        return ServeReadiness(False, head_host, head_ip, port, container, reason="cancelled", port_wait_s=port_wait_s)
    if tl and port_span is not None:
        tl.end(port_span, status="ok" if port_ready else STATUS_ERROR)
    if not port_ready:
        return ServeReadiness(False, head_host, head_ip, port, container, reason="port", port_wait_s=port_wait_s)

    t1 = time.monotonic()
    health_span = tl.begin("serve.health_ok", parent=parent, url=base.health_url) if tl else None
    healthy = wait_for_healthy(
        base.health_url,
        timeout_s=health_timeout_s,
        retry_interval=health_retry_interval,
        dry_run=dry_run,
        cancel=cancel,
    )
    health_wait_s = time.monotonic() - t1
    if not healthy and cancelled():
        return ServeReadiness(
            False, head_host, head_ip, port, container, reason="cancelled", port_wait_s=port_wait_s, health_wait_s=health_wait_s
        )
    if tl and health_span is not None:
        tl.end(health_span, status="ok" if healthy else STATUS_ERROR)
    if not healthy:
        return ServeReadiness(
            False, head_host, head_ip, port, container, reason="health", port_wait_s=port_wait_s, health_wait_s=health_wait_s
        )

    return ServeReadiness(True, head_host, head_ip, port, container, port_wait_s=port_wait_s, health_wait_s=health_wait_s)


class ReadinessWatcher:
    """Run :func:`wait_for_serve_ready` on a background thread.

    ``done`` signals every terminal outcome, including exceptions in ``error``.
    Consumers must check both ``error`` and ``readiness`` before accepting success.

    Exists for the one case where the readiness wait cannot own the
    terminal: ``sparkrun run`` attaches to the container logs immediately
    after launching, and the minutes of weight load and graph capture that
    the wait measures are exactly the minutes the user is watching scroll
    past.  Waiting first would hide the boot log; not waiting at all left
    the whole expensive half of the launch unmeasured.

    So the poll runs alongside the log stream and reports through
    *on_ready*, which is called **on the watcher thread** while another
    process is writing to the same terminal.  A callback must therefore
    emit a single short line in one write; anything multi-line belongs in
    the caller's finalize step, after the stream has stopped.

    Console-free by construction — the callback supplies all presentation.

    On success it also opens a ``serve.serving`` span, closed by
    :meth:`stop`.  Without it the tree stops accounting at the moment the
    endpoint answered while the total kept running, so a launch watched for
    two hours showed ~775s of rows under a 7695s total.  It is *measured*
    (endpoint answered → we stopped watching) rather than derived from that
    gap, which is what lets it reach the diagnostics record and keeps the
    formatter free of a synthesized row that no artifact contains.

    Not reusable: one watcher per launch, started once.
    """

    def __init__(
        self,
        result: LaunchResult,
        *,
        ssh_kwargs: dict | None = None,
        on_ready: "Callable[[ServeReadiness], None] | None" = None,
        timeline: "Timeline | None" = None,
        dry_run: bool = False,
    ) -> None:
        self._result = result
        self._ssh_kwargs = ssh_kwargs
        self._on_ready = on_ready
        self._timeline = timeline
        self._dry_run = dry_run
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._serving_span: int | None = None
        self.done = threading.Event()
        self.error: Exception | None = None
        self.readiness: ServeReadiness | None = None
        """Outcome, once the wait has finished.  ``None`` while still polling."""

    def start(self) -> "ReadinessWatcher":
        # ``daemon=True`` is a backstop, not the plan: ``stop()`` cancels and
        # joins.  It only matters if the process exits by a path that never
        # reaches the finalize step.
        self._thread = threading.Thread(target=self._run, name="sparkrun-readiness", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            self._observe()
        except Exception as error:
            self.error = error
            logger.debug("Readiness watch failed", exc_info=True)
        finally:
            self.done.set()

    def _observe(self) -> None:
        readiness = wait_for_serve_ready(
            self._result,
            ssh_kwargs=self._ssh_kwargs,
            timeline=self._timeline,
            cancel=self._cancel,
            dry_run=self._dry_run,
            parent=TIMELINE_ROOT,
        )
        self.readiness = readiness
        if not readiness.ready:
            return
        # Opened before the callback renders, so the span starts when the
        # endpoint answered rather than when we finished saying so.
        if self._timeline is not None:
            self._serving_span = self._timeline.begin("serve.serving", parent=TIMELINE_ROOT, label="serving")
        if self._on_ready is not None:
            try:
                self._on_ready(readiness)
            except Exception:
                logger.debug("Readiness callback failed", exc_info=True)

    def stop(self, timeout: float = 12.0) -> ServeReadiness | None:
        """Cancel the wait and join, returning whatever was observed.

        The cancel event only shortens the *gaps between* probes; it cannot
        interrupt one in flight, and those are bounded at 5s (port probe) to
        10s (container liveness, with ``ConnectTimeout=10`` under it).  A
        join shorter than that abandons the thread — with a live ``ssh``
        child — in precisely the case worth waiting for: a log stream that
        ended on its own means the container exited, and the probe about to
        return is what would say so.

        A longer join costs nothing on Ctrl-C.  The probe runs in this
        process group, so SIGINT reaches the ``ssh`` child too and the
        in-flight probe dies with it; the loop then sees the cancel at the
        top of its next iteration.

        Still bounded, and ``daemon=True`` remains the backstop: a watcher
        that somehow misses both must not hold up the exit.

        Also closes the ``serve.serving`` span, since "we stopped watching"
        is exactly where the observed serving interval ends.
        """
        self._cancel.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                # Deliberate, but worth a breadcrumb: the readiness outcome
                # reported to the user is "unknown" rather than observed.
                logger.debug("Readiness watch did not stop within %.1fs; abandoning it", timeout)
        # After the join, so a span the thread opened as we cancelled is
        # still closed.  An abandoned thread that opens one later leaves it
        # ``open`` — reported as "did not finish", which is accurate.
        if self._serving_span is not None and self._timeline is not None:
            self._timeline.end(self._serving_span)
            self._serving_span = None
        return self.readiness


def complete_post_launch(
    result: LaunchResult,
    remote_cache_dir: str,
    trust: bool = False,
    dry_run: bool = False,
    progress: LaunchProgress | None = None,
    *,
    readiness: ServeReadiness | None = None,
    report=None,
) -> bool:
    """Run post-serve lifecycle: port polling, health checks, hooks, conditional stop.

    Called after a successful detached launch when recipe defines post_exec or post_commands.
    Handles:
    1. Determining head container name
    2. Detecting head IP
    3. Waiting for port and health check
    4. Building hook context
    5. Running post_exec and post_commands
    6. Handling stop_after_post

    Args:
        result: LaunchResult from launch_inference.
        remote_cache_dir: Remote cache directory for hook context.
        trust: Trust post_commands from non-default registries without prompting.
        dry_run: Show what would be done without executing.
        readiness: A completed readiness check to reuse instead of probing again.
    """
    report = report or (lambda message, **kwargs: logger.info(message))

    from sparkrun.orchestration.hooks import (
        build_hook_context,
        build_hook_launch_context,
        run_post_commands,
        run_post_exec,
    )
    from sparkrun.orchestration.primitives import build_ssh_kwargs

    p = progress  # short alias
    if p:
        p.phase(6)

    recipe = result.recipe
    runtime = result.runtime
    host_list = result.host_list
    overrides = result.overrides
    config = result.config

    _ssh_kw = build_ssh_kwargs(config)
    hook_timeout_s = getattr(config, "hook_timeout_s", None)

    if readiness is None:
        report("Waiting for server to become ready...")
        readiness = wait_for_serve_ready(result, ssh_kwargs=_ssh_kw, dry_run=dry_run)
    head_host = readiness.head_host
    head_ip = readiness.head_ip
    effective_port = readiness.port
    head_container = readiness.container

    if not readiness.ready:
        if readiness.reason == "port":
            report("Error: Server port %d never became ready" % effective_port, err=True)
        elif readiness.reason == "inference":
            report("Error: Server did not pass streaming inference readiness", err=True)
        else:
            report("Error: Server health check never passed at %s" % readiness.health_url, err=True)
        raise RuntimeError("Post-launch readiness or hooks failed")

    config_chain = recipe.build_config_chain(overrides)

    # Build hook context with extended variables
    hook_context = build_hook_context(
        config_chain,
        head_host=head_host,
        head_ip=head_ip,
        port=effective_port,
        cluster_id=result.cluster_id,
        container_name=head_container,
        cache_dir=remote_cache_dir,
    )

    launch_context = replace(
        result.hook_launch_context
        or build_hook_launch_context(
            host_list,
            config_chain,
            recipe=recipe,
            runtime=runtime.runtime_name,
            cluster_id=result.cluster_id,
            runtime_cache=result.runtime_cache,
        ),
        port=str(effective_port),
        head_ip=head_ip,
        base_url=hook_context.get("base_url", ""),
    )

    # The verdict launch_inference() decided for pre_exec, so post_exec (in the
    # head container) and post_commands (on this machine) cannot disagree with
    # it.  Results that carry none (provider launches, older producers) resolve.
    _is_trusted = bool(
        trust or (result.recipe_trusted if getattr(result, "recipe_trusted", None) is not None else resolve_recipe_trust(recipe, trust))
    )

    try:
        # Run post_exec inside head container
        if recipe.post_exec:
            report("Running post_exec commands...")
            run_post_exec(
                head_host,
                head_container,
                recipe.post_exec,
                hook_context,
                ssh_kwargs=_ssh_kw,
                dry_run=dry_run,
                trust=_is_trusted,
                cache_dir=remote_cache_dir,
                launch_context=launch_context,
                default_timeout_s=hook_timeout_s,
                executor=_bound_executor(runtime),
            )

        # Run post_commands on control machine
        if recipe.post_commands:
            report("Running post_commands on control machine...")
            run_post_commands(
                recipe.post_commands,
                hook_context,
                dry_run=dry_run,
                trust=_is_trusted,
                launch_context=launch_context,
                default_timeout_s=hook_timeout_s,
            )
    except RuntimeError as e:
        report("Error in post hooks: %s" % e, err=True)
        raise RuntimeError("Post-launch readiness or hooks failed") from e

    report("Post hooks completed successfully.")
    if p:
        p.phase_end()

    # If stop_after_post, stop the workload and exit
    if recipe.stop_after_post:
        report("Stopping workload (stop_after_post=true)...")
        stop_rc = runtime.stop(
            hosts=host_list,
            cluster_id=result.cluster_id,
            config=config,
            dry_run=dry_run,
        )
        if type(stop_rc) is not int or stop_rc != 0:
            raise RuntimeError("Post-hook workload teardown failed; metadata and cache claims were retained")
        if not dry_run:
            from sparkrun.orchestration.workload_cleanup import finalize_workload

            finalize_workload(result.cluster_id, hosts=host_list, cache_dir=getattr(config, "cache_dir", None), ssh_kwargs=_ssh_kw)
        return True

    return False


def _bound_executor(runtime):
    """The executor this launch bound onto its runtime copy, if it has a real one.

    Hooks run through it so they reach the workload the way it was launched;
    ``None`` (a result without one) keeps the historical docker exec.
    """
    from sparkrun.orchestration.executors._base import Executor

    executor = getattr(runtime, "executor", None)
    return executor if isinstance(executor, Executor) else None


def post_launch_lifecycle(result, remote_cache_dir, trust=False, dry_run=False, progress=None, *, readiness=None):
    """Legacy CLI renderer around console-free post-launch orchestration."""
    import click
    import sys

    try:
        stopped = complete_post_launch(result, remote_cache_dir, trust, dry_run, progress, readiness=readiness, report=click.echo)
    except RuntimeError:
        sys.exit(1)
    if stopped:
        sys.exit(0)
