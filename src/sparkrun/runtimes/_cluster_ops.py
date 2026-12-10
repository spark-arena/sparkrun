"""Composable cluster orchestration helpers.

Provides a :class:`ClusterContext` dataclass and reusable helper
functions that runtimes compose to build their specific cluster
launch flows.  The :func:`run_native_cluster` function implements
the full 7-step native orchestration used by SGLang and vLLM
distributed.
"""

from __future__ import annotations

from sparkrun.core.operation import submit as _operation_submit

import dataclasses
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING
from sparkrun.utils.text import excerpt

if TYPE_CHECKING:
    from sparkrun.core.backend_select import BackendBundle
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.core.scheduler import RankAssignment
    from sparkrun.core.recipe import Recipe
    from sparkrun.core.runtime_cache import RuntimeCacheMounts
    from sparkrun.orchestration.comm_env import ClusterCommEnv
    from sparkrun.orchestration.executor import Executor
    from sparkrun.runtimes.base import RuntimePlugin

logger = logging.getLogger(__name__)


def _config_ssh_cap(config: "SparkrunConfig | None") -> int | None:
    """Return the SSH fan-out cap from *config*, or ``None`` for the default."""
    return config.max_parallel_ssh if config is not None else None


@dataclass
class ClusterContext:
    """Resolved state for a cluster launch.

    Captures the common fields every cluster orchestration needs,
    avoiding repetitive setup boilerplate across runtimes.
    """

    hosts: list[str]
    head_host: str
    worker_hosts: list[str]
    num_nodes: int
    ssh_kwargs: dict
    volumes: dict[str, str]
    all_env: dict[str, str]
    cluster_id: str
    image: str
    dry_run: bool
    config: SparkrunConfig | None
    topology: str | None = None
    cluster: ClusterDefinition | None = None
    """Named cluster definition carrying per-host hardware metadata.

    When set, per-host hardware is available via :meth:`hardware_for`.
    ``None`` preserves the legacy host-list-only behavior so callers that
    don't thread a cluster through still work.
    """

    images_by_node: tuple[str, ...] | None = None
    """Per-node container images, positionally aligned with :attr:`hosts`.

    ``None`` (the default) means every node runs :attr:`image` — byte-identical
    to the behavior before per-machine images existed.  Populated from
    :class:`sparkrun.core.images.ImagePlan` when a recipe declares
    ``containers:``.  Read via :meth:`image_for_host`, never indexed directly.
    """

    placement: RankAssignment | None = None
    """Rank-to-host placement from the scheduler (``sparkrun.api.schedule``).

    Normally threaded verbatim from ``api.run`` so the scheduler runs once
    per launch.  ``None`` for callers that haven't threaded a cluster
    through; runtimes that consume it must fall back to ``enumerate(hosts)``.
    """

    env_by_host: dict[str, dict[str, str]] = field(default_factory=dict)
    runtime_cache: RuntimeCacheMounts | None = None

    def env_for_host(self, host: str) -> dict[str, str]:
        return self.env_by_host.get(host, self.all_env)

    @property
    def mgmt_interface(self) -> str | None:
        """Management interface pinned by the cluster, if any.

        Read from :attr:`cluster` rather than stored separately so it cannot
        drift from the definition — see
        :attr:`~sparkrun.core.cluster_manager.ClusterDefinition.mgmt_interface`.
        """
        return self.cluster.mgmt_interface if self.cluster is not None else None

    def image_for_host(self, host: str) -> str:
        """Container image *host* runs, falling back to the cluster-wide one.

        Resolved by host rather than by rank because the image is a property of
        the machine (see :mod:`sparkrun.core.images`) — and because callers pass
        subsets of :attr:`hosts`, where a positional index would be wrong.
        """
        if self.images_by_node:
            try:
                return self.images_by_node[self.hosts.index(host)]
            except (ValueError, IndexError):
                logger.debug("No per-node image for host %s; using cluster image", host)
        return self.image

    def heterogeneous_images(self) -> bool:
        """True when this launch runs more than one distinct image."""
        return bool(self.images_by_node) and len(set(self.images_by_node)) > 1

    def hardware_for(self, host: str):
        """Return per-host :class:`HostHardware` (DGX Spark default when unknown)."""
        from sparkrun.core.hardware import resolve_hardware

        hw = self.cluster.hardware_for(host) if self.cluster is not None else resolve_hardware()
        if self.placement is not None:
            hw = hw.selected(self.placement.local_gpu_for_rank(r) for r in self.placement.ranks_on_host(host))
        return hw

    @classmethod
    def build(
        cls,
        runtime: RuntimePlugin,
        hosts: list[str],
        image: str,
        cluster_id: str,
        env: dict[str, str] | None,
        cache_dir: str | None,
        config: SparkrunConfig | None,
        dry_run: bool,
        topology: str | None = None,
        *,
        cluster: ClusterDefinition | None = None,
        recipe: Recipe | None = None,
        placement: "RankAssignment | None" = None,
        runtime_cache: "RuntimeCacheMounts | None" = None,
        images_by_node: "tuple[str, ...] | None" = None,
        platform_env_by_host: dict[str, dict[str, str]] | None = None,
    ) -> ClusterContext:
        """Build context from runtime hooks and config.

        Replaces the ~8-line setup boilerplate repeated in every
        runtime's ``_run_cluster`` method.

        When *placement* is provided, it is used verbatim — this is the
        path ``api.run`` and the refactored launcher follow so the
        scheduler runs exactly once per launch.  When *placement* is
        ``None``, and *cluster* + *recipe* are both available, the
        method recomputes placement internally for back-compat with
        callers that haven't been threaded yet.
        """
        from sparkrun.orchestration.primitives import build_ssh_kwargs, build_volumes, resolved_model_volume

        num_nodes = len(hosts)
        ssh_kwargs = build_ssh_kwargs(config)
        volumes = build_volumes(
            cache_dir,
            extra={
                **(runtime_cache.volumes if runtime_cache else {}),
                **runtime.get_extra_volumes(),
                **resolved_model_volume(recipe),
            },
        )
        from sparkrun.core.env_templates import render_launch_env
        from sparkrun.core.launch_env import compose_launch_env

        env_tiers = dict(
            runtime_cache=runtime_cache.env if runtime_cache else None,
            runtime_common=runtime.get_common_env(),
            runtime_mode=runtime.get_cluster_env(head_ip="<pending>", num_nodes=num_nodes),
            recipe=env,
            runtime_extra=runtime.get_extra_env(),
        )
        # Host-agnostic fallback for a host outside *hosts*; every launch host
        # gets its own composition below (platform env and templates are per host).
        all_env = compose_launch_env(**env_tiers)
        templated = bool(getattr(recipe, "env_templates", None))
        env_by_host = {
            host: compose_launch_env(
                **env_tiers,
                platform=(platform_env_by_host or {}).get(host),
                templates=(
                    render_launch_env(recipe, host, volumes, runtime_cache, runtime._resolve_executor().for_host(host))
                    if templated
                    else None
                ),
            )
            for host in hosts
        }

        if placement is None and cluster is not None and recipe is not None:
            # Legacy back-compat: ``api.run`` now always threads ``placement``,
            # so this recompute only fires for callers that build a context
            # without one.  It is occupancy-blind (no live status gathered here)
            # and intentionally non-fatal — a failure degrades to the
            # ``enumerate(hosts)`` rank order rather than aborting the launch.
            try:
                from sparkrun.core.limits import resolved_hardware_for_scheduling
                from sparkrun.core.parallelism import extract_parallelism
                from sparkrun.core.scheduler import (
                    SchedulingRequest,
                    get_scheduler,
                    resolve_scheduler_selector,
                )

                config_chain = recipe.build_config_chain()
                parallelism = extract_parallelism(config_chain)
                # Bake the runtime-derived rank count so this back-compat
                # fallback matches the authoritative ``api._hosts`` scheduler
                # path (which uses ``runtime.world_size``, not raw tp·pp·dp).
                try:
                    total_ranks = runtime.world_size(parallelism, recipe=recipe, cluster=cluster)
                    if isinstance(total_ranks, int) and total_ranks > 0:
                        parallelism = dataclasses.replace(parallelism, total_ranks=total_ranks)
                except Exception:
                    logger.debug("world_size override unavailable for fallback placement", exc_info=True)
                # Pack against *capped* usable memory (same caps the scheduler
                # applies) rather than nominal memory_gb, so the fallback does
                # not over-commit GPU memory on a host.
                capped_hw = resolved_hardware_for_scheduling(cluster, list(hosts))
                # Honour the cluster/recipe-configured scheduler rather than
                # hardcoding greedy, so a cluster set to ``occupancy-sparse`` is
                # not silently downgraded on this fallback path.  No live
                # ClusterStatus is gathered here (this back-compat path runs only
                # when the caller didn't pre-thread placement), so occupancy-aware
                # schedulers degrade to their greedy whole-GPU pack — but through
                # the configured plugin, keeping the algorithm consistent with the
                # authoritative ``api._hosts`` path.
                recipe_sched = getattr(recipe, "scheduler", None)
                cluster_sched = getattr(cluster, "scheduler", None)
                selector, _defaulted = resolve_scheduler_selector(
                    recipe=recipe_sched if isinstance(recipe_sched, str) else None,
                    cluster=cluster_sched if isinstance(cluster_sched, str) else None,
                )
                request = SchedulingRequest(
                    parallelism=parallelism,
                    hosts=tuple(hosts),
                    host_hardware=capped_hw,
                    layout=recipe.layout,
                )
                placement = get_scheduler(selector).schedule(request).assignment
            except Exception:
                logger.warning("Back-compat placement recompute skipped; falling back to positional rank order", exc_info=True)

        return cls(
            env_by_host=env_by_host,
            hosts=hosts,
            head_host=hosts[0],
            worker_hosts=hosts[1:],
            num_nodes=num_nodes,
            ssh_kwargs=ssh_kwargs,
            volumes=volumes,
            all_env=all_env,
            cluster_id=cluster_id,
            image=image,
            dry_run=dry_run,
            config=config,
            topology=topology,
            cluster=cluster,
            placement=placement,
            images_by_node=images_by_node,
            runtime_cache=runtime_cache,
        )


# ---------------------------------------------------------------------------
# Cleanup helpers
# ---------------------------------------------------------------------------


def _stop_ranked_containers_parallel(
    ctx: ClusterContext,
    executor: Executor,
    target_hosts: list[str],
) -> list[str]:
    """Stop ranked node containers on *target_hosts* in parallel (best-effort).

    Ranks are assigned by position in ``ctx.hosts`` so the stopped container
    name matches what was launched, even when *target_hosts* is a subset.
    Returns the hosts whose stop command did not confirm (empty on success;
    always empty in dry-run).
    """
    from sparkrun.orchestration.ssh import resolve_parallel_cap, run_remote_command

    rank_by_host = {host: rank for rank, host in enumerate(ctx.hosts)}
    if not target_hosts:
        return []

    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=resolve_parallel_cap(len(target_hosts), _config_ssh_cap(ctx.config))) as pool:
        futures = {}
        for host in target_hosts:
            container_name = executor.node_container_name(ctx.cluster_id, rank_by_host.get(host, 0))
            futures[
                _operation_submit(
                    pool,
                    run_remote_command,
                    host,
                    executor.stop_cmd(container_name),
                    timeout=30,
                    dry_run=ctx.dry_run,
                    quiet=True,
                    **ctx.ssh_kwargs,
                )
            ] = host
        for future in as_completed(futures):
            host = futures[future]
            try:
                result = future.result()
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("Ranked cleanup raised on %s: %s", host, e)
                failed.append(host)
                continue
            if not result.success and not ctx.dry_run:
                failed.append(host)

    if failed and not ctx.dry_run:
        logger.warning(
            "Container cleanup did not confirm on %d host(s): %s — "
            "these may still hold VRAM; check with 'sparkrun stop %s' or 'docker ps'.",
            len(failed),
            ", ".join(failed),
            ctx.cluster_id,
        )
    return failed


def cleanup_ranked_containers(ctx: ClusterContext, executor: Executor) -> list[str]:
    """Stop ranked node containers (``{cluster_id}_node_{rank}``) on all hosts.

    Parallel and best-effort; returns the hosts that did not confirm cleanup.
    """
    return _stop_ranked_containers_parallel(ctx, executor, list(ctx.hosts))


def cleanup_named_containers(ctx: ClusterContext, container_names: list[str], executor: Executor | None = None) -> None:
    """Stop named containers on all hosts, via *executor*'s substrate."""
    from sparkrun.orchestration.primitives import cleanup_containers

    cleanup_containers(ctx.hosts, container_names, ssh_kwargs=ctx.ssh_kwargs, dry_run=ctx.dry_run, executor=executor)


def cleanup_after_failure(
    ctx: ClusterContext,
    executor: Executor,
    *,
    reason: str,
    container_names: list[str] | None = None,
    hosts: list[str] | None = None,
) -> None:
    """Stop containers after a launch failure, respecting ``--no-rm``.

    When ``--no-rm`` was passed (``executor.config.auto_remove == False``), the
    user explicitly asked to keep containers around for debugging — emit a
    warning naming the cluster id and skip cleanup.  Otherwise, stop the
    ranked node containers on every cluster host, or the explicitly named
    containers when ``container_names`` is provided (solo / partial-cluster).

    ``hosts`` restricts cleanup to a subset (e.g., only the hosts that had
    containers launched at the point of failure).  Errors during cleanup are
    logged at warning level and swallowed so the original failure remains the
    primary signal to the caller.
    """
    if not getattr(executor.config, "auto_remove", True):
        logger.warning(
            "Launch failed (%s). Containers left running because --no-rm was set. Clean up manually: sparkrun stop %s",
            reason,
            ctx.cluster_id,
        )
        return

    logger.info("Cleaning up containers after launch failure (%s)...", reason)
    try:
        if container_names is not None:
            from sparkrun.orchestration.primitives import cleanup_containers

            cleanup_containers(
                hosts or ctx.hosts,
                container_names,
                ssh_kwargs=ctx.ssh_kwargs,
                dry_run=ctx.dry_run,
                max_workers=_config_ssh_cap(ctx.config),
                executor=executor,
            )
            return
        # Ranked cleanup. Use the supplied host subset when provided so we
        # don't issue stop commands to hosts that never had a container.
        # Parallel + per-host reporting via the shared helper.
        _stop_ranked_containers_parallel(ctx, executor, list(hosts or ctx.hosts))
    except Exception as e:
        logger.warning("Cleanup encountered errors (continuing): %s", e)


def cleanup_solo_after_failure(
    executor: Executor,
    host: str,
    container_name: str,
    ssh_kwargs: dict,
    *,
    dry_run: bool,
    cluster_id: str,
    reason: str,
) -> None:
    """``cleanup_after_failure`` for the solo path (no ``ClusterContext``)."""
    if not getattr(executor.config, "auto_remove", True):
        logger.warning(
            "Launch failed (%s). Container left running because --no-rm was set. Clean up manually: sparkrun stop %s",
            reason,
            cluster_id,
        )
        return

    logger.info("Cleaning up container after launch failure (%s)...", reason)
    try:
        from sparkrun.orchestration.ssh import run_remote_command

        run_remote_command(
            host,
            executor.stop_cmd(container_name),
            timeout=30,
            dry_run=dry_run,
            **ssh_kwargs,
        )
    except Exception as e:
        logger.warning("Cleanup encountered errors (continuing): %s", e)


def dump_serve_log(host: str, container: str, ssh_kwargs: dict, *, dry_run: bool = False, executor: Executor | None = None) -> None:
    """Log the workload's serve log at ERROR level, after a failed start.

    The serve process redirects its stdout/stderr to a file inside the
    container, so ``docker logs`` (which only sees PID 1's stdio) is
    structurally blind to it.  This reads it the way ``sparkrun logs`` does,
    through *executor*'s :meth:`~Executor.read_logs_cmd` (the in-container
    file for docker, the host logfile for ``local``); without one, a
    ``docker exec ... cat`` as before.  Best effort: a missing log is reported,
    never raised.
    """
    from sparkrun.core.log_source import MODE_FILE, SERVE_LOG_PATH, LogSource
    from sparkrun.orchestration.ssh import run_remote_command

    if executor is None:
        command = f"docker exec {container} cat {SERVE_LOG_PATH} 2>/dev/null || true"
    else:
        read = executor.for_host(host).read_logs_cmd(LogSource(host=host, container=container, mode=MODE_FILE, path=SERVE_LOG_PATH))
        if not isinstance(read, str):
            # A control-plane argv (a provider substrate) has no host shell form.
            logger.debug("Serve log for %s is read through its control plane; not dumped here", container)
            return
        command = "( %s ) 2>/dev/null || true" % read

    result = run_remote_command(
        host,
        command,
        timeout=30,
        dry_run=dry_run,
        **ssh_kwargs,
    )
    if dry_run:
        return
    content = (result.stdout or "").rstrip()
    if not content:
        logger.error(
            "No content in /tmp/sparkrun_serve.log for %s on %s (container may have exited or serve never wrote to the file).",
            container,
            host,
        )
        return
    logger.error("Serve log /tmp/sparkrun_serve.log on %s (%s):", host, container)
    for line in content.splitlines():
        logger.error("  %s", line)


# ---------------------------------------------------------------------------
# InfiniBand helpers
# ---------------------------------------------------------------------------


def _refuse_unsupported_collectives(ctx: ClusterContext, backends=None):
    """Validate required providers for the assigned devices, including legacy calls."""
    from sparkrun.core.backend_select import select_backends, validate_collective_backends

    if backends is None:
        backends = {host: select_backends(ctx.hardware_for(host)) for host in ctx.hosts}
    missing = set(ctx.hosts) - backends.keys()
    if missing:
        raise ValueError("Missing collective backends for hosts: %s" % ", ".join(sorted(missing)))
    selected = {host: backends[host] for host in ctx.hosts}
    validate_collective_backends(selected)
    return selected


def resolve_comm_env(
    ctx: ClusterContext,
    comm_env: ClusterCommEnv | None,
    backends: "dict[str, BackendBundle] | None" = None,
) -> ClusterCommEnv:
    """Resolve the cluster comm env: reuse pre-detected or probe.

    Emits per-host env via ``backends[host].collective.env_for_host``
    after resolving any omitted map from selected hardware. Missing entries
    in an explicit map are errors.
    """
    from sparkrun.orchestration.comm_env import ClusterCommEnv as _CCE

    backends = _refuse_unsupported_collectives(ctx, backends)

    if comm_env is not None:
        logger.info("Using pre-detected comm env (%d vars)", len(comm_env))
        return comm_env

    from sparkrun.orchestration.infiniband import detect_ib_for_hosts

    logger.info("Detecting InfiniBand on %d host(s)...", len(ctx.hosts))
    ib_result = detect_ib_for_hosts(
        ctx.hosts,
        ssh_kwargs=ctx.ssh_kwargs,
        dry_run=ctx.dry_run,
        topology=ctx.topology,
        backends=backends,
        mgmt_interface=ctx.mgmt_interface,
    )
    if ib_result.comm_env.is_empty():
        logger.info("  No InfiniBand detected, using default networking")
        return _CCE.empty()
    return ib_result.comm_env


def detect_ib_with_ips(
    ctx: ClusterContext,
    comm_env: ClusterCommEnv | None,
    ib_ip_map: dict[str, str] | None,
    backends: "dict[str, BackendBundle] | None" = None,
    ib_iface_map: dict[str, str] | None = None,
) -> tuple[ClusterCommEnv, dict[str, str], dict[str, str]]:
    """Detect comm env and IP map (for runtimes needing IB addresses).

    Args:
        ctx: Cluster context.
        comm_env: Pre-detected comm env (skip probe if non-None).
        ib_ip_map: Pre-detected IB IPs (preserved if non-None).
        backends: Optional per-host :class:`BackendBundle`.  When
            omitted, providers are resolved from selected hardware. Explicit
            maps must cover every participating host.
        ib_iface_map: Pre-detected host → IB interface map (preserved if
            non-None, alongside a pre-detected *comm_env*).

    Returns ``(comm_env, ib_ip_map, ib_iface_map)``.  ``ib_iface_map`` maps
    each host to the network interface backing its ``ib_ip_map`` entry, used
    to re-pin socket-interface env when init falls back to the fabric.
    """
    from sparkrun.orchestration.infiniband import detect_ib_for_hosts

    backends = _refuse_unsupported_collectives(ctx, backends)

    if ib_ip_map is None:
        ib_ip_map = {}
    if ib_iface_map is None:
        ib_iface_map = {}
    if comm_env is not None:
        logger.info("Using pre-detected comm env (%d vars)", len(comm_env))
        if ib_ip_map:
            logger.info("  Pre-detected IB IPs for %d host(s)", len(ib_ip_map))
        return comm_env, ib_ip_map, ib_iface_map

    logger.info("Detecting InfiniBand on all hosts...")
    ib_result = detect_ib_for_hosts(
        ctx.hosts,
        ssh_kwargs=ctx.ssh_kwargs,
        dry_run=ctx.dry_run,
        topology=ctx.topology,
        backends=backends,
        mgmt_interface=ctx.mgmt_interface,
    )
    return ib_result.comm_env, ib_result.ib_ip_map, ib_result.ib_iface_map


# ---------------------------------------------------------------------------
# IP / port helpers
# ---------------------------------------------------------------------------


def detect_head_ip(ctx: ClusterContext) -> str:
    """Detect the management IP of the head host.

    Raises ``RuntimeError`` on failure; returns ``"<HEAD_IP>"`` in
    dry-run mode.
    """
    from sparkrun.orchestration.primitives import detect_host_ip

    return detect_host_ip(ctx.head_host, ssh_kwargs=ctx.ssh_kwargs, dry_run=ctx.dry_run, mgmt_interface=ctx.mgmt_interface, peers=ctx.hosts)


def resolve_hosts_for_init(ctx: ClusterContext, head_ip: str) -> list[str]:
    """Return ``ctx.hosts`` with loopback entries replaced by routable IPs.

    The cluster config conventionally lists the control machine's own
    host as ``127.0.0.1`` for SSH convenience.  That loopback must not
    appear in NCCL / torch-distributed master addresses, otherwise
    workers connect to their own loopback instead of the head.
    """
    from sparkrun.orchestration.primitives import detect_host_ip
    from sparkrun.utils import is_local_host

    resolved: list[str] = []
    for h in ctx.hosts:
        if not is_local_host(h):
            resolved.append(h)
            continue
        if h == ctx.head_host:
            resolved.append(head_ip)
        else:
            resolved.append(
                detect_host_ip(h, ssh_kwargs=ctx.ssh_kwargs, dry_run=ctx.dry_run, mgmt_interface=ctx.mgmt_interface, peers=ctx.hosts)
            )
    return resolved


def find_port(ctx: ClusterContext, host: str, preferred: int) -> int:
    """Find an available port, avoiding collisions with running instances."""
    from sparkrun.orchestration.primitives import find_available_port

    return find_available_port(host, preferred, ssh_kwargs=ctx.ssh_kwargs, dry_run=ctx.dry_run)


def find_port_range(ctx: ClusterContext, host: str, preferred: int, count: int) -> int:
    """Find *count* consecutive available TCP ports, starting at *preferred*.

    The rendezvous start port comes from :func:`find_port`; an engine whose
    bootstrap protocol opens ``port + 1`` as well (TensorFold's follower
    control channel is one) needs the whole range free, or it starts on a
    pair whose second half another workload already owns.  A single-port
    check would report the launch healthy and let the engine fail later.

    Returns *preferred* on dry-run (nothing is probed) or after the scan
    gives up, matching :func:`find_available_port`'s last-resort contract.
    """
    if count <= 1:
        return find_port(ctx, host, preferred)
    if ctx.dry_run:
        return preferred

    from sparkrun.orchestration.primitives import find_available_port, run_command_on_host

    start = preferred
    # The port scanner already walks forward on a collision; this loop only
    # re-runs it when the *tail* of the span is occupied, so the bound is
    # generous rather than binding.
    for _ in range(16):
        candidate = find_available_port(host, start, ssh_kwargs=ctx.ssh_kwargs, dry_run=ctx.dry_run)
        span_free = True
        for offset in range(1, count):
            probe = run_command_on_host(
                host,
                "nc -z localhost %d" % (candidate + offset),
                ssh_kwargs=ctx.ssh_kwargs,
                timeout=5,
                quiet=True,
            )
            if probe.success:
                span_free = False
                start = candidate + 1
                break
        if span_free:
            if candidate != preferred:
                logger.info("Port range %d..%d in use on %s; using %d", preferred, preferred + count - 1, host, candidate)
            return candidate

    logger.warning(
        "No free %d-port range from %d on %s; using %d anyway",
        count,
        preferred,
        host,
        preferred,
    )
    return preferred


def _call_native_hook(hook, recipe, overrides):
    """Call a native-cluster hook with launch context, or without it.

    Hooks gained ``recipe``/``overrides`` so a runtime can answer per launch
    (TensorFold is worker-first only when it is actually launching ranks), but
    an out-of-tree runtime built against the older zero-argument signature and
    the test doubles must keep working.  Inspect rather than catch
    ``TypeError``: a real runtime raising from inside the hook must not be
    silently retried as an argument error.
    """
    import inspect

    try:
        parameters = inspect.signature(hook).parameters
    except (TypeError, ValueError):
        return hook()
    if len(parameters) >= 2 or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return hook(recipe=recipe, overrides=overrides)
    return hook()


def _native_start_order(runtime: "RuntimePlugin", recipe=None, overrides=None) -> str:
    """Read :meth:`RuntimePlugin.native_start_order` safely.

    Tests and older out-of-tree plugins build runtimes from ``MagicMock`` (or
    from a base class predating the hook); a non-string answer must mean the
    historical head-first contract rather than an accidental truthy branch.
    """
    hook = getattr(runtime, "native_start_order", None)
    if callable(hook):
        value = _call_native_hook(hook, recipe, overrides)
        if isinstance(value, str) and value in ("head_first", "workers_first"):
            return value
        if value is not None and not hasattr(value, "assert_called"):
            logger.warning("Ignoring unknown native start order %r; using head_first", value)
    return "head_first"


def _native_rendezvous_port_span(runtime: "RuntimePlugin", recipe=None, overrides=None) -> int:
    """Read :meth:`RuntimePlugin.native_rendezvous_port_span` safely."""
    hook = getattr(runtime, "native_rendezvous_port_span", None)
    if callable(hook):
        value = _call_native_hook(hook, recipe, overrides)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        if value is not None and not hasattr(value, "assert_called"):
            logger.warning("Ignoring invalid rendezvous port span %r; using 1", value)
    return 1


# ---------------------------------------------------------------------------
# Container launch
# ---------------------------------------------------------------------------


def launch_containers_parallel(
    ctx: ClusterContext,
    containers: list[tuple[str, str]],
    executor: Executor,
    comm_env: ClusterCommEnv | None,
    extra_docker_opts: list[str] | None = None,
    *,
    runtime: RuntimePlugin | None = None,
    recipe: Recipe | None = None,
    container_ranks: dict[str, int] | None = None,
) -> int:
    """Launch sleep-infinity containers in parallel.

    Each host receives ``comm_env.get_env(host)`` for its docker ``-e``
    block, so heterogeneous management interfaces (e.g. wired on the
    head, wifi on a worker) each see the right ``*_SOCKET_IFNAME``
    values instead of the head's interface being broadcast cluster-wide.

    When *runtime* and *recipe* are provided, each container is tagged
    with the canonical sparkrun label set via
    :meth:`Executor.workload_labels_for_cluster` so ``docker ps --filter
    "label=sparkrun.intent_id=<x>"`` becomes a working discovery
    surface.  Per-container rank can be supplied via *container_ranks*
    (keyed by container name); when absent the rank label is omitted
    for that container.

    Returns 0 on success, 1 on first failure.
    """
    from sparkrun.orchestration.ssh import resolve_parallel_cap, run_remote_script

    with ThreadPoolExecutor(max_workers=resolve_parallel_cap(len(containers), _config_ssh_cap(ctx.config))) as pool:
        futures = {}
        for host, cname in containers:
            host_nccl_env = comm_env.get_env(host) if comm_env else None
            # Runtime-specific per-host env finalization (e.g. vLLM mirrors
            # NODE_IP into VLLM_HOST_IP so the message-queue advertise address
            # follows the pinned init network, not the default route).
            if runtime is not None and host_nccl_env is not None:
                host_nccl_env = runtime.finalize_host_comm_env(host_nccl_env)
            rank = (container_ranks or {}).get(cname)
            sparkrun_labels = executor.workload_labels_for_cluster(
                cluster_id=ctx.cluster_id,
                recipe=recipe,
                runtime=runtime,
                rank=rank,
                placement=ctx.placement,
                host=host,
            )
            script = executor.for_host(host).generate_launch_script(
                image=ctx.image_for_host(host),
                container_name=cname,
                command="sleep infinity",
                env=ctx.env_for_host(host),
                volumes=ctx.volumes,
                nccl_env=host_nccl_env,
                extra_docker_opts=extra_docker_opts,
                sparkrun_labels=sparkrun_labels or None,
            )
            future = _operation_submit(
                pool,
                run_remote_script,
                host,
                script,
                timeout=120,
                dry_run=ctx.dry_run,
                **ctx.ssh_kwargs,
            )
            futures[future] = (host, cname)

        for future in as_completed(futures):
            host, cname = futures[future]
            result = future.result()
            if not result.success and not ctx.dry_run:
                logger.error("Failed to launch container %s on %s: %s", cname, host, excerpt(result.stderr, 200))
                from sparkrun.orchestration.launch_diagnostics import log_launch_failure_hint

                # Passed the full stderr, not the truncated copy above: a CDI
                # error can arrive past 200 characters, and a hint that depends
                # on where the message happened to be cut is worse than none.
                log_launch_failure_hint(logger, result.stderr)
                return 1

    return 0


# ---------------------------------------------------------------------------
# Pre-serve hooks
# ---------------------------------------------------------------------------


def run_pre_serve_hooks(
    runtime: RuntimePlugin,
    ctx: ClusterContext,
    hosts_containers: list[tuple[str, str]],
    recipe: Recipe | None,
    overrides: dict[str, Any] | None,
    trust: bool = False,
    cache_dir: str | None = None,
    *,
    runtime_setup: bool = True,
) -> None:
    """Build config chain and invoke runtime._pre_serve.

    *trust* controls whether the pre_exec confirmation prompt is
    suppressed (see :meth:`RuntimePlugin._pre_serve`).

    *cache_dir* is the effective HuggingFace cache directory on remote
    hosts, threaded from the launcher so disk-space failure messages
    show the correct path.

    ``runtime_setup=False`` runs only generic recipe hooks, for runtimes
    whose cluster path already performed its own pre-serve setup.
    """
    from sparkrun.orchestration.hooks import build_hook_launch_context, hook_launch_scope

    config_chain = recipe.build_config_chain(overrides) if recipe else None
    hook_context = build_hook_launch_context(
        ctx.hosts,
        config_chain,
        recipe=recipe,
        runtime=runtime.runtime_name,
        cluster_id=ctx.cluster_id,
        runtime_cache=ctx.runtime_cache,
        volumes=ctx.volumes,
    )
    with hook_launch_scope(hook_context):
        if runtime_setup:
            pre_serve = runtime._pre_serve
        else:
            from sparkrun.runtimes.base import RuntimePlugin

            pre_serve = RuntimePlugin._pre_serve.__get__(runtime)
        pre_serve(
            hosts_containers,
            ctx.ssh_kwargs,
            ctx.dry_run,
            recipe=recipe,
            config_chain=config_chain,
            trust=trust,
            cache_dir=cache_dir,
        )


# ---------------------------------------------------------------------------
# Exec helpers
# ---------------------------------------------------------------------------


def exec_serve_on_container(
    ctx: ClusterContext,
    executor: Executor,
    host: str,
    container_name: str,
    command: str,
    *,
    detached: bool = True,
    sparkrun_labels: dict[str, str] | None = None,
) -> int:
    """Generate and run an exec-serve script on a container.

    *sparkrun_labels* is forwarded to
    :meth:`Executor.generate_exec_serve_script`.  For Docker this is a
    no-op (labels live on the parent container created by
    ``launch_containers_parallel``); for K8s the Pod is created here,
    so labels must flow through.

    Returns 0 on success, 1 on failure.
    """
    from sparkrun.orchestration.ssh import run_remote_script

    script = executor.for_host(host).generate_exec_serve_script(
        container_name=container_name,
        serve_command=command,
        env=ctx.env_for_host(host),
        detached=detached,
        sparkrun_labels=sparkrun_labels or None,
    )
    result = run_remote_script(
        host,
        script,
        timeout=60,
        dry_run=ctx.dry_run,
        **ctx.ssh_kwargs,
    )
    if not result.success and not ctx.dry_run:
        logger.error("Failed to exec serve on %s (%s, rc=%d):", host, container_name, result.returncode)
        for line in (result.stderr or "").rstrip().splitlines():
            logger.error("  %s", line)
        return 1
    return 0


# ---------------------------------------------------------------------------
# Full native cluster orchestration
# ---------------------------------------------------------------------------


def _attach_foreground(runtime: RuntimePlugin, ctx: ClusterContext, follow: bool) -> None:
    """Block until interrupted, optionally following logs. Stop cluster on exit."""
    from sparkrun.core.coordination import release_reservations
    from sparkrun.orchestration.foreground import ForegroundInstances

    executor = runtime._resolve_executor()
    head = runtime.get_head_container_name(ctx.cluster_id, is_solo=False)
    ranked = head == executor.node_container_name(ctx.cluster_id, 0)
    containers = [(ctx.hosts[0], head)] + [
        (host, executor.node_container_name(ctx.cluster_id, rank) if ranked else executor.container_name(ctx.cluster_id, "worker"))
        for rank, host in enumerate(ctx.hosts[1:], start=1)
    ]
    instances = ForegroundInstances.capture(executor, containers, ctx.ssh_kwargs, config=ctx.config)

    # The cluster is up; what follows only watches it. Holding the launch's
    # host reservation through the wait refused every other run on these
    # hosts, and an unclean exit left a dead-owner claim behind for good.
    release_reservations()
    logger.info("Foreground mode: press Ctrl+C to stop cluster.")
    try:
        if follow:
            runtime.follow_logs(ctx.hosts, cluster_id=ctx.cluster_id, config=ctx.config)
        else:
            threading.Event().wait()
    except KeyboardInterrupt:
        logger.info("\nInterrupted. Stopping cluster '%s'...", ctx.cluster_id)
    finally:
        instances.cleanup()


def run_native_cluster(
    runtime: RuntimePlugin,
    ctx: ClusterContext,
    recipe: Recipe,
    overrides: dict[str, Any] | None = None,
    *,
    comm_env: ClusterCommEnv | None = None,
    ib_ip_map: dict[str, str] | None = None,
    ib_iface_map: dict[str, str] | None = None,
    init_port: int = 25000,
    skip_keys: set[str] | frozenset[str] = frozenset(),
    banner_title: str = "Native Cluster Launcher",
    port_label: str = "Init Port",
    node_label: str = "node",
    detached: bool = True,
    follow: bool = True,
    progress=None,
    extra_docker_opts: list[str] | None = None,
    backends: "dict[str, BackendBundle] | None" = None,
    trust: bool = False,
    cache_dir: str | None = None,
) -> int:
    """Orchestrate a multi-node native cluster.

    Shared by SGLang and vLLM distributed.  Uses the two-phase launch
    pattern (sleep infinity + exec) so that ``_pre_serve`` hooks run
    between container startup and serve execution.

    Steps:
        1. Clean up existing containers on all hosts.
        2. Detect InfiniBand on all hosts (parallel).
        3. Detect head node IP.
        4. Launch ALL containers with ``sleep infinity``.
        5. Run pre-serve hooks (pre_exec) on all containers.
        6. Exec head serve command, wait for init port.
        7. Exec worker serve commands in parallel.
    """
    from sparkrun.orchestration.primitives import wait_for_port
    from sparkrun.orchestration.ssh import (
        run_remote_script,
        start_log_capture,
        stop_log_capture,
    )

    if recipe is None:
        raise ValueError("Native cluster launch requires a recipe")
    overrides = overrides if overrides is not None else {}
    executor = runtime._resolve_executor()

    if progress:
        progress.begin_runtime_steps(7)

    # Step 1: Cleanup
    t0 = time.monotonic()
    if progress:
        progress.step("Cleaning up existing containers")
    else:
        logger.info("Step 1/7: Cleaning up existing containers for cluster '%s'...", ctx.cluster_id)
    cleanup_ranked_containers(ctx, executor)
    logger.info("Step 1/7: Cleanup done (%.1fs)", time.monotonic() - t0)

    # Step 2: InfiniBand detection also resolves IB/CX7 IPs used as a
    # fallback when workers cannot reach the management init address.
    t0 = time.monotonic()
    if progress:
        progress.step("Detecting InfiniBand")
    else:
        logger.info("Step 2/7: InfiniBand detection...")
    comm_env, ib_ip_map, ib_iface_map = detect_ib_with_ips(ctx, comm_env, ib_ip_map, backends=backends, ib_iface_map=ib_iface_map)
    logger.info("Step 2/7: IB step done (%.1fs)", time.monotonic() - t0)

    # Step 3: Detect head node IP
    t0 = time.monotonic()
    if progress:
        progress.step("Detecting head node IP")
    else:
        logger.info("Step 3/7: Detecting head node IP on %s...", ctx.head_host)
    try:
        head_ip = detect_head_ip(ctx)
    except RuntimeError as e:
        logger.error("%s", e)
        return 1

    # Substitute loopback entries (e.g. ``127.0.0.1`` from cluster config)
    # with routable IPs so NCCL / torch-distributed master addresses are
    # never broadcast as loopback to remote workers.
    resolved_hosts = resolve_hosts_for_init(ctx, head_ip)

    # Do full reachability check to ensure that the head IP is reachable from all hosts.
    from sparkrun.runtimes._init_network import (
        InitNetworkCandidates,
        init_address_map,
        remap_placement_addresses,
        select_init_network,
    )

    init_selection = select_init_network(
        ctx,
        InitNetworkCandidates.from_resolved(head_ip, resolved_hosts, ib_ip_map),
    )
    head_ip = init_selection.head_ip
    resolved_hosts = list(init_selection.hosts)

    # The scheduler's placement still carries cluster-config host identifiers
    # (``127.0.0.1`` for the control machine's own node).  Runtimes resolve
    # ``--master-addr`` from placement *before* the resolved host list, so the
    # placement handed to command generation must speak the selected init
    # network too — otherwise workers are told to rendezvous on their own
    # loopback.  Address-only view: never used for SSH targeting.
    init_placement = remap_placement_addresses(ctx.placement, init_address_map(ctx.hosts, init_selection))

    # When init falls back to the fabric, the management/default-route
    # interface is the one that is unreachable — re-pin the per-host comm env
    # (NODE_IP + socket-interface names) onto the fabric so control traffic
    # follows the same network as the rendezvous address.  Runtime-specific
    # advertise vars (e.g. vLLM's VLLM_HOST_IP) mirror NODE_IP downstream via
    # RuntimePlugin.finalize_host_comm_env at container-launch time.
    if init_selection.network == "ib":
        from sparkrun.orchestration.infiniband import pin_comm_env_to_ib

        comm_env = pin_comm_env_to_ib(comm_env, ctx.hosts, ib_ip_map, ib_iface_map)

    # log after revised head_ip and resolved_hosts are finalized
    logger.info("  Head IP: %s", head_ip)
    logger.info("Step 3/7: IP detection done (%.1fs)", time.monotonic() - t0)
    if resolved_hosts != ctx.hosts:
        logger.info("  Resolved init hosts: %s", resolved_hosts)

    # Does this launch have a rendezvous the workers must not race?  A pure
    # data-parallel launch is N standalone servers: nothing binds the init port,
    # so probing for one and gating on it below would burn the whole readiness
    # budget and then report a healthy head as dead (issue #284).
    gate_port = runtime.native_rendezvous_port(
        recipe,
        overrides,
        num_nodes=ctx.num_nodes,
        init_port=init_port,
    )

    # Auto-detect available init port(s)
    start_order = _native_start_order(runtime, recipe, overrides)
    if gate_port is not None:
        port_span = _native_rendezvous_port_span(runtime, recipe, overrides)
        if port_span > 1:
            init_port = find_port_range(ctx, ctx.head_host, init_port, port_span)
        else:
            init_port = find_port(ctx, ctx.head_host, init_port)
        gate_port = init_port

    # Print banner after finalizing ports
    runtime._print_cluster_banner(
        banner_title,
        ctx.hosts,
        ctx.image,
        ctx.cluster_id,
        {port_label: init_port} if gate_port is not None else {},
        ctx.dry_run,
        images_by_node=ctx.images_by_node,
    )

    # Generate per-node commands
    head_command = runtime.generate_node_command(
        recipe=recipe,
        overrides=overrides,
        head_ip=head_ip,
        num_nodes=ctx.num_nodes,
        node_rank=0,
        init_port=init_port,
        skip_keys=skip_keys,
        hosts=resolved_hosts,
        placement=init_placement,
    )
    logger.info("Serve command (head, rank 0):")
    for line in head_command.strip().splitlines():
        logger.info("  %s", line)

    # Step 4: Launch ALL containers with sleep infinity
    t0 = time.monotonic()
    if progress:
        progress.step("Launching containers")
    else:
        logger.info("Step 4/7: Launching containers with sleep infinity on all %d host(s)...", ctx.num_nodes)

    all_nodes: list[tuple[str, int, str]] = []
    for rank, host in enumerate(ctx.hosts):
        all_nodes.append((host, rank, executor.node_container_name(ctx.cluster_id, rank)))

    containers = [(host, cname) for host, _rank, cname in all_nodes]
    container_ranks = {cname: rank for _host, rank, cname in all_nodes}
    combined_docker_opts = (runtime.get_extra_docker_opts() or []) + (extra_docker_opts or [])
    rc = launch_containers_parallel(
        ctx,
        containers,
        executor,
        comm_env,
        extra_docker_opts=combined_docker_opts or None,
        runtime=runtime,
        recipe=recipe,
        container_ranks=container_ranks,
    )
    if rc != 0:
        return rc
    logger.info("Step 4/7: All containers launched (%.1fs)", time.monotonic() - t0)

    # Step 5: Pre-serve hooks
    t0 = time.monotonic()
    if progress:
        progress.step("Running pre-serve hooks")
    else:
        logger.info("Step 5/7: Running pre-serve hooks...")
    hosts_containers = [(host, cname) for host, _rank, cname in all_nodes]
    run_pre_serve_hooks(runtime, ctx, hosts_containers, recipe, overrides, trust=trust, cache_dir=cache_dir)
    logger.info("Step 5/7: Pre-serve hooks done (%.1fs)", time.monotonic() - t0)

    # Steps 6-7: start rank 0 and the workers in the runtime's declared order.
    #
    # The historical contract is head-first: rank 0 opens the rendezvous
    # store, the gate waits for it, then the workers join.  A runtime may
    # declare "workers_first" instead (TensorFold's follower ranks must be
    # listening before the serving rank starts); in that order the head-port
    # gate is deliberately not probed — the engine owns the join — and the
    # launcher's budgeted endpoint watcher owns readiness afterwards.
    head_container = all_nodes[0][2]
    workers_first = start_order == "workers_first"
    head_step = "Step 7/7" if workers_first else "Step 6/7"
    worker_step = "Step 6/7" if workers_first else "Step 7/7"

    def _exec_head() -> int:
        t0 = time.monotonic()
        if progress:
            progress.step("Starting head node serve")
        else:
            logger.info("%s: Executing serve command on head node (rank 0) %s...", head_step, ctx.head_host)
        head_sparkrun_labels = executor.workload_labels_for_cluster(
            cluster_id=ctx.cluster_id,
            recipe=recipe,
            runtime=runtime,
            rank=0,
            placement=ctx.placement,
            host=ctx.head_host,
        )
        head_exec_script = executor.generate_exec_serve_script(
            container_name=head_container,
            serve_command=head_command,
            env=ctx.env_for_host(ctx.head_host),
            detached=True,
            sparkrun_labels=head_sparkrun_labels or None,
        )
        head_result = run_remote_script(
            ctx.head_host,
            head_exec_script,
            timeout=60,
            dry_run=ctx.dry_run,
            **ctx.ssh_kwargs,
        )
        if not head_result.success and not ctx.dry_run:
            logger.error("Failed to exec serve on head node %s (rc=%d):", ctx.head_host, head_result.returncode)
            for line in (head_result.stderr or "").rstrip().splitlines():
                logger.error("  %s", line)
            if head_result.stdout:
                logger.error("Head node stdout:")
                for line in head_result.stdout.rstrip().splitlines():
                    logger.error("  %s", line)
            cleanup_after_failure(ctx, executor, reason="head serve exec failed")
            return 1
        logger.info("%s: Head serve command started (%.1fs)", head_step, time.monotonic() - t0)
        return 0

    def _wait_for_head_gate() -> int:
        t0 = time.monotonic()
        if gate_port is None:
            logger.info(
                "%s: Head %s started; no rendezvous to wait for (independent replicas) (%.1fs)",
                head_step,
                node_label,
                time.monotonic() - t0,
            )
            return 0
        if ctx.dry_run:
            logger.info("%s: [dry-run] Would wait for %s %d", head_step, port_label.lower(), init_port)
            return 0
        logger.info("  Waiting for head node %s %s:%d...", port_label.lower(), ctx.head_host, gate_port)

        log_proc = start_log_capture(ctx.head_host, head_container, ctx.ssh_kwargs)
        try:
            ready = wait_for_port(
                ctx.head_host,
                gate_port,
                max_retries=60,
                retry_interval=2,
                ssh_kwargs=ctx.ssh_kwargs,
                dry_run=ctx.dry_run,
                container_name=head_container,
            )
        finally:
            captured = stop_log_capture(log_proc)

        if not ready:
            logger.error("Head node failed to become ready on %s.", ctx.head_host)
            if captured:
                logger.error("Container logs for %s:", head_container)
                for line in captured[-150:]:
                    logger.error("  %s", line)
            # `start_log_capture` uses `docker logs -f`, which is blind to the
            # serve process's redirected output file. Always emit the real log
            # so the user sees the actual error, not just sleep-infinity stdio.
            dump_serve_log(ctx.head_host, head_container, ctx.ssh_kwargs, dry_run=ctx.dry_run, executor=executor)
            cleanup_after_failure(ctx, executor, reason="head node did not become ready")
            return 1
        logger.info("%s: Head node ready (%.1fs)", head_step, time.monotonic() - t0)
        return 0

    def _exec_workers() -> int:
        t0 = time.monotonic()
        if ctx.worker_hosts:
            if progress:
                progress.step("Starting worker nodes")
            else:
                logger.info(
                    "%s: Executing serve on %d worker node(s) on %s...",
                    worker_step,
                    len(ctx.worker_hosts),
                    ", ".join(ctx.worker_hosts),
                )
            from sparkrun.orchestration.ssh import resolve_parallel_cap

            with ThreadPoolExecutor(max_workers=resolve_parallel_cap(len(ctx.worker_hosts), _config_ssh_cap(ctx.config))) as pool:
                futures = {}
                for i, host in enumerate(ctx.worker_hosts):
                    rank = i + 1
                    worker_command = runtime.generate_node_command(
                        recipe=recipe,
                        overrides=overrides,
                        head_ip=head_ip,
                        num_nodes=ctx.num_nodes,
                        node_rank=rank,
                        init_port=init_port,
                        skip_keys=skip_keys,
                        hosts=resolved_hosts,
                        placement=init_placement,
                    )
                    worker_container = all_nodes[rank][2]
                    worker_sparkrun_labels = executor.workload_labels_for_cluster(
                        cluster_id=ctx.cluster_id,
                        recipe=recipe,
                        runtime=runtime,
                        rank=rank,
                        placement=ctx.placement,
                        host=host,
                    )
                    worker_exec_script = executor.for_host(host).generate_exec_serve_script(
                        container_name=worker_container,
                        serve_command=worker_command,
                        env=ctx.env_for_host(host),
                        detached=True,
                        sparkrun_labels=worker_sparkrun_labels or None,
                    )
                    future = _operation_submit(
                        pool,
                        run_remote_script,
                        host,
                        worker_exec_script,
                        timeout=60,
                        dry_run=ctx.dry_run,
                        **ctx.ssh_kwargs,
                    )
                    futures[future] = (host, rank)

                worker_failures: list[tuple[str, int, Any]] = []
                for future in as_completed(futures):
                    host, rank = futures[future]
                    result = future.result()
                    if not result.success and not ctx.dry_run:
                        worker_failures.append((host, rank, result))

                if worker_failures:
                    for host, rank, result in worker_failures:
                        logger.error(
                            "Worker rank %d on %s failed to exec serve (rc=%d):",
                            rank,
                            host,
                            result.returncode,
                        )
                        for line in (result.stderr or "").rstrip().splitlines():
                            logger.error("  %s", line)
                    cleanup_after_failure(
                        ctx,
                        executor,
                        reason=f"{len(worker_failures)} worker(s) failed serve exec",
                    )
                    return 1

            if not progress:
                logger.info("%s: Workers launched (%.1fs)", worker_step, time.monotonic() - t0)
        else:
            if progress:
                progress.step("Starting worker nodes")
                progress.detail("  No worker hosts, skipping")
            else:
                logger.info("%s: No worker hosts, skipping", worker_step)
        return 0

    if workers_first:
        logger.info("Native start order: workers-first (rank 0 starts last; the head-port gate is not used)")
        rc = _exec_workers()
        if rc != 0:
            return rc
        rc = _exec_head()
        if rc != 0:
            return rc
        logger.info("Workers started before rank 0; the launcher watches the serve endpoint for readiness")
    else:
        rc = _exec_head()
        if rc != 0:
            return rc
        rc = _wait_for_head_gate()
        if rc != 0:
            return rc
        rc = _exec_workers()
        if rc != 0:
            return rc

    runtime._print_connection_info(ctx.hosts, ctx.cluster_id, per_node_logs=True)

    if not detached and not ctx.dry_run:
        _attach_foreground(runtime, ctx, follow)

    return 0
