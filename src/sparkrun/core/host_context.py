"""Resolve which hosts a command targets, and the cluster they came from.

Console-free: the CLI (``cli._common.resolve_host_context``) and the public
API (``api.resolve_target``) both call :func:`resolve_host_context_core` and
render its errors their own way, so a frontend plugin resolves ``--hosts`` /
``--hosts-file`` / ``--cluster`` / the default cluster exactly as core
commands do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sparkrun.core.cluster_manager import ResolvedClusterConfig

if TYPE_CHECKING:
    from sparkrun.core.cluster_manager import ClusterDefinition, ClusterManager

__all__ = [
    "ClusterUnreadable",
    "HostContext",
    "NoHostsResolved",
    "TargetResolutionError",
    "UnknownCluster",
    "resolve_host_context_core",
]


class TargetResolutionError(ValueError):
    """The hosts/cluster selection could not be resolved."""


class UnknownCluster(TargetResolutionError):
    """A named cluster does not exist."""

    def __init__(self, name: str, available: list[str]):
        self.name = name
        self.available = tuple(available)
        listed = ", ".join(available) if available else "none defined (see: sparkrun cluster create)"
        super().__init__("Cluster '%s' not found. Available clusters: %s" % (name, listed))


class ClusterUnreadable(TargetResolutionError):
    """A cluster exists but its definition cannot be loaded."""

    def __init__(self, name: str, cause: Exception):
        self.name = name
        super().__init__("Cannot load cluster '%s': %s" % (name, cause))


class NoHostsResolved(TargetResolutionError):
    """Nothing named any hosts: no flags, no default cluster, no default hosts."""

    def __init__(self):
        super().__init__("No hosts specified. Use --hosts or configure defaults.")


@dataclass(frozen=True)
class HostContext:
    """Resolved hosts, the cluster manager, and the cluster they came from.

    :attr:`cluster_name` is the *effective* cluster: the one named with
    ``--cluster`` or, when no hosts were supplied explicitly, the default
    cluster (``sparkrun cluster set-default``) that
    :func:`sparkrun.core.hosts.resolve_hosts` took the host list from.

    **A command that forwards a resolved host list to an ``api.*`` entry
    point must pass this name, not the raw ``--cluster`` option.**
    ``api._resolve.resolve_cluster`` short-circuits to an *anonymous*
    ``ClusterDefinition`` as soon as an explicit host list is given without a
    cluster, so ``cluster=None`` silently drops the default cluster's
    executor pin, ``executor_config`` (incl. ``pid_dir``), ``hosts_hardware``
    and transport — the sweep then runs against the wrong substrate with no
    error.
    """

    host_list: list[str]
    cluster_mgr: ClusterManager
    cluster: ResolvedClusterConfig
    source: str = "config"
    """Which link of the host-resolution chain supplied :attr:`host_list` —
    one of ``hosts`` / ``hosts-file`` / ``cluster`` / ``default-cluster`` /
    ``config``.  Commands report it so a user can tell *what* they are looking
    at when they named nothing."""
    cluster_def: ClusterDefinition | None = None
    """The effective cluster's loaded definition (``None`` when hosts are
    unattached).  What a launch forwards as ``cluster=``: unlike the name it
    carries per-host hardware, executor, transport and offline settings, and
    it is loaded once here instead of by each command."""

    @property
    def cluster_name(self) -> str | None:
        """The effective cluster name, or ``None`` when hosts are unattached."""
        return self.cluster.name or None

    @property
    def ssh_user(self) -> str | None:
        """The effective cluster's SSH user, when it names one."""
        return self.cluster.user or None

    def describe(self) -> str:
        """One-line "what am I looking at?" banner for command output."""
        n = "%d host(s)" % len(self.host_list)
        if self.source == "cluster":
            return "Cluster: %s — %s" % (self.cluster_name, n)
        if self.source == "default-cluster":
            from sparkrun.core.cluster_manager import DEFAULT_CLUSTER_ENV

            origin = "default, from %s" % DEFAULT_CLUSTER_ENV if self.cluster_mgr.default_override() == self.cluster_name else "default"
            return "Cluster: %s (%s) — %s" % (self.cluster_name, origin, n)
        if self.source == "hosts":
            return "Hosts: %s (--hosts)" % n
        if self.source == "hosts-file":
            return "Hosts: %s (--hosts-file)" % n
        return "Hosts: %s (config default_hosts)" % n


def _check_cluster_exists(cluster_mgr: ClusterManager, cluster_name: str) -> None:
    from sparkrun.core.cluster_manager import ClusterError

    try:
        cluster_mgr.get(cluster_name)
    except ClusterError:
        raise UnknownCluster(cluster_name, sorted(c.name for c in cluster_mgr.list_clusters())) from None


def _load_cluster(cluster_mgr: ClusterManager, name: str) -> ClusterDefinition:
    from yaml import YAMLError
    from sparkrun.core.cluster_manager import ClusterError

    try:
        return cluster_mgr.get(name)
    except (ClusterError, OSError, ValueError, TypeError, YAMLError) as exc:
        raise ClusterUnreadable(name, exc) from None


def resolve_host_context_core(
    hosts: str | list[str] | tuple[str, ...] | None,
    hosts_file: str | None,
    cluster_name: str | None,
    *,
    cluster_mgr: ClusterManager,
    default_hosts: list[str] | None,
) -> HostContext:
    """Resolve hosts *and* the cluster they came from.

    Raises :class:`UnknownCluster` for a named cluster that does not exist
    (``resolve_hosts`` alone only warns and falls through to the default
    cluster, so a typo would silently target a different cluster),
    :class:`ClusterUnreadable` for a definition that cannot be loaded, and
    :class:`NoHostsResolved` when nothing names any host.
    """
    from sparkrun.core.hosts import resolve_hosts

    if isinstance(hosts, (list, tuple)):
        hosts = ",".join(hosts)
    if cluster_name:
        _check_cluster_exists(cluster_mgr, cluster_name)
    # The effective cluster: the named one, else (when no hosts were given) the
    # default.  ``get_default`` already drops a default naming a deleted
    # cluster, so one that exists but cannot be read is an error here — not a
    # silent fall-through to an anonymous host list that loses its user,
    # executor and transport.
    explicit_hosts = bool(hosts or hosts_file)
    effective_name = cluster_name or (None if explicit_hosts else cluster_mgr.get_default())
    cluster_def = _load_cluster(cluster_mgr, effective_name) if effective_name else None
    host_list = resolve_hosts(
        hosts=hosts,
        hosts_file=hosts_file,
        cluster_name=cluster_name,
        cluster_manager=cluster_mgr,
        config_default_hosts=default_hosts,
    )
    if not host_list:
        raise NoHostsResolved()
    # Explicit hosts suppress the cluster's transfer defaults, as
    # resolve_cluster_config does.
    if cluster_def is not None:
        cluster_cfg = ResolvedClusterConfig.from_definition(cluster_def, include_transfer=not explicit_hosts)
    else:
        cluster_cfg = ResolvedClusterConfig()

    if hosts:
        source = "hosts"
    elif hosts_file:
        source = "hosts-file"
    elif cluster_name:
        source = "cluster"
    elif cluster_cfg.name:
        source = "default-cluster"
    else:
        source = "config"
    return HostContext(host_list=host_list, cluster_mgr=cluster_mgr, cluster=cluster_cfg, source=source, cluster_def=cluster_def)
