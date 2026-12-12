"""Public contract for interactive frontends (the monitor UI plugin, GUIs).

A frontend needs to target hosts the way core commands do, describe recipes
and jobs, and present runtime logs, without importing CLI or core internals
that change between releases. Everything here is console-free: no Click, no
terminal I/O, errors are :class:`~sparkrun.api.SparkrunError` subclasses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sparkrun.api._errors import SparkrunError

if TYPE_CHECKING:
    from sparkrun.api._models import JobInfo
    from sparkrun.core.context import SparkrunContext
    from sparkrun.core.host_context import HostContext
    from sparkrun.core.log_vocabulary import LogVocabulary
    from sparkrun.core.recipe import Recipe

__all__ = [
    "InvalidTarget",
    "MonitorUIUnavailable",
    "describe_untrusted_hooks",
    "get_job",
    "load_recipe",
    "log_vocabularies",
    "resolve_monitor_backend",
    "resolve_target",
    "run_monitor_ui",
    "runtime_display_name",
    "runtime_family",
]


class InvalidTarget(SparkrunError):
    """The hosts/cluster selection could not be resolved (unknown cluster, no hosts)."""


class MonitorUIUnavailable(SparkrunError):
    """No plugin has registered an interactive monitor UI."""


def _sctx(sctx):
    from sparkrun.api._context import resolve_sctx

    return resolve_sctx(sctx)


def resolve_target(
    hosts: str | list[str] | tuple[str, ...] | None = None,
    hosts_file: str | None = None,
    cluster: str | None = None,
    *,
    sctx: SparkrunContext | None = None,
) -> HostContext:
    """Resolve ``--hosts`` / ``--hosts-file`` / ``--cluster`` / defaults like core commands.

    Returns a :class:`HostContext`: the host list, the *effective* cluster
    (named, or the default when no hosts were given), its loaded definition
    (``cluster_def``, which carries the cluster's SSH user, executor,
    transport and hardware), and ``source`` / ``describe()`` saying where the
    hosts came from. Forward ``cluster_def`` (or ``cluster_name``) to other
    ``api`` calls, never a bare host list: see :class:`HostContext`.

    Unlike the CLI, this never mutates configuration; read
    ``HostContext.ssh_user`` instead.

    Raises:
        InvalidTarget: The named cluster does not exist or cannot be read, or
            nothing names any host.
    """
    from sparkrun.core.host_context import TargetResolutionError, resolve_host_context_core

    sctx = _sctx(sctx)
    try:
        return resolve_host_context_core(
            hosts,
            hosts_file,
            cluster,
            cluster_mgr=sctx.cluster_manager,
            default_hosts=sctx.config.default_hosts,
        )
    except TargetResolutionError as exc:
        raise InvalidTarget(str(exc)) from exc


def resolve_monitor_backend(backend: str | None = None, *, sctx: SparkrunContext | None = None) -> str:
    """The telemetry backend a monitor uses: *backend*, else configuration, else ``bash``."""
    sctx = _sctx(sctx)
    return (backend or sctx.config.monitor_backend or "bash").lower()


def run_monitor_ui(
    target: HostContext,
    *,
    interval: int = 2,
    backend: str | None = None,
    sctx: SparkrunContext | None = None,
) -> None:
    """Run the registered interactive monitor UI against *target* until it exits.

    Opens one live monitoring session for the UI and closes it on return or
    failure; the UI must not open another. Both ``sparkrun cluster monitor``
    and a plugin's own command (``sparkrun tui``) go through here, so the two
    cannot target or sample differently.

    Raises:
        MonitorUIUnavailable: No plugin registered a UI
            (``sparkrun.plugins.register_monitor_ui``).
    """
    import sparkrun.api as api
    from sparkrun.core.monitor_ui import MonitorUIContext, registered_monitor_ui

    run_ui = registered_monitor_ui()
    if run_ui is None:
        raise MonitorUIUnavailable("No interactive monitor UI is registered; enable a plugin that provides one (e.g. tui).")
    if type(interval) is not int or interval < 1:
        raise ValueError("interval must be a positive integer number of seconds")
    sctx = _sctx(sctx)
    session = api.open_live_monitor(
        list(target.host_list),
        cluster=target.cluster_def if target.cluster_def is not None else target.cluster_name,
        interval=interval,
        backend=resolve_monitor_backend(backend, sctx=sctx),
        sctx=sctx,
    )
    try:
        run_ui(
            MonitorUIContext(
                session=session,
                hosts=tuple(target.host_list),
                interval=interval,
                cache_dir=str(sctx.config.cache_dir),
                cluster=target.cluster_name,
                sctx=sctx,
            )
        )
    finally:
        session.close()


def log_vocabularies(*, sctx: SparkrunContext | None = None) -> dict[str, LogVocabulary]:
    """Every enabled runtime's :class:`LogVocabulary`, keyed by runtime name and alias.

    Iteration order is registration order, canonical names first; a frontend
    sniffing an unknown line tries signatures in this order. An alias never
    displaces a canonical name. A runtime whose ``log_vocabulary()`` raises is
    skipped rather than breaking every log view.
    """
    import logging

    from sparkrun.core.bootstrap import get_runtime, list_runtimes

    sctx = _sctx(sctx)
    v = getattr(sctx, "variables", None)
    canonical: dict[str, LogVocabulary] = {}
    for name in list_runtimes(v):
        try:
            vocabulary = get_runtime(name, v).log_vocabulary()
        except Exception:  # noqa: BLE001 - one plugin's bug must not blank every log view
            logging.getLogger(__name__).debug("Runtime %s failed to describe its logs", name, exc_info=True)
            continue
        if vocabulary is not None:
            canonical[name] = vocabulary
    result = dict(canonical)
    for vocabulary in canonical.values():
        for alias in vocabulary.aliases:
            result.setdefault(alias, vocabulary)
    return result


def runtime_family(name: str, *, sctx: SparkrunContext | None = None) -> str:
    """The runtime's engine family (``vllm`` for vllm-ray/vllm-distributed/eugr-vllm).

    Falls back to the display name for a runtime that is unknown or disabled
    here, so a catalog of recipes for engines this install lacks stays
    browsable.
    """
    from sparkrun.core.bootstrap import get_runtime

    lowered = name.lower()
    try:
        return get_runtime(lowered, getattr(_sctx(sctx), "variables", None)).get_family().lower() or lowered
    except Exception:  # noqa: BLE001 - unknown/disabled runtimes still have a name to show
        return runtime_display_name(lowered)


def runtime_display_name(name: str) -> str:
    """Human display name for a runtime (``llama-cpp`` -> ``llama.cpp``)."""
    from sparkrun.utils.runtime_display import RUNTIME_DISPLAY

    return RUNTIME_DISPLAY.get(name, name)


def load_recipe(
    ref: str | Recipe,
    *,
    overrides: dict[str, Any] | None = None,
    offline: bool = False,
    sctx: SparkrunContext | None = None,
) -> Recipe:
    """Load a recipe by name, ``@registry/name``, path or URL, as ``run`` would.

    Raises:
        RecipeNotFound: Nothing by that name in any enabled registry or path.
    """
    from sparkrun.api._resolve import resolve_recipe

    return resolve_recipe(ref, sctx=_sctx(sctx), overrides=overrides, offline=offline)


def describe_untrusted_hooks(
    recipe: Recipe,
    *,
    label: str | None = None,
    hooks: dict[str, Any] | None = None,
    sctx: SparkrunContext | None = None,
) -> str | None:
    """The trust prompt ``sparkrun run`` shows for *recipe*, or ``None`` when none is needed.

    Lists the hooks ``api.run`` would refuse without ``RunOptions(trust=True)``
    and the container-isolation overrides that trusting the recipe also
    authorizes. A frontend shows this verbatim so its consent screen says
    exactly what the CLI's does. Pass *hooks* when they were already computed
    with :func:`untrusted_hooks`, so the text describes what was gated.
    """
    import logging

    from sparkrun.api._run import untrusted_hooks
    from sparkrun.core.launcher import recipe_isolation_overrides
    from sparkrun.utils.text import format_hook_summary

    if hooks is None:
        hooks = untrusted_hooks(recipe, sctx=sctx)
    if not hooks:
        return None
    shown: str = label or getattr(recipe, "qualified_name", None) or getattr(recipe, "name", None) or "recipe"
    try:
        isolation = recipe_isolation_overrides(recipe)
    except Exception:  # noqa: BLE001 - disclosure must not break the prompt; say what it could not list
        logging.getLogger(__name__).debug("Could not list isolation overrides for %s", shown, exc_info=True)
        isolation = ["Could not list this recipe's container-isolation overrides; trusting it allows any it declares."]
    return format_hook_summary(shown, hooks, isolation=isolation)


def get_job(workload_id: str, *, cache_dir: str | None = None, sctx: SparkrunContext | None = None) -> JobInfo | None:
    """The recorded job for *workload_id*, or ``None`` when nothing is recorded.

    The same shape :func:`sparkrun.api.list_jobs` returns, read from one file
    instead of scanning the cache. ``JobInfo.metadata`` carries the full record
    (model, tensor parallelism, port, …).
    """
    from pathlib import Path

    from sparkrun.api._jobs import _job_info_from_file
    from sparkrun.orchestration.job_metadata import _filename_digest, _resolve_cache_dir

    root = _resolve_cache_dir(cache_dir, sctx)
    path = Path(root) / "jobs" / ("%s.yaml" % _filename_digest(workload_id))
    if not path.is_file():
        return None
    return _job_info_from_file(path)
