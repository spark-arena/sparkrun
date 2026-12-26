"""Job and cluster metadata storage.

Persists cluster_id → recipe mapping in ``~/.cache/sparkrun/jobs/`` so
``cluster status`` and other commands can display recipe info for
running clusters.

Identifier model
----------------

A *cluster_id* identifies a single workload execution and is the stable
reference returned by ``sparkrun.api.run``. It is split into two pieces
so load-aware schedulers (whose placement decisions are not reproducible
from CLI inputs alone) can still recover workloads at stop / logs time:

* ``intent_id`` — deterministic :data:`INTENT_ID_LEN`-char hex derived
  from ``recipe.runtime`` + ``recipe.model`` + port + served-model-name +
  every non-default parallelism dimension.  **Hosts are not hashed**, so
  the same recipe + parallelism + port always produces the same
  ``intent_id`` regardless of which hosts the scheduler picked.
* ``placement_token`` — :data:`PLACEMENT_TOKEN_LEN`-char hex
  (``secrets.token_hex(PLACEMENT_TOKEN_BYTES)``) generated at launch
  time to disambiguate multiple parallel deployments of the same
  intent.

The composite ``cluster_id = "sparkrun_" + intent_id + "_" + placement_token``
has two ``_`` separators (after ``sparkrun`` and after intent_id).

Separately, :func:`derive_recipe_fingerprint` digests a recipe's full *serve
configuration*.  It is **not** part of the cluster_id: the intent_id stays
narrow on purpose so lookup paths keep matching a live workload, while
consumers that must tell differently-configured workloads apart (benchmark
identity) hash the fingerprint alongside it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING, Optional

import yaml

from sparkrun.core.application_profile import get_application_profile, resource_name
from sparkrun.core.ownership import owns_metadata, assert_resource_namespace

if TYPE_CHECKING:
    from sparkrun.core.status_observation import RunningSnapshot
    from sparkrun.orchestration.executors._base import Executor
    from sparkrun.core.backend_select import BackendBundle
    from sparkrun.core.context import SparkrunContext
    from sparkrun.core.recipe import Recipe
    from sparkrun.runtimes.base import RuntimePlugin

logger = logging.getLogger(__name__)


@dataclass
class JobStatus:
    """Result of checking whether a sparkrun job is running."""

    running: bool
    cluster_id: str
    healthy: bool | None = None  # None = not checked
    metadata: dict | None = None
    container_statuses: dict[str, bool] = field(default_factory=dict)
    hosts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the job status to a JSON-serializable dictionary."""
        from dataclasses import asdict

        result = asdict(self)
        if self.metadata:
            result["recipe"] = self.metadata.get("recipe")
        return result


def check_job_running(
    *,
    cluster_id: str | None = None,
    recipe: "Recipe | None" = None,
    hosts: list[str] | None = None,
    overrides: dict | None = None,
    ssh_kwargs: dict | None = None,
    cache_dir: str | None = None,
    check_http_models: bool = False,
    port: int | None = None,
    host_hardware: dict | None = None,
) -> JobStatus:
    """Check whether a sparkrun job is currently running.

    Resolves the cluster_id (from params or recipe+hosts), checks head-node
    containers for liveness, and optionally performs an HTTP health check.

    Args:
        cluster_id: Explicit cluster ID.  If not given, generated from
            *recipe*, *hosts*, and *overrides*.
        recipe: Recipe object (used to generate cluster_id if not given).
            This convenience covers default user-independent host placement;
            pass the returned cluster_id for local/user-scoped or native jobs.
        hosts: Host list.  Falls back to job metadata if not provided.
        overrides: Recipe overrides (port, served_model_name, etc.).
        ssh_kwargs: SSH connection parameters.
        cache_dir: Cache directory for job metadata lookup.
        check_http_models: When True and container is running, probe the
            ``/v1/models`` endpoint.
        port: Explicit port for health checks.  Falls back to metadata
            then default 8000.
        host_hardware: The cluster's saved per-host inventory
            (``ClusterDefinition.hosts_hardware``), as ``api.status`` passes
            it.  Without it the executor falls back to
            ``resolve_hardware()``, which raises under a
            ``require-metadata`` application profile.

    Returns:
        :class:`JobStatus` with liveness and optional health info.
    """
    from sparkrun.orchestration.executor import resolve_executor

    # Resolve cluster_id
    if cluster_id is None:
        if recipe is None or hosts is None:
            raise ValueError("Either cluster_id or both recipe and hosts must be provided")
        cluster_id = derive_cluster_id(recipe, hosts, overrides=overrides)

    # Load metadata
    meta = load_job_metadata(cluster_id, cache_dir=cache_dir)

    # Metadata supplies hosts only when the caller omitted them. No evidence
    # means no query; malformed evidence must not silently select another host.
    resolved_hosts = hosts if hosts is not None else (meta.get("hosts") if meta else None)
    if resolved_hosts is None:
        return JobStatus(running=False, cluster_id=cluster_id, metadata=meta, hosts=[])
    if not isinstance(resolved_hosts, (list, tuple)) or any(not isinstance(host, str) or not host.strip() for host in resolved_hosts):
        raise ValueError("Job hosts must be a sequence of non-empty host names")
    hosts = list(resolved_hosts)
    if not hosts:
        return JobStatus(running=False, cluster_id=cluster_id, metadata=meta, hosts=[])

    head_host = hosts[0]
    is_solo = len(hosts) == 1

    # Determine candidate container names on the head host (preserved for
    # backward-compatible ``container_statuses`` shape).
    candidates: list[str] = []
    if is_solo:
        candidates.append("%s_solo" % cluster_id)
    else:
        # Native distributed: node_0; Ray: head
        candidates.append("%s_node_0" % cluster_id)
        candidates.append("%s_head" % cluster_id)

    # Source liveness from the executor's canonical introspection path
    # (``executor.query_status``) rather than per-container ``docker
    # inspect`` probes.  Use metadata-derived overrides so we query via
    # the same executor that launched the workload — mirrors what
    # ``api.stop`` / ``api.logs`` do.
    from sparkrun.core._executor_destination import job_ssh_kwargs, metadata_executor_overrides

    cli_overrides = metadata_executor_overrides(meta)
    executor = resolve_executor(
        cli_overrides=cli_overrides,
        rootless=False,
        auto_user=False,
    )
    ssh_kwargs = job_ssh_kwargs(executor.resolve_target(dry_run=True), meta, ssh_kwargs, explicit_user="ssh_user" in (ssh_kwargs or {}))
    status_snapshot = executor.query_status(hosts, ssh_kwargs=ssh_kwargs, host_hardware=host_hardware)

    running = cluster_id in status_snapshot.running_cluster_ids()

    # Reconstruct the legacy ``container_statuses`` dict shape.  We can't
    # recover exact container *names* from a ``RunningWorkload`` (which
    # carries docker IDs, not names), so we mark every candidate name
    # uniformly based on whether the cluster has any workload on the
    # head host.
    head_occupancy = status_snapshot.for_host(head_host)
    cluster_on_head = False
    if head_occupancy is not None:
        cluster_on_head = any(w.cluster_id == cluster_id for w in head_occupancy.workloads)

    container_statuses: dict[str, bool] = {name: cluster_on_head for name in candidates}

    # Optional health check
    healthy: bool | None = None
    if check_http_models and running:
        from sparkrun.orchestration.primitives import wait_for_healthy

        effective_port = port or (meta.get("port") if meta else None) or 8000
        url = "http://%s:%d/v1/models" % (head_host, effective_port)
        healthy = wait_for_healthy(url, max_retries=1, retry_interval=0, max_consecutive_refused=2)

    return JobStatus(
        running=running,
        cluster_id=cluster_id,
        healthy=healthy,
        metadata=meta,
        container_statuses=container_statuses,
        hosts=hosts,
    )


def _resolve_override(key: str, overrides: dict | None, defaults: dict | None):
    """Resolve a value from overrides -> recipe defaults."""
    val = overrides.get(key) if overrides else None
    if val is None and defaults:
        val = defaults.get(key)
    return val


# Cluster-id format constants.  The composite cluster_id is
# "sparkrun_<intent_id>_<placement_token>" where intent_id is
# :data:`INTENT_ID_LEN` hex chars (sha256 prefix) and placement_token is
# :data:`PLACEMENT_TOKEN_LEN` hex chars
# (``secrets.token_hex(PLACEMENT_TOKEN_BYTES)``).
INTENT_ID_LEN = 16
PLACEMENT_TOKEN_BYTES = 6  # secrets.token_hex(PLACEMENT_TOKEN_BYTES) → PLACEMENT_TOKEN_LEN hex chars
PLACEMENT_TOKEN_LEN = PLACEMENT_TOKEN_BYTES * 2
# Length of the serve-configuration digest from :func:`derive_recipe_fingerprint`.
# Not part of the cluster_id — it identifies *configuration*, not a workload.
RECIPE_FINGERPRINT_LEN = 12

_INTENT_ID_RE = re.compile(r"^[0-9a-f]{%d}$" % INTENT_ID_LEN)
_PLACEMENT_TOKEN_RE = re.compile(r"^[0-9a-f]{%d}$" % PLACEMENT_TOKEN_LEN)
_NEW_CLUSTER_ID_RE = re.compile(r"^[a-z][a-z0-9-]{0,47}_([0-9a-f]{%d})_([0-9a-f]{%d})$" % (INTENT_ID_LEN, PLACEMENT_TOKEN_LEN))
# Canonical container name: ``sparkrun_<intent>_<placement>[_<role>]``.
# Used by every consumer that splits container names into (cluster_id, role):
# the Docker/local executors' ``query_status`` (the status source),
# ``cluster_manager.classify_cluster_status``, the cluster monitor TUI.
_CONTAINER_NAME_RE = re.compile(
    r"^(?P<namespace>[a-z][a-z0-9-]{0,47})_(?P<intent>[0-9a-f]{%d})_(?P<placement>[0-9a-f]{%d})(?:_(?P<role>.+))?$"
    % (INTENT_ID_LEN, PLACEMENT_TOKEN_LEN)
)


def generate_intent_id(recipe: "Recipe", overrides: dict | None = None) -> str:
    """Deterministic :data:`INTENT_ID_LEN`-char hex *intent* identifier (no ``sparkrun_`` prefix).

    Hashes ``recipe.runtime`` + ``recipe.model`` + ``recipe.container`` + port
    + served-model-name + every non-default parallelism dimension in
    :data:`sparkrun.core.parallelism.PARALLELISM_KEYS` (tp, pp, dp, ep,
    cp).  Hosts are **not** hashed — same recipe + parallelism + port
    always yields the same intent_id regardless of scheduler placement.

    The container image is included because the intent_id is not only a
    discovery key: ``api.run`` treats a matching intent as *this launch's own
    workload*, subtracting it from the occupancy snapshot and then evicting
    it.  Two recipes serving the same model on the same port through
    different images — say a stable build and a nightly — are different
    workloads a user will reasonably want side by side, and without the image
    in the hash, launching the second silently destroyed the first.  (``--image``
    writes through to ``recipe.container``, so an image override is covered.)

    It remains deliberately narrow otherwise: serve arguments are *not*
    hashed, so ``stop`` / ``status`` / ``logs`` keep finding a live workload
    after a relaunch that only tweaked a flag.  Callers that must distinguish
    those hash :func:`derive_recipe_fingerprint` alongside this.

    Use :func:`generate_cluster_id` to compose this with a fresh
    placement token at launch time.
    """
    from sparkrun.core.parallelism import PARALLELISM_KEYS

    port = _resolve_override("port", overrides, recipe.defaults)
    served_name = _resolve_override("served_model_name", overrides, recipe.defaults)

    parts: list[str] = [recipe.runtime, recipe.model]
    # Empty/unset container (recipe relies on the runtime's default image)
    # contributes nothing, so recipes that predate an explicit container keep
    # hashing as before rather than all colliding on a placeholder.
    # The *declared* image: a matched `overrides:` container is hardware-
    # dependent, and `stop` / `logs` recompute this without applying overrides.
    container = getattr(recipe, "declared_container", None) or getattr(recipe, "container", None)
    if container:
        parts.append("image=%s" % container)
    # Per-machine images (``containers:``) participate for the same reason the
    # single image does: the intent is the *destroy* key, and two recipes that
    # differ only in one machine's tuned image are workloads a user runs side by
    # side.  The **declared** map is hashed, never the placement-resolved one —
    # the intent must not change when the scheduler picks a different host
    # subset, or `stop` / `logs` / `--ensure` stop matching their own workload.
    # Appended only when non-empty, so every recipe predating this feature
    # hashes byte-identically and no running workload is orphaned.
    for host, img in sorted((e["host"], e["image"]) for e in getattr(recipe, "containers", None) or ()):
        parts.append("image@%s=%s" % (host, img))
    # Override images, *declared* (the ImagePlan.declared rule): a recipe whose
    # sm_120 hosts run a different image is a different workload from one that
    # never does, but which one a launch resolved to must not move the intent.
    # Appended only when present, so recipes without them hash as before.
    if not getattr(recipe, "_cli_image", False):
        for override in getattr(recipe, "overrides", None) or ():
            if override.container:
                parts.append("image@when:%s=%s" % (json.dumps(override.when, sort_keys=True, default=str), override.container))
    if port is not None:
        parts.append("port=%s" % port)
    if served_name is not None:
        parts.append("name=%s" % served_name)

    # Include every non-default parallelism dimension in the hash so
    # configs that differ only in dp/ep/cp also get distinct intent IDs.
    # Iterating PARALLELISM_KEYS keeps this in lockstep with
    # save_job_metadata (single source of truth for parallelism dims).
    for long_key, short_key in PARALLELISM_KEYS:
        val = _resolve_override(long_key, overrides, recipe.defaults)
        if val is not None and int(val) != 1:
            parts.append("%s=%s" % (short_key, int(val)))

    key = "\0".join(parts)
    return hashlib.sha256(key.encode()).hexdigest()[:INTENT_ID_LEN]


def derive_recipe_fingerprint(recipe: "Recipe", overrides: dict | None = None) -> str:
    """Deterministic :data:`RECIPE_FINGERPRINT_LEN`-char hex digest of a recipe's *serve configuration*.

    The provenance peer of :func:`generate_intent_id`.  The intent_id answers
    "which served endpoint is this?" and is deliberately narrow so ``stop`` /
    ``status`` / ``logs`` keep finding a live workload across relaunches; this
    answers "what exactly is being served?", so two recipes that share an
    intent — same runtime, model, port, parallelism — but differ in a serve
    argument (e.g. ``--max-num-batched-tokens``, ``--speculative-config``) are
    distinguishable.  Consumers that must not conflate differently-configured
    workloads hash this *alongside* the intent_id rather than widening the
    intent_id itself (see
    :func:`sparkrun.benchmarking.run_state.derive_benchmark_id`).

    Hashes **declared** configuration only:

    * the intent_id (runtime, model, port, served-model-name, parallelism)
    * the resolved config chain — recipe ``defaults`` layered with *overrides*,
      i.e. the serve-argument surface
    * ``container``, ``command``, ``env``, ``model_revision``,
      ``runtime_version``, ``layout``, ``min_nodes`` / ``max_nodes``.
      ``command`` matters on its own: a serve flag hardcoded into the command
      template (rather than declared under ``defaults``) never reaches the
      config chain, so hashing the template is what catches it.
    * ``mods`` and ``runtime_config`` — the latter absorbs unknown top-level
      keys such as v1 ``build_args``, which change the image that gets built
    * plugin-owned top-level recipe items, using each plugin's canonical
      export representation
    * the recipe's *declared* ``pre_exec`` / ``post_exec`` / ``post_commands``,
      read from the raw recipe so runtime- and builder-injected hooks don't
      move the digest (v1 ``mods`` are injected into ``pre_exec`` during
      resolution, which is why they are hashed from the declared list above)

    Deliberately excluded, so the digest stays stable across relaunches of the
    same logical workload: hosts and placement, resolved container digests /
    pinned image SHAs, and ``metadata`` — the latter carries provenance plus
    *auto-detected* model facts that a HuggingFace probe writes back into
    ``recipe.metadata`` mid-run, so hashing it would make the digest depend on
    network reachability.
    """

    def _val(value: Any) -> str:
        # Canonical per-value encoding: sorts nested mapping keys (so a dict
        # value's insertion order can't move the digest) while preserving list
        # order (hook and arg sequence are semantically significant).
        return json.dumps(value, sort_keys=True, default=str)

    parts: list[str] = [generate_intent_id(recipe, overrides=overrides)]

    # Declared config: matched `overrides:` layers are placement-dependent; the
    # declared block itself is hashed below.
    config_chain = recipe.build_config_chain(overrides, declared=True)
    for key in sorted(config_chain.keys()):
        # ``Recipe.build_config_chain`` injects the top-level model revision as
        # a command-template variable.  The fingerprint already records
        # ``recipe.model_revision`` below, and the injected helper was added
        # after published ColdSnap artifact tags began using this digest.
        # Elide only that implicit duplicate so adding template support does
        # not invalidate existing artifact references.  A revision explicitly
        # declared in defaults or supplied as an override remains part of the
        # config-chain surface because it can change the rendered command.
        if key == "model_revision" and key not in getattr(recipe, "declared_defaults", recipe.defaults) and key not in (overrides or {}):
            continue
        parts.append("%s=%s" % (key, _val(config_chain.get(key))))

    declared_attrs = {"container": "declared_container", "env": "declared_env"}
    for attr in (
        "container",
        "command",
        "model_revision",
        "runtime_version",
        "min_nodes",
        "max_nodes",
        "env",
        "mods",
        "runtime_config",
    ):
        value = getattr(recipe, declared_attrs.get(attr, attr), None)
        if value is None and attr in declared_attrs:
            value = getattr(recipe, attr, None)
        if attr == "env":
            from sparkrun.core.env_templates import canonical_env

            export_env = getattr(recipe, "export_env", None)
            value = export_env() if callable(export_env) else canonical_env(value or {}, getattr(recipe, "_cli_env_keys", ()))
        parts.append("%s=%s" % (attr, _val(value)))

    recipe_layout = getattr(recipe, "layout", None)
    layout = recipe_layout.to_dict() if recipe_layout is not None else None
    parts.append("layout=%s" % _val(layout))

    # Per-machine images, appended only when declared.  Kept out of the attr
    # loop above on purpose: an unconditional ``containers=[]`` part would move
    # the digest for every existing recipe, invalidating recorded benchmark
    # identities and the TRT-LLM autotuner cache filenames that embed it.
    declared_images = getattr(recipe, "containers", None) or []
    if declared_images:
        parts.append("containers=%s" % _val(sorted((e["host"], e["image"]) for e in declared_images)))

    # The declared `overrides:` block, appended only when present (existing
    # recipes hash byte-identically). What matched is not hashed: that is a
    # property of the hosts, not of the recipe.
    declared_overrides = getattr(recipe, "overrides", None) or []
    if declared_overrides:
        parts.append("overrides=%s" % _val([o.to_dict() for o in declared_overrides]))

    # Declared hooks only — ``recipe.pre_exec`` and friends are extended in
    # place by v1 mods / builders during resolution (see core/mods.py), and
    # those additions are resolved artifacts, not declared configuration.
    raw = getattr(recipe, "_raw", None) or {}
    for hook in ("pre_exec", "post_exec", "post_commands"):
        parts.append("%s=%s" % (hook, _val(raw.get(hook) or [])))

    # Registered items contribute canonical configuration by default. Plugins
    # may mark passive annotations as identity-neutral; saved state preserves
    # that policy even when the plugin is no longer available.
    export_items = getattr(recipe, "export_plugin_items", None)
    if export_items is not None:
        for name, value in sorted(export_items(fingerprint_only=True).items()):
            parts.append("plugin:%s=%s" % (name, _val(value)))

    key = "\0".join(parts)
    return hashlib.sha256(key.encode()).hexdigest()[:RECIPE_FINGERPRINT_LEN]


def generate_placement_token() -> str:
    """Generate a fresh placement token (:data:`PLACEMENT_TOKEN_LEN`-char hex string).

    Each launch gets its own token so multiple parallel deployments of
    the same intent on different host sets are distinguishable.  Format
    is ``secrets.token_hex(PLACEMENT_TOKEN_BYTES)``.
    """
    return secrets.token_hex(PLACEMENT_TOKEN_BYTES)


def derive_placement_token_from_hosts(hosts: "list[str] | tuple[str, ...]", *, destination: dict | None = None) -> str:
    """Deterministic placement_token derived from a host set.

    Used by lookup-style call sites (status / stop / logs / ensure)
    that need a stable cluster_id from a ``(recipe, hosts)`` pair
    without consulting a launcher.  Hosts are sorted before hashing so
    ordering does not affect the result. Provider planners also pass a normalized
    destination scope; omitting it preserves existing host-only identifiers.
    """
    host_key = "\0".join(sorted(str(h) for h in hosts))
    if destination:
        host_key += "\0destination=" + json.dumps(destination, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(host_key.encode()).hexdigest()[:PLACEMENT_TOKEN_LEN]


def derive_cluster_id(recipe: "Recipe", hosts: "list[str] | tuple[str, ...]", overrides: dict | None = None) -> str:
    """Deterministic cluster_id from ``(recipe, hosts)``.

    Convenience for lookup paths: composes :func:`generate_intent_id`
    with :func:`derive_placement_token_from_hosts` so callers that need
    the "same recipe + hosts → same cluster_id" lookup semantics don't
    have to repeat the derivation themselves. This helper covers host-only
    deterministic placement for default user-independent destinations. Local
    and native provider plans include their destination;
    status-aware schedulers use random tokens. Use the returned run ID or live
    intent discovery for those cases.
    """
    intent_id = generate_intent_id(recipe, overrides=overrides)
    placement_token = derive_placement_token_from_hosts(hosts)
    return generate_cluster_id(intent_id, placement_token)


def generate_cluster_id(intent_id: str, placement_token: str) -> str:
    """Compose a sparkrun cluster identifier from *intent_id* and *placement_token*.

    Returns ``"sparkrun_<intent_id>_<placement_token>"``.  Both inputs
    are validated against :data:`INTENT_ID_LEN` / :data:`PLACEMENT_TOKEN_LEN`;
    malformed values raise :class:`ValueError`.
    """
    if not isinstance(intent_id, str) or not _INTENT_ID_RE.fullmatch(intent_id):
        raise ValueError("intent_id must be %d hex chars, got %r" % (INTENT_ID_LEN, intent_id))
    if not isinstance(placement_token, str) or not _PLACEMENT_TOKEN_RE.fullmatch(placement_token):
        raise ValueError("placement_token must be %d hex chars, got %r" % (PLACEMENT_TOKEN_LEN, placement_token))
    return "%s_%s_%s" % (get_application_profile().resource_namespace, intent_id, placement_token)


def parse_cluster_id(cluster_id: str) -> tuple[str, str]:
    """Decompose *cluster_id* into ``(intent_id, placement_token)``.

    Accepts only the canonical
    ``sparkrun_<intent_id>_<placement_token>`` form (with hex segments
    of length :data:`INTENT_ID_LEN` / :data:`PLACEMENT_TOKEN_LEN`).
    Raises :class:`ValueError` for anything else.
    """
    m = _NEW_CLUSTER_ID_RE.match(cluster_id)
    if m:
        return m.group(1), m.group(2)
    raise ValueError("Not a sparkrun cluster_id: %r" % cluster_id)


def is_cluster_id(cluster_id: str) -> bool:
    """``True`` when *cluster_id* parses as the canonical sparkrun format."""
    return _NEW_CLUSTER_ID_RE.fullmatch(cluster_id) is not None


def parse_container_name(name: str) -> tuple[str, str] | None:
    """Decompose a container name into ``(cluster_id, role)``.

    Accepts the canonical
    ``sparkrun_<intent_id>_<placement_token>[_<role>]`` form, plus the
    ``..._solo`` shorthand for single-container launches.  Returns
    ``None`` for names that don't parse so callers can keep an
    "unknown" branch without try/except.

    The ``cluster_id`` returned is the full
    ``sparkrun_<intent>_<placement>`` — distinct workloads of the same
    recipe replay (same intent, different placement token) parse to
    distinct cluster_ids.
    """
    if name.startswith("sparkrun_") and name.endswith("_solo"):
        return (name.removesuffix("_solo"), "solo")
    m = _CONTAINER_NAME_RE.match(name)
    if m is None:
        return None
    cluster_id = "%s_%s_%s" % (m.group("namespace"), m.group("intent"), m.group("placement"))
    role = m.group("role") or "?"
    return (cluster_id, role)


def save_job_metadata(
    cluster_id: str,
    recipe: "Recipe",
    hosts: list[str],
    overrides: dict | None = None,
    cache_dir: str | None = None,
    ib_ip_map: dict[str, str] | None = None,
    mgmt_ip_map: dict[str, str] | None = None,
    recipe_ref: str | None = None,
    runtime_info: dict[str, str] | None = None,
    container_image: Optional[str] = None,
    container_images: "list[str] | tuple[str, ...] | None" = None,
    container_digest: str | None = None,
    runtime: "RuntimePlugin | None" = None,
    backends: "dict[str, BackendBundle] | None" = None,
    *,
    serving_port: int | None = None,
    recipe_fingerprint: str | None = None,
    owner: str | None = None,
    cluster_name: str | None = None,
    ssh_user: str | None = None,
    executor: "Executor | None" = None,
    executor_overrides: dict | None = None,
    native_resource: dict | None = None,
    placement=None,
    model_cache_claims: list[dict] | None = None,
    sctx: "SparkrunContext | None" = None,
) -> None:
    """Persist job metadata so ``cluster status`` can display recipe info.

    Writes a small YAML file to ``{cache_dir}/jobs/{digest}.yaml`` where
    *digest* is the portion of *cluster_id* after the ``sparkrun_``
    prefix.

    Args:
        serving_port: Actual resolved serving port, including an implicit default
            or an automatically assigned port. Recorded as endpoint evidence,
            separately from the caller's requested overrides.
        executor: Resolved executor, including its effective connection settings.
            When supplied, takes precedence over recipe executor settings.
        executor_overrides: The caller's own executor layer (CLI ``-o`` executor
            keys, ``--executor``), kept apart from the resolved ``executor_config``
            so an export bakes what was asked for, not every resolved layer.
        native_resource: Executor-owned reference for controller-managed workloads.
            Persisted separately from portable identity; interpreted only by the executor.
        backends: Per-host backend bundles resolved by the launcher.
            Persisted as ``{host: {vendor, backend}}`` so ``stop``/``logs``
            can recover the collective backend without re-probing.
        recipe_fingerprint: Pre-computed :func:`derive_recipe_fingerprint`
            digest to persist verbatim.  **Callers that need the digest to
            match a value they computed themselves must pass it**: by the time
            the launcher saves metadata it has already folded platform
            runtime-flag defaults into ``recipe.defaults``
            (:func:`sparkrun.core.launcher.resolve_platform_runtime_flags`),
            so deriving here would digest a *host-dependent* recipe that no
            caller can reproduce without probing the same hardware.
        owner: Opaque tag naming the component that created this job (e.g. an
            automated supervisor).  Lets it distinguish workloads it launched
            from identically-configured ones a human started, and refuse to
            tear the latter down.  ``None`` omits the key, which every
            pre-existing job also reads as.
        cluster_name: Name of the cluster this workload was launched on
            (empty / ``None`` for an anonymous ``--hosts`` launch).  It is
            the job's durable *connection* identity: ``stop`` / ``logs``
            addressed by cluster_id resolve hosts from ``hosts`` above and
            so name no cluster, which left them on an anonymous definition
            carrying no SSH user, no executor pin and no transport — the
            teardown then ran as the control node's login and reported
            success while the workload kept serving (issue #277).
        ssh_user: The SSH user this launch actually connected as.  The
            fallback for when the recorded cluster can no longer be
            resolved (renamed, deleted, or a different control node), and
            the only identity an anonymous launch has.  Omitted when the
            launch fell through to the ssh client's own default, so
            "recorded" always means "we know", never "we guessed".
        sctx: Optional shared :class:`SparkrunContext`.  When provided
            (and *cache_dir* is unset) ``sctx.config.cache_dir`` is the
            cache root.
    """
    cache_dir = _resolve_cache_dir(cache_dir, sctx)

    digest = _filename_digest(cluster_id)
    jobs_dir = Path(cache_dir) / "jobs"
    existing = jobs_dir / f"{digest}.yaml"
    previous = load_job_metadata(cluster_id, cache_dir=cache_dir) if existing.exists() else None
    if existing.exists() and previous is None:
        raise ValueError("Refusing to replace metadata owned by another distribution: %s" % existing)
    # A relaunch under the same cluster_id replaces the earlier containers by
    # name without stopping them, so the earlier launch's cache claims are
    # never released by anything but this record's eventual ``stop``. Dropping
    # them here orphans them on the hosts for good.
    model_cache_claims = _merge_claims((previous or {}).get("model_cache_claims"), model_cache_claims)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    # Metadata can carry the resolved upstream API key (see below), so keep the
    # directory owner-only.  Best-effort: a pre-existing dir from an older
    # sparkrun is also tightened here.
    try:
        os.chmod(jobs_dir, 0o700)
    except OSError:
        logger.debug("Could not chmod 0700 %s", jobs_dir, exc_info=True)

    from sparkrun.core.parallelism import PARALLELISM_KEYS

    # Stamp the metadata with the producing sparkrun version so future
    # readers can detect schema/cluster-id format drift and migrate or
    # warn appropriately.  See ``load_job_metadata`` for the read side.
    try:
        from sparkrun import __version__ as _sparkrun_version
    except Exception:
        _sparkrun_version = "unknown"

    # Decompose cluster_id so callers can index by intent_id /
    # placement_token without re-parsing.  Any non-canonical cluster_id
    # is a caller bug; let the :class:`ValueError` from
    # :func:`parse_cluster_id` propagate.
    intent_id_meta, placement_token_meta = parse_cluster_id(cluster_id)

    from sparkrun.core.application_identity import get_controller_identity

    controller = sctx.controller_identity if sctx is not None else get_controller_identity()
    meta: dict = {
        "controller": controller.to_dict(),
        "sparkrun_version": _sparkrun_version,
        "distribution": get_application_profile().id,
        "resource_namespace": get_application_profile().resource_namespace,
        "cluster_id": cluster_id,
        "recipe": recipe.qualified_name,
        # Deriving here is the fallback for callers that do not pass one; see
        # the argument's docstring for why the launcher must.
        "recipe_fingerprint": recipe_fingerprint or derive_recipe_fingerprint(recipe, overrides),
        "model": recipe.model,
        "runtime": recipe.runtime,
        "hosts": hosts,
        "intent_id": intent_id_meta,
        # Launch time, so consumers can order jobs by recency.  The read side
        # (``api.list_jobs``) has always looked for this key; nothing wrote it,
        # so every job's ``started_at`` was ``None`` and the documented
        # "most recent first" ordering silently degraded to alphabetical by
        # cluster_id.  Recorded here rather than derived from file mtime
        # because mtime is only a proxy — a rewrite (relaunch of the same
        # cluster_id, a backup restore, an rsync of the cache) moves it.
        "started_at": time.time(),
        "placement_token": placement_token_meta,
    }
    if model_cache_claims:
        meta["model_cache_claims"] = model_cache_claims
    if placement is not None:
        from sparkrun.core.allocations import allocations_for_host
        from dataclasses import asdict

        meta["gpu_allocations"] = {host: [asdict(a) for a in allocations_for_host(placement, host)] for host in hosts}
    if recipe_ref:
        meta["recipe_ref"] = recipe_ref
    # Omitted rather than written empty: the read side must be able to tell
    # "nobody claimed this job" from "written before sparkrun recorded owners".
    if owner:
        meta["owner"] = owner

    # How to reach this job again.  ``hosts`` records *where* it runs; these
    # record *as what* — see the argument docs above.  Both are omitted when
    # unknown rather than written empty, so the read side can tell "anonymous
    # launch" from "launched before sparkrun recorded this".
    if cluster_name:
        meta["cluster"] = str(cluster_name)
    if ssh_user:
        meta["ssh_user"] = str(ssh_user)

    # Store all parallelism values (not just tensor_parallel)
    for long_key, _ in PARALLELISM_KEYS:
        val = _resolve_override(long_key, overrides, recipe.defaults)
        if val is not None:
            meta[long_key] = int(val)
    # Persist the factual endpoint even when the recipe omitted its port. Keep
    # it separate from portable overrides and declarative workload identity.
    port = serving_port
    if port is None and overrides:
        port = overrides.get("port")
    if port is None and recipe.defaults:
        port = recipe.defaults.get("port")
    if port is not None:
        meta["port"] = int(port)

    serving_bind = _resolve_override("host", overrides, recipe.defaults)
    if serving_bind is not None:
        meta["serving_bind_host"] = str(serving_bind)

    # Persist served_model_name for proxy discovery.  The command-template
    # fallback matters here as much as in the benchmark: the proxy *routes* on
    # this name, so a recipe that hardcodes --served-model-name in command:
    # would be advertised (and proxied) under the model id the server rejects.
    served_name = None
    if overrides:
        served_name = overrides.get("served_model_name")
    if served_name is None and recipe.defaults:
        served_name = recipe.defaults.get("served_model_name")
    if served_name is None:
        from sparkrun.core.recipe import extract_served_model_name_from_command

        served_name = extract_served_model_name_from_command(getattr(recipe, "command", None))
    if served_name is not None:
        meta["served_model_name"] = str(served_name)

    # Resolve upstream API key via the runtime plugin so proxy discovery
    # can authenticate to the inference endpoint.  Runtimes that don't
    # support api-keys return None from resolve_api_key().
    if runtime is not None:
        try:
            api_key = runtime.resolve_api_key(recipe, overrides)
        except Exception:
            logger.debug("resolve_api_key failed for %s", cluster_id, exc_info=True)
            api_key = None
        if api_key:
            meta["api_key"] = str(api_key)

    if ib_ip_map:
        meta["ib_ip_map"] = ib_ip_map
    if mgmt_ip_map:
        meta["mgmt_ip_map"] = mgmt_ip_map
    if runtime_info:
        meta["runtime_info"] = runtime_info
    if container_image:
        meta["effective_container_image"] = container_image
    # Per-node images, aligned with ``hosts``.  Recorded alongside — never
    # instead of — the scalar above: proxy discovery, ``logs`` and the desktop
    # sidecar all read ``effective_container_image``, and repurposing it into a
    # list would break every one of them.  The scalar stays the head's image.
    if container_images:
        meta["effective_container_images"] = [str(i) for i in container_images]
    if container_digest:
        # Offline launches record what actually ran for an unpinned tag: the
        # resident image's registry digest, when one is known.
        meta["effective_container_digest"] = str(container_digest)

    # Persist per-host backend bundle so stop/logs can recover collective
    # backend selection without re-probing hardware.  Schema:
    #   backends: { host: { vendor, backend } }
    if backends:
        meta["backends"] = {
            host: {"vendor": bundle.accelerator_vendor, "backend": bundle.collective.name} for host, bundle in backends.items()
        }

    # Persist executor selection so stop/logs can reproduce the same
    # executor (Docker vs experimental local) without re-running the
    # launcher's resolution logic.
    executor_selector = recipe.executor or ""
    if executor_selector:
        meta["executor"] = executor_selector
    recipe_exec_cfg = recipe.executor_config
    if isinstance(recipe_exec_cfg, dict) and recipe_exec_cfg:
        meta["executor_config"] = dict(recipe_exec_cfg)

    if executor is not None:
        from dataclasses import asdict

        meta["executor"] = executor.executor_name
        meta["executor_config"] = asdict(executor.config)
        target = executor.resolve_target(dry_run=True)
        meta["executor_destination_key"] = target.destination_key
        meta["executor_user_scoped"] = target.user_scoped
    if executor_overrides:
        meta["executor_overrides"] = dict(executor_overrides)
    if native_resource is not None:
        meta["native_resource"] = dict(native_resource)

    # Full overrides dict for export reconstruction
    if overrides:
        meta["overrides"] = dict(overrides)

    # Serialize full recipe state for faithful export reconstruction.
    try:
        meta["recipe_state"] = recipe.__getstate__()
    except Exception:
        logger.debug("Failed to serialize recipe state for %s", cluster_id, exc_info=True)

    meta_path = jobs_dir / f"{digest}.yaml"
    # Serialize first and atomically replace the owner-only record. A failed
    # serialization/write must leave the previous authoritative record intact.
    from sparkrun.utils.fs import atomic_private_write

    atomic_private_write(meta_path, yaml.safe_dump(meta, default_flow_style=False))
    logger.debug("Saved job metadata to %s", meta_path)


def _merge_claims(previous, current):
    merged = []
    for ref in [*(previous or ()), *(current or ())]:
        if ref not in merged:
            merged.append(ref)
    return merged


def forget_model_cache_claims(cluster_id: str, refs, cache_dir: str | None = None, *, sctx: "SparkrunContext | None" = None) -> None:
    """Drop already-released claim *refs* from a job record, keeping everything else.

    ``save_job_metadata`` carries earlier claims forward, so a released ref left
    in the record would make every later stop target its host again.
    """
    cache_dir = _resolve_cache_dir(cache_dir, sctx)
    meta = load_job_metadata(cluster_id, cache_dir=cache_dir)
    if not meta or not meta.get("model_cache_claims"):
        return
    kept = [ref for ref in meta["model_cache_claims"] if ref not in refs]
    if len(kept) == len(meta["model_cache_claims"]):
        return
    if kept:
        meta["model_cache_claims"] = kept
    else:
        del meta["model_cache_claims"]
    from sparkrun.utils.fs import atomic_private_write

    atomic_private_write(Path(cache_dir) / "jobs" / f"{_filename_digest(cluster_id)}.yaml", yaml.safe_dump(meta, default_flow_style=False))


def remove_job_metadata(
    cluster_id: str,
    cache_dir: str | None = None,
    *,
    sctx: "SparkrunContext | None" = None,
) -> None:
    """Delete the cached job metadata file for a cluster_id.

    No-op if the file does not exist.  When *cache_dir* is unset, the
    cache root is resolved from the supplied or current application configuration without initializing plugins.
    """
    cache_dir = _resolve_cache_dir(cache_dir, sctx)
    digest = _filename_digest(cluster_id)
    meta_path = Path(cache_dir) / "jobs" / f"{digest}.yaml"
    if meta_path.exists() and _is_foreign_job_metadata(meta_path, cluster_id):
        # Another distribution's record; not ours to delete.
        return
    meta_path.unlink(missing_ok=True)
    logger.debug("Removed job metadata %s", meta_path)


def _is_foreign_job_metadata(meta_path: Path, cluster_id: str) -> bool:
    """Whether *meta_path* positively reads as another distribution's record.

    ``load_job_metadata`` returns ``None`` both for a foreign-owned record and
    for one that failed to parse (truncated write, corrupt YAML) — a caller
    that treats that ``None`` as "foreign, protect it" can never delete a
    corrupt record, which then survives every ``stop`` and prune forever.
    Only a successful parse that names another distribution is protected; a
    parse failure is ours to clean up (with a warning, since the record is
    lost either way).
    """
    try:
        from sparkrun.utils import load_yaml

        data = load_yaml(meta_path)
    except Exception:
        logger.warning("Job metadata %s is unreadable; removing it", meta_path, exc_info=True)
        return False
    if not isinstance(data, dict):
        return False
    return not owns_metadata({**data, "cluster_id": data.get("cluster_id") or cluster_id})


#: Filename (under the cache root) of the last observed occupancy snapshot.
RUNNING_SNAPSHOT_FILE = "running.json"

#: How long a recorded snapshot is trusted.  Short, because it is used to
#: *hide* things: a workload that died five minutes ago should stop being
#: offered, and one launched from another terminal should start being offered.
RUNNING_SNAPSHOT_MAX_AGE_S = 600


def save_running_snapshot(
    observation: "RunningSnapshot",
    *,
    cache_dir: str | None = None,
    sctx: "SparkrunContext | None" = None,
) -> None:
    """Atomically record one observation; hosts alone cannot prove absence."""
    import json
    from sparkrun.utils.fs import atomic_private_write

    cache_dir = _resolve_cache_dir(cache_dir, sctx)
    payload = {
        **observation.to_dict(),
        "distribution": get_application_profile().id,
        "at": time.time(),
    }
    try:
        path = Path(cache_dir)
        path.mkdir(parents=True, exist_ok=True)
        filename = RUNNING_SNAPSHOT_FILE if get_application_profile().id == "sparkrun" else resource_name("-running.json")
        atomic_private_write(path / filename, json.dumps(payload))
    except Exception:
        logger.debug("Could not write running snapshot", exc_info=True)


def load_running_snapshot(*, cache_dir=None, max_age_s=None, sctx=None) -> "RunningSnapshot | None":
    """Read a RunningSnapshot; old unscoped files and malformed data are unknown."""
    import json
    from sparkrun.core.status_observation import RunningSnapshot

    if max_age_s is None:
        max_age_s = RUNNING_SNAPSHOT_MAX_AGE_S
    cache_dir = _resolve_cache_dir(cache_dir, sctx)
    try:
        filename = RUNNING_SNAPSHOT_FILE if get_application_profile().id == "sparkrun" else resource_name("-running.json")
        data = json.loads((Path(cache_dir) / filename).read_text())
        if data.get("distribution", "sparkrun") != get_application_profile().id:
            return None
        if not 0 <= time.time() - float(data["at"]) <= max_age_s:
            return None
        return RunningSnapshot.from_dict(data)
    except Exception:
        return None


#: Jobs older than this are candidates for pruning.
PRUNE_MAX_AGE_DAYS = 30

#: …unless they are among this many most recent for their intent.
PRUNE_KEEP_PER_INTENT = 3


def prune_job_metadata(
    *,
    cache_dir: str | None = None,
    max_age_days: int = PRUNE_MAX_AGE_DAYS,
    keep_per_intent: int = PRUNE_KEEP_PER_INTENT,
    protected_cluster_ids: "set[str] | frozenset[str] | tuple[str, ...] | None" = None,
    observation: "RunningSnapshot | None" = None,
    dry_run: bool = False,
    sctx: "SparkrunContext | None" = None,
) -> list[str]:
    """Delete stale job metadata, returning the cluster_ids removed.

    The cache is append-only: every launch writes a file and only an explicit
    ``stop`` (or the ``logs`` staleness path) removes one, so a crashed job —
    the common case under ``auto_remove``, where the container is gone before
    anything asks about it — accumulates forever.  In practice that reaches
    hundreds of dead entries against a couple of dozen live intents, which
    makes the cache useless as a completion source and slow to read.

    A job is **kept** when it is both:

    - among the *keep_per_intent* most recent for its ``intent_id`` — so every
      workload you actually run keeps a short history rather than being
      erased wholesale, and
    - younger than *max_age_days*.

    Anything else is deleted.  ``keep_per_intent`` is a per-intent recency
    window rather than a global count on purpose: a global "keep newest N"
    would silently drop every trace of an intent you run rarely.

    ``protected_cluster_ids`` is never deleted regardless of age. Automatic
    callers must also pass an ``observation``: only jobs confirmed absent in
    that executor/destination/host coverage are eligible. Unobserved jobs do
    not consume the observed scope's per-intent retention window. Without an
    observation this is deliberate age-based cleanup, for explicit user action.

    Best-effort: an unreadable or undeletable file is skipped, never raised.

    Args:
        max_age_days: Age cutoff in days. ``0`` disables the age test, making
            *keep_per_intent* the only rule.
        dry_run: Report what would be deleted without deleting it.

    Returns:
        cluster_ids removed (or that would be, under *dry_run*), most recent
        first.
    """
    from sparkrun.api._jobs import list_jobs

    cache_dir = _resolve_cache_dir(cache_dir, sctx)
    protected = set(protected_cluster_ids or ())

    try:
        jobs = list_jobs(cache_dir=cache_dir)
    except Exception:
        logger.debug("prune_job_metadata: could not list jobs", exc_info=True)
        return []

    cutoff = (time.time() - max_age_days * 86400) if max_age_days else None
    seen_per_intent: dict[str, int] = {}
    removed: list[str] = []

    # `list_jobs` is already recency-descending, so the per-intent counter
    # walks newest-first and the first `keep_per_intent` entries it sees for
    # an intent are exactly the ones to keep.
    for job in jobs:
        if observation is not None and not observation.confirms_absent(job):
            continue
        # Age/occupancy pruning must not erase the only claim recovery handles.
        # Explicit confirmed teardown uses finalize_workload to release them.
        if (job.metadata or {}).get("model_cache_claims"):
            continue
        intent = job.intent_id or job.workload_id
        rank = seen_per_intent.get(intent, 0)
        seen_per_intent[intent] = rank + 1

        if job.workload_id in protected:
            continue
        # Both conditions must hold to keep — an entry that is recent for its
        # intent but ancient in absolute terms is still ancient.  (Making this
        # an "or" instead keeps the newest K of every intent forever, which
        # leaves a cache that never shrinks below one entry per intent ever
        # launched.)
        is_recent_for_intent = rank < keep_per_intent
        is_young = cutoff is None or (job.started_at or 0.0) >= cutoff
        if is_recent_for_intent and is_young:
            continue

        if not dry_run:
            try:
                remove_job_metadata(job.workload_id, cache_dir=cache_dir)
            except Exception:
                logger.debug("prune_job_metadata: failed to remove %s", job.workload_id, exc_info=True)
                continue
        removed.append(job.workload_id)

    if removed:
        logger.debug("prune_job_metadata: %s %d job(s)", "would remove" if dry_run else "removed", len(removed))
    return removed


def load_job_metadata(
    cluster_id: str,
    cache_dir: str | None = None,
    *,
    sctx: "SparkrunContext | None" = None,
) -> dict | None:
    """Load job metadata for a cluster_id.  Returns ``None`` if not found.

    When *cache_dir* is unset, the cache root is resolved from
    the supplied or current application configuration without initializing plugins.

    Metadata schema may evolve across sparkrun versions; readers can
    inspect ``data["sparkrun_version"]`` to detect potential drift and
    handle migration.  Today this function returns the data verbatim;
    a version-mismatch policy can land here later.
    """
    cache_dir = _resolve_cache_dir(cache_dir, sctx)
    digest = _filename_digest(cluster_id)
    meta_path = Path(cache_dir) / "jobs" / f"{digest}.yaml"
    if not meta_path.exists():
        return None
    try:
        from sparkrun.utils import load_yaml

        data = load_yaml(meta_path)
        return data if isinstance(data, dict) and owns_metadata({**data, "cluster_id": data.get("cluster_id") or cluster_id}) else None
    except Exception:
        logger.debug("Failed to load job metadata for %s", cluster_id, exc_info=True)
        return None


def _filename_digest(cluster_id: str) -> str:
    """Return the metadata filename stem for *cluster_id*.

    Strips the ``sparkrun_`` prefix when present; otherwise returns
    *cluster_id* verbatim so caller-supplied bare digests still
    round-trip.
    """
    assert_resource_namespace(cluster_id)
    if "/" in cluster_id or "\\" in cluster_id or cluster_id in {".", ".."}:
        raise ValueError("Invalid job identifier")
    return cluster_id.removeprefix(resource_name("_"))


def _resolve_cache_dir(cache_dir: str | None, sctx: "SparkrunContext | None") -> str:
    """Use the shared configured-cache policy without bootstrapping plugins."""
    from sparkrun.core.config import resolve_configured_cache_dir

    return str(resolve_configured_cache_dir(cache_dir, config=sctx.config if sctx is not None else None))
