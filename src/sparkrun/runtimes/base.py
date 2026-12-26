"""Base class for sparkrun runtimes."""

from __future__ import annotations

import json
import logging
import re
import shlex
from abc import ABC, abstractmethod
from logging import Logger
from typing import Any, ClassVar, Mapping, TYPE_CHECKING

from scitrera_app_framework import Plugin, Variables, ext_parse_bool

from sparkrun.utils.text import strip_dangling_line_continuations
from sparkrun.core.validation import ERROR, WARNING, RecipeIssue
from sparkrun.core.log_source import (
    MODE_FILE,
    MODE_STDOUT,
    SCOPE_ALL,
    SCOPE_HEAD,
    SERVE_LOG_PATH,
    LogSource,
)

if TYPE_CHECKING:
    from sparkrun.core.log_vocabulary import LogVocabulary
    from sparkrun.core.runtime_metrics import RuntimeMetricsContext, RuntimeMetricsSpec
    from sparkrun.core.backend_select import BackendBundle
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.hardware import HostHardware
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.core.parallelism import ParallelismConfig
    from sparkrun.core.recipe import Recipe
    from sparkrun.core.runtime_cache import CachePath, RuntimeCacheMounts
    from sparkrun.orchestration.comm_env import ClusterCommEnv
    from sparkrun.orchestration.executor import Executor

logger = logging.getLogger(__name__)

EXT_RUNTIME = "sparkrun.runtime"

#: Config-chain keys the *shared* machinery consumes for every runtime, so a
#: runtime declaring :meth:`RuntimePlugin.known_config_keys` need not repeat
#: them.  None of these is a serve flag; each is read by sparkrun itself, and
#: listing them here is what keeps the unmapped-key report free of noise it
#: would train people to ignore.
BASE_CONSUMED_CONFIG_KEYS = frozenset(
    {
        # Injected into every config chain by Recipe.build_config_chain for
        # `{model}` / `{resolved_model_path}` template substitution.
        "model",
        "resolved_model_path",
        # Parallelism dims — resolved into ParallelismConfig and folded into
        # world size / placement whether or not a given runtime emits a flag
        # for them.  A runtime that ignores one still *consumed* it.
        "tensor_parallel",
        "pipeline_parallel",
        "data_parallel",
        "expert_parallel",
        "ep_size",
        # Distributed bootstrap port; sparkrun emits the coordination flags.
        "init_port",
        # Portable keys the shared layers read off the recipe regardless of
        # which runtime (and regardless of whether that runtime emits a flag
        # for them): the VRAM estimator (max_model_len, kv_cache_dtype,
        # gpu_memory_utilization), served-name resolution, api-key
        # resolution, and port/host handling.
        "max_model_len",
        "gpu_memory_utilization",
        "kv_cache_dtype",
        "served_model_name",
        "api_key",
        "port",
        "host",
        # Executor / builder selectors read off recipe defaults.
        "executor",
        "image_prefix",
        "launcher_image",
        "use_sentinel_image",
        "save_build_logs",
        "transformers",
        "kubectl",
        # Benchmark-path keys (api/_benchmark.py reads these off the recipe).
        "benchmark_framework",
        "benchmark_output_dir",
    }
)


def render_flag_value(value: Any) -> str:
    """Render one structured-flag value for a generated shell command.

    Mappings and lists become shell-quoted compact JSON, which is what engines'
    JSON-typed flags (``--speculative-config``, ``--compilation-config``, …)
    parse. A string that already holds a JSON object or array is quoted as
    well: unquoted, bash strips its double quotes. Anything else keeps its
    plain ``str()`` form, unquoted as before, so a value that relies on shell
    expansion (``$HOME/...``) still expands on the host.
    """
    if isinstance(value, (dict, list, tuple)):
        return shlex.quote(json.dumps(value, separators=(",", ":"), sort_keys=False, default=str))
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        return shlex.quote(value.strip())
    return str(value)


#: Runtime name -> the feature flag that switched it off, recorded at registration.
GATED_OFF_RUNTIMES: dict[str, str] = {}


class RuntimeUnavailableError(ValueError):
    """A recipe named a real runtime that a feature flag has switched off.

    A ``ValueError`` like the unknown-runtime error, so existing handlers keep
    working, but distinct so the message can name the flag instead of telling
    the user their recipe is wrong.
    """


class RuntimePlugin(Plugin, ABC):
    """Abstract base class for sparkrun inference runtimes.

    Each runtime is an SAF Plugin that registers as a multi-extension
    under the 'sparkrun.runtime' extension point. Multiple runtimes
    can coexist simultaneously.

    Subclasses must define:
        - runtime_name: str identifier (e.g. "vllm", "sglang")
        - generate_command(): produce the serve command from a recipe
    """

    eager = False  # don't initialize until requested

    # --- Subclass must define ---
    runtime_name: str = ""

    #: Feature flag gating this runtime (``None`` = always available). A gated-off
    #: runtime hides itself from ``get_extensions`` (:meth:`is_multi_extension`);
    #: naming it raises :class:`RuntimeUnavailableError`. The same mechanism
    #: executors, builders and transports use.
    required_feature_flag: ClassVar[str | None] = None
    # Legacy image metadata. Default selection requires platform qualification;
    # runtime-owned images may override default_image_for with hardware checks.
    default_image_prefix: str = ""

    # Protocol capabilities, ordered by preference for inference_style: auto.
    # Empty opts out; subclasses can also override an inherited declaration.
    readiness_styles: tuple[str, ...] = ()
    # The executor's observer may measure HTTP TTR even with inference disabled.
    readiness_health_path: str | None = None

    # --- Hardware compatibility ---
    requires_capability: frozenset[str] = frozenset()
    """Capabilities or accelerator-model names every placed host must advertise.

    Empty (default) means the runtime accepts any host.  An entry matches
    when *any* accelerator on the host has that tag in
    :attr:`AcceleratorSpec.capabilities` **or** when its
    :attr:`AcceleratorSpec.model` equals the entry.  This lets runtimes
    pin to specific accelerator models (e.g. ``"gb10"`` for Atlas/Eugr)
    without having to coordinate a separate capability-tag taxonomy.
    """

    # --- Heterogeneous images ---
    supports_heterogeneous_images: bool = False
    """Whether this runtime tolerates a different container image per node.

    Fails closed by default.  Anything with a wire protocol between ranks
    breaks in ways that surface as a hang or a cryptic deserialization error
    rather than a clean failure: Ray requires head and workers to share a build,
    and MPI ranks must share an ABI.  Runtimes where per-node images are
    meaningful (native-distributed serving, llama.cpp's RPC workers) opt in.

    Consumed by :func:`sparkrun.core.launcher.launch_inference`, which raises
    before any side effect when a recipe declares ``containers:`` for a runtime
    that has not opted in.
    """

    # --- Per-node env ---
    supports_per_node_env: bool = True
    """Whether a multi-node launch may give each node different env values.

    Recipe env templates (``{launch.node_rank}`` and friends) render per node.
    A runtime that starts every rank from one process with one environment
    (``trtllm``'s ``mpirun`` on the head) cannot honor that, so it opts out and
    :func:`sparkrun.core.launcher.launch_inference` refuses such a launch
    before replacing a running workload.
    """

    # --- Launch materialization ---
    replica_service_domains: bool = False
    """Whether each data-parallel replica is its own service in ``api.materialize``.

    When set, a ``tp*pp*dp`` world is split into ``dp`` service domains of
    ``tp*pp`` workers, and every launch unit of one service must run the same
    number of local workers (vLLM's distributed service requires both). When
    unset, the whole world is one service.
    """

    # --- Executor ---
    #
    # The active executor is set by :meth:`run` (which receives one
    # from :func:`sparkrun.orchestration.executor.resolve_executor`
    # in the launcher).  Lifecycle paths (``sparkrun stop`` /
    # ``sparkrun logs``) that don't go through :meth:`run` either
    # assign one explicitly or let :meth:`_resolve_executor` resolve
    # the default via the unified chain.  No lazy DockerExecutor
    # fallback property — selection always flows through
    # :func:`sparkrun.orchestration.executor.resolve_executor`.
    #
    # Runtime plugins are SAF singletons shared by every operation in the
    # process, so an operation that binds an executor does it on its own
    # shallow copy (``launch_inference`` does): two launches in one
    # long-lived process (desktop sidecar, proxy daemon) would otherwise
    # race on this attribute.  Other per-launch state is passed to
    # :meth:`run` rather than stored here.
    executor: Executor | None = None

    def _resolve_executor(self) -> Executor:
        """Return the active executor, resolving via the unified chain if unset.

        Internal helper for runtime methods that may run *outside* the
        :meth:`run` call (notably :meth:`follow_logs`, :meth:`stop`,
        and naming helpers like :meth:`get_head_container_name`).
        When :attr:`executor` has been explicitly set (the common
        ``run()`` path), return it as-is.  Otherwise resolve a fresh
        one from :func:`resolve_executor` so naming + lifecycle helpers
        keep working under the new "no lazy default" contract.
        """
        if self.executor is not None:
            return self.executor
        from sparkrun.orchestration.executor import resolve_executor

        self.executor = resolve_executor(runtime=self, rootless=False, auto_user=False)
        return self.executor

    # --- SAF Plugin interface ---

    def name(self) -> str:
        return "sparkrun.runtime.%s" % self.runtime_name

    def extension_point_name(self, v: Variables) -> str:
        return EXT_RUNTIME

    def is_enabled(self, v: Variables) -> bool:
        # Must return False for multi-extension plugins to prevent SAF's
        # single-extension cache (er[ext_name]) from short-circuiting
        # subsequent plugin initializations under the same extension point.
        return False

    def is_multi_extension(self, v: Variables) -> bool:
        # SAF exposes a multi-extension plugin through get_extensions only when
        # this is True at registration, so a gated-off runtime stays registered
        # but is absent from list_runtimes / get_runtime (see core.features).
        if self.required_feature_flag:
            from sparkrun.core.features import feature_gate_enabled

            return feature_gate_enabled(self.required_feature_flag, v)
        return True

    def on_registration(self, v: Variables) -> None:
        # Recorded here, the one point where a gated-off runtime is still
        # visible, so get_runtime can say "disabled" rather than "unknown".
        if not self.runtime_name:
            return
        if self.required_feature_flag and not self.is_multi_extension(v):
            GATED_OFF_RUNTIMES[self.runtime_name] = self.required_feature_flag
        else:
            GATED_OFF_RUNTIMES.pop(self.runtime_name, None)

    def initialize(self, v: Variables, logger: Logger) -> RuntimePlugin:
        return self

    # --- Runtime interface ---

    @abstractmethod
    def generate_command(
        self,
        recipe: Recipe,
        overrides: dict[str, Any],
        is_cluster: bool,
        num_nodes: int = 1,
        head_ip: str | None = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Generate the serve command string from recipe + CLI overrides.

        Args:
            recipe: The loaded recipe
            overrides: CLI override values (e.g. --port 9000)
            is_cluster: Whether running in multi-node mode
            num_nodes: Total number of nodes in the cluster
            head_ip: Head node IP (only set for cluster mode)
            skip_keys: Config keys to omit from the generated command, whether
                the runtime synthesizes the flags or the recipe supplied a
                ``command:`` template (the rendered string is post-filtered).

                Note this is a *caller-supplied* facility with no in-tree
                caller today: ``launch_inference`` used to thread it so the
                benchmark flow could suppress ``served_model_name`` and make
                the server answer to the raw HF model id.  That was replaced by
                telling the benchmark the served name instead (see
                ``LlamaBenchyFramework.prepare_benchmark_args``), which leaves
                the workload identical whether or not it is being benchmarked.

        Returns:
            The full command string to execute inside the container
        """
        ...

    def resolve_container(self, recipe: Recipe, *, host_hardware: HostHardware | None = None) -> str:
        """Select one host's image, giving an explicit recipe image precedence.

        Runtime implementations customize :meth:`default_image_for`; this
        policy keeps explicit images authoritative. An empty result means no
        default exists; the image planner requires an explicit per-host image.
        """
        return recipe.container or self.default_image_for(host_hardware) or ""

    def default_image_for(self, host_hardware: HostHardware | None = None) -> str | None:
        """Qualified image for all selected accelerators, or no default.

        Missing inventory uses the explicit application policy at one boundary.
        Explicit recipe images always take precedence in resolve_container.
        """
        if host_hardware is None:
            from sparkrun.core.hardware import resolve_hardware

            host_hardware = resolve_hardware()
        if host_hardware is not None:
            from sparkrun.platforms import resolve_accelerator_platform

            images = set()
            for accel in host_hardware.accelerators:
                platform = resolve_accelerator_platform(accel, host_hardware)
                image = platform.default_image(self.runtime_name) if platform is not None else None
                if not image:
                    return None
                images.add(image)
            return images.pop() if len(images) == 1 else None
        return None

    # noinspection PyMethodMayBeStatic
    def get_common_env(self):
        """Return environment variables common to either solo or cluster mode for this runtime."""
        return {}

    # noinspection PyMethodMayBeStatic
    def get_solo_env(self):
        """Return runtime-specific environment variables for solo mode."""
        return {}

    def get_cluster_env(self, head_ip: str, num_nodes: int) -> dict[str, str]:
        """Return runtime-specific environment variables for cluster mode.

        Override in subclasses to inject runtime-specific cluster config.
        """
        return {}

    def prefer_ib_for_init_addr(self) -> bool:
        """If True, the native cluster orchestrator substitutes IB IPs for
        the cluster init / master address (and per-node master address)
        when an IB IP map is available.

        Used by NCCL-fabric-sensitive runtimes (e.g. Atlas) to route
        bootstrap traffic over the high-speed fabric rather than the
        management interface.  Defaults to ``False``; existing runtimes
        keep using management IPs.
        """
        return False

    def cluster_strategy(self) -> str:
        """Return the clustering strategy for multi-node mode.

        Returns:
            ``"ray"`` — use Ray cluster orchestration (start Ray head/workers,
            then exec serve command on head). This was the original default.

            ``"native"`` — the runtime handles its own distribution. Each node
            runs the serve command directly with node-rank arguments appended.
            Used by sglang, which has built-in multi-node support via
            ``--dist-init-addr``, ``--nnodes``, ``--node-rank``.
        """
        return "ray"

    def native_api_options(self) -> list[str]:
        """Inference APIs configurable for this runtime family, not a probe result."""
        return ["chat_completions"]

    def native_apis(self, recipe) -> list[str]:
        """Known native APIs, with an explicit recipe metadata override.

        Metadata describes the serving API and does not change workload identity.
        The generic floor is Chat Completions. Runtime families provide their
        own defaults without claiming every optional model feature.
        """
        declared = (getattr(recipe, "metadata", None) or {}).get("native_apis")
        if declared is None:
            return ["chat_completions"]
        if not isinstance(declared, list) or not declared or any(api not in self.native_api_options() for api in declared):
            raise ValueError("metadata.native_apis must be a nonempty list of APIs supported by the runtime family")
        if "responses" in declared and "chat_completions" not in declared:
            raise ValueError("responses requires chat_completions for this runtime")
        return list(dict.fromkeys(declared))

    def native_protocols(self, recipe) -> list[str]:
        """Native wire families, preferred first; Chat and Responses share OpenAI."""
        families = {"chat_completions": "openai", "responses": "openai", "messages": "anthropic"}
        return list(dict.fromkeys(families[api] for api in self.native_apis(recipe)))

    def native_capabilities(self, recipe) -> list[str]:
        """Operations needing an explicit native declaration within a family."""
        return ["responses"] if "responses" in self.native_apis(recipe) else []

    def default_executor(self) -> str | None:
        """Return the runtime's preferred executor when nothing else is set.

        Sits *below* the recipe-level ``executor`` field and CLI overrides
        in the executor resolution chain, and *above* the hardcoded
        global default (``"docker"``).  Allows specialised runtimes to
        opt into a non-Docker default — for example, a future
        Apple-MLX runtime could return ``"local"`` because there is no
        sensible Docker image for it.

        Returns:
            ``None`` (default) — defer to the global default (``"docker"``).
            ``"docker"`` / ``"local"`` / ``"k8s"`` — pin a specific executor
            unless overridden by recipe or CLI.
        """
        return None

    def default_executor_config(self) -> dict[str, Any]:
        """Return runtime-specific executor config defaults.

        This sits below recipe and cluster executor_config, but above global
        SparkrunConfig and per-executor defaults.  Runtime authors should use it
        for options that should be overridable by a workload, such as clearing
        an image entrypoint for a runtime-specific container.
        """
        return {}

    def get_family(self) -> str:
        """Return the canonical runtime family name.

        Defaults to runtime_name. Override in subclasses to map
        variants to their canonical family (e.g. vllm-ray -> vllm).
        """
        return self.runtime_name

    # noinspection PyMethodMayBeStatic,PyUnusedLocal
    def resolve_api_key(
        self,
        recipe: Recipe,
        overrides: dict[str, Any] | None = None,
    ) -> str | None:
        """Return the upstream API key the proxy should use to reach this runtime, or None.

        Base implementation returns ``None``.  Runtimes that accept an
        api-key on their serve command (e.g. vLLM's ``--api-key``) should
        override this to surface the configured value so proxy discovery
        can health-check the endpoint and register it with litellm.
        """
        return None

    @staticmethod
    def _resolve_master_addr(
        head_ip: str,
        node_rank: int,
        replica_size: int,
        hosts: list[str] | None = None,
        placement=None,
    ) -> str:
        """Resolve the master-address for *node_rank* under hybrid tp+dp.

        For pure DP (``replica_size == 1``) or pure TP (``replica_size ==
        num_nodes``) this always returns *head_ip*.  For hybrid tp+dp
        clusters, the master-addr points at the *first* host of the
        current node's data-parallel replica (rank
        ``dp_rank * replica_size``).

        Resolution priority for the replica head:

        1. ``placement.host_for_rank(dp_rank * replica_size)`` when a
           placement object is supplied (multi-rank-per-host topologies).
        2. ``hosts[dp_rank * replica_size]`` when a host list is supplied
           (1-GPU-per-host topologies).
        3. *head_ip* as final fallback (unit-test / solo paths).

        Every source must already speak the selected *init* network — the
        returned value is advertised to remote workers as a rendezvous
        address, so a cluster-config identifier like ``127.0.0.1`` points
        each worker at its own loopback.  ``head_ip`` and ``hosts`` are
        resolved by ``_cluster_ops.resolve_hosts_for_init`` +
        ``_init_network.select_init_network``; ``placement``, which the
        scheduler emits with raw cluster-config hosts, must be passed
        through ``_init_network.remap_placement_addresses`` first.

        Args:
            head_ip: The cluster head node IP.
            node_rank: Global rank for this node.
            replica_size: ``tp * pp`` — number of ranks per DP replica.
                Pass ``1`` when no replica grouping applies.
            hosts: Optional list of hosts ordered by rank.
            placement: Optional :class:`RankAssignment` from the
                placement engine.
        """
        if replica_size <= 0:
            replica_size = 1
        dp_rank = node_rank // replica_size
        if placement is not None and placement.total_ranks >= (dp_rank + 1) * replica_size:
            return placement.host_for_rank(dp_rank * replica_size)
        if hosts and len(hosts) >= (dp_rank + 1) * replica_size:
            return hosts[dp_rank * replica_size]
        return head_ip

    def _make_node_command_args(
        self,
        head_ip: str,
        num_nodes: int,
        node_rank: int,
        init_port: int,
        hosts: list[str] | None = None,
        placement=None,
        replica_size: int = 1,
    ) -> dict[str, str]:
        """Return the canonical per-node distributed-init arg dict.

        Computes the four values every native multi-node runtime needs
        when emitting a node-specific serve command:

        * ``num_nodes`` — total participating nodes (``--nnodes`` /
          ``--world-size``).
        * ``node_rank`` — this node's rank within the cluster (or within
          its DP replica when *replica_size* > 1).
        * ``master_addr`` — the rendezvous host for *node_rank* (see
          :meth:`_resolve_master_addr`).
        * ``master_port`` — the rendezvous port.

        Runtimes layer their own flag spelling on top — e.g. SGLang emits
        ``--dist-init-addr HOST:PORT`` + ``--nnodes`` + ``--node-rank``;
        vLLM-distributed emits ``--nnodes`` + ``--node-rank`` +
        ``--master-addr`` + ``--master-port``; Atlas emits ``--world-size``
        + ``--rank`` + ``--master-addr`` + ``--master-port``.

        Args:
            head_ip: The cluster head node IP (fallback master_addr).
            num_nodes: Total node count.  When *replica_size* > 1, this
                stays as the *global* node count; callers wanting the
                intra-replica nnodes pass *replica_size* explicitly via
                the returned dict's ``num_nodes`` value-override pattern.
            node_rank: Global rank for this node.
            init_port: Master coordination port.
            hosts: Optional host list (1-GPU-per-host topologies).
            placement: Optional :class:`RankAssignment`.
            replica_size: ``tp * pp`` when hybrid tp+dp is in play; the
                value used to compute the per-replica master address.
                Pass ``1`` (default) for pure DP / pure TP.
        """
        master_addr = self._resolve_master_addr(
            head_ip=head_ip,
            node_rank=node_rank,
            replica_size=replica_size,
            hosts=hosts,
            placement=placement,
        )
        return {
            "num_nodes": str(num_nodes),
            "node_rank": str(node_rank),
            "master_addr": master_addr,
            "master_port": str(init_port),
        }

    # noinspection PyUnusedLocal
    def native_rendezvous_port(
        self,
        recipe: Recipe | None,
        overrides: dict[str, Any] | None = None,
        *,
        num_nodes: int = 1,
        init_port: int = 25000,
    ) -> int | None:
        """Head port the workers' rendezvous depends on, or ``None`` if there is none.

        The native cluster path starts the head, waits for this port, and only
        then starts the workers — the gate exists so a worker cannot race the
        head's distributed store.  ``None`` says this launch has no such store
        (independent replicas), so the workers start immediately.

        ``None`` deliberately does **not** mean "wait on the serve port
        instead": a serve port only opens once weights are loaded and graphs
        captured, which is minutes on a real model, and nothing downstream is
        waiting on it — endpoint readiness has its own budgeted watcher
        (:func:`sparkrun.core.launcher.wait_for_endpoint_ready`).  Reusing this
        gate for it would time out a healthy launch.
        """
        return init_port

    def native_rendezvous_port_span(self, recipe: Recipe | None = None, overrides: dict[str, Any] | None = None) -> int:
        """How many consecutive head ports the rendezvous reserves.

        The native orchestrator finds a free start port with
        :meth:`native_rendezvous_port`; most engines need exactly one.  A
        runtime whose bootstrap protocol also opens the next port(s) — e.g. a
        side-band control channel at ``port + 1`` — returns the span here so
        the orchestrator picks a *contiguous* free range instead of leaving
        the second port to chance.

        *recipe*/*overrides* are available for a family- or topology-dependent
        answer (TensorFold only reserves the second port when it is actually
        launching ranks).  The base default is ``1``: byte-identical behaviour
        for every existing runtime, and an out-of-tree runtime built against an
        older base class keeps working (the hook is read with a safe default).
        """
        return 1

    def native_start_order(self, recipe: Recipe | None = None, overrides: dict[str, Any] | None = None) -> str:
        """Order in which the native cluster path starts rank 0 and workers.

        ``"head_first"`` (the default) starts rank 0, waits for the
        rendezvous port, then starts the workers — the historical SGLang /
        vLLM-distributed contract, and correct for every engine whose head
        opens the shared store the workers join.

        ``"workers_first"`` starts every worker rank first and rank 0 last,
        and does *not* wait for the rendezvous port.  It exists for engines
        whose non-head ranks must already be listening before the serving
        rank starts (TensorFold's follower ranks are one example), where the
        head-first gate would deadlock: rank 0 would block waiting for the
        followers the orchestrator has not started yet.

        *recipe*/*overrides* let a runtime decide from the effective launch
        configuration (e.g. only TP launches are worker-first).  Endpoint
        readiness is unaffected either way: the launcher's budgeted watcher
        still owns the serve port after ``run()`` returns.
        """
        return "head_first"

    def managed_rendezvous_flags(self) -> tuple[str, ...]:
        """Serve flags this runtime computes per launch and appends itself.

        Declared for :func:`sparkrun.core.validation.check_hardcoded_rendezvous_flags`,
        which warns when a recipe ``command:`` pins one.  Unlike the flags in
        ``serve_flag_map``, these are **appended unconditionally** by
        :meth:`generate_node_command` — no ``reconcile_flag_in_command``, no
        "only if absent" guard — because their values are properties of the
        cluster and the placement, not of the recipe.

        The list is deliberately per-runtime with no shared core, even where
        two runtimes spell a flag identically: which flags coordinate a launch
        is a property of the engine, and a new runtime is far more likely to
        need its own set than to inherit a neighbour's.  A family-neutral
        default would quietly apply vLLM's vocabulary to an engine that never
        had it.

        The base default is ``()`` — "declares nothing", which disables the
        check.  That is the right answer for the runtimes whose rendezvous
        happens outside the serve command entirely (``vllm-ray`` delegates to
        Ray, ``trtllm`` to ``mpirun -H``) and the safe answer for an
        out-of-tree runtime built against an older base class, which is why
        the check is opt-in rather than opt-out.
        """
        return ()

    def model_revision_flags(self) -> tuple[str, ...]:
        """Serve flags that pin the model repo revision for this engine.

        Declared for :func:`sparkrun.core.validation.check_unpinned_model_revision`.
        Unlike :meth:`managed_rendezvous_flags`, sparkrun does **not** append
        these — no flag map exposes them — so a recipe that pins
        ``model_revision`` must spell one itself in ``command:`` or the engine
        never learns the pin.

        That matters because sparkrun downloads by raw commit SHA.  HuggingFace
        writes ``refs/<branch>`` only when a repo is fetched by branch *name*,
        so a SHA-pinned download leaves ``snapshots/<sha>/`` and no ``refs/`` at
        all; the container then runs ``HF_HUB_OFFLINE=1``, the engine resolves
        its default revision (``main``), finds no ref, and dies with
        ``LocalEntryNotFoundError`` after the weights have already synced.

        Per-runtime with no shared core, for the same reason as
        :meth:`managed_rendezvous_flags`: how an engine spells this is a
        property of the engine.  The base default ``()`` disables the check,
        which is the right answer for runtimes that never hand a repo id to an
        engine that resolves it (``llama-cpp`` serves a local GGUF file) and the
        safe answer for an out-of-tree runtime built against an older base
        class.
        """
        return ()

    def generate_node_command(
        self,
        recipe: Recipe,
        overrides: dict[str, Any],
        head_ip: str,
        num_nodes: int,
        node_rank: int,
        init_port: int = 25000,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        hosts: list[str] | None = None,
        placement=None,
    ) -> str:
        """Generate the serve command for a specific node in native clustering.

        Only called when :meth:`cluster_strategy` returns ``"native"``.

        Args:
            recipe: The loaded recipe.
            overrides: CLI override values.
            head_ip: Head node IP address.
            num_nodes: Total number of nodes.
            node_rank: This node's rank (0 = head).
            init_port: Coordination port for distributed init.
            skip_keys: Config keys to omit from the generated command.
            hosts: Optional full host list (ordered by rank).  Runtimes that
                support hybrid tp+dp rank math (e.g. vLLM) use this to
                compute per-replica master addresses.  Ignored by runtimes
                without that support.
            placement: Optional :class:`RankAssignment` from the
                placement engine.  When present, runtimes that support
                multi-rank-per-host topologies use it instead of
                indexing ``hosts[i]``.  Back-compat ``None`` keeps the
                legacy 1-GPU-per-host behavior.

        Returns:
            The full command string for this node.
        """
        raise NotImplementedError("%s does not implement native clustering" % type(self).__name__)

    def prepare(
        self,
        recipe: Recipe,
        hosts: list[str],
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
        transfer_mode: str = "auto",
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """Pre-launch preparation (e.g., building container images).

        Called by the CLI before resource distribution.  Override in
        subclasses that need to build or transform images before they
        can be distributed to hosts.

        Args:
            recipe: The loaded recipe.
            hosts: Target host list.
            config: SparkrunConfig instance.
            dry_run: Show what would be done without executing.
            transfer_mode: ``"local"`` or ``"delegated"``.
            overrides: CLI overrides dict (for reading resolved config values).
        """
        pass

    def prepare_build(
        self,
        recipe: Recipe,
        hosts: list[str],
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
        transfer_mode: str = "auto",
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """Prepare build-only assets without requiring an inference placement.

        Existing preparation hooks remain the default. Runtimes with serving
        topology checks can override this hook for independent build targets.
        GPU capture and workload activation do not belong in either build hook.
        """
        self.prepare(recipe, hosts, config=config, dry_run=dry_run, transfer_mode=transfer_mode, overrides=overrides)

    def _pre_serve(
        self,
        hosts_containers: list[tuple[str, str]],
        ssh_kwargs: dict,
        dry_run: bool,
        recipe: Recipe | None = None,
        config_chain=None,
        trust: bool = False,
        cache_dir: str | None = None,
    ) -> None:
        """Hook called after containers are launched but before serve command.

        Processes ``pre_exec`` commands from the recipe (if any) by running
        them inside each workload through its executor.  Subclasses can
        override to add additional pre-serve logic (call ``super()`` to
        preserve pre_exec processing).

        Args:
            hosts_containers: List of (host, container_name) pairs.
            ssh_kwargs: SSH connection kwargs.
            dry_run: Dry-run mode.
            recipe: The loaded recipe (for pre_exec commands).
            config_chain: Config chain for template substitution.
            trust: When True, bypass the pre_exec confirmation prompt.
                Resolved upstream in ``launch_inference`` via
                :func:`sparkrun.core.launcher.resolve_recipe_trust`.
            cache_dir: Effective HuggingFace cache directory on remote hosts.
                Threaded from the launcher so disk-space failure messages
                show the correct path.
        """
        if recipe and recipe.pre_exec:
            from sparkrun.orchestration.executors._base import Executor
            from sparkrun.orchestration.hooks import current_hook_launch_context, run_pre_exec

            run_pre_exec(
                hosts_containers,
                recipe.pre_exec,
                config_chain,
                ssh_kwargs=ssh_kwargs,
                dry_run=dry_run,
                trust=trust,
                cache_dir=cache_dir,
                launch_context=current_hook_launch_context(),
                # The launch's bound executor, so hooks reach the workload the way
                # it was launched; without one, the historical docker exec.
                executor=self.executor if isinstance(self.executor, Executor) else None,
            )

    def get_extra_volumes(self) -> dict[str, str]:
        """Return additional volume mounts for this runtime.

        Override in subclasses to inject runtime-specific volumes
        (e.g. tuning config directories).  Called by ``_run_solo``
        and cluster launch methods.

        Returns:
            Dict of host_path -> container_path (empty by default).
        """
        return {}

    def get_extra_env(self) -> dict[str, str]:
        """Return additional environment variables for this runtime.

        Override in subclasses to inject runtime-specific env vars
        (e.g. tuning config path env vars).  Called by ``_run_solo``
        and cluster launch methods.

        The base implementation sets ``HF_HOME`` so HuggingFace
        libraries find the cache at the rootless-compatible mount
        point (``/cache/huggingface``).  It also sets ``HF_HUB_CACHE``
        (``$HF_HOME/hub``) explicitly: some clients (e.g. the Rust
        ``hf-hub``-based tokenary runtime) honor ``HF_HUB_CACHE`` but
        not ``HF_HOME``, so without this they'd fall back to
        ``~/.cache/huggingface`` and miss the mounted cache.

        Returns:
            Dict of env var name -> value.
        """
        return {"HF_HOME": "/cache/huggingface", "HF_HUB_CACHE": "/cache/huggingface/hub"}

    def runtime_cache_paths(self, *, fingerprint: str = "") -> "dict[str, CachePath]":
        """Declare env vars pointing at persistent compilation/autotune caches.

        Keys are environment variable names; values are :class:`CachePath`
        entries **relative** to the runtime-cache mount point.  The runtime
        never spells a host path — all keying is host-side, so the container
        path is constant (see :mod:`sparkrun.core.runtime_cache`).

        Declaring nothing is fine and is the base default: every enabled launch
        still gets ``XDG_CACHE_HOME`` pointed at the mount, which catches the
        libraries that honor it.  Override to name the ones that don't.

        Args:
            fingerprint: The recipe's serve-configuration digest
                (:func:`sparkrun.orchestration.job_metadata.derive_recipe_fingerprint`).
                Only needed by caches that are a *single file* with no internal
                keying of their own — TRT-LLM's autotuner is the motivating
                case; it records its version and GPU but validates neither, so
                the fingerprint goes in the filename.
        """
        return {}

    def runtime_cache_defaults(self) -> dict[str, object]:
        """Runtime-specific defaults for the runtime-cache settings chain.

        Sits where :meth:`default_executor` sits in
        :func:`sparkrun.orchestration.executor.resolve_executor`'s chain —
        below config/cluster/recipe, above the shipped baseline.  A runtime
        whose cache cannot be safely shared across container images returns
        ``{"key_by_image": True}`` here rather than relying on the global
        default (which is off, because the content-addressed caches that
        dominate do not need it).
        """
        return {}

    def finalize_host_comm_env(self, host_env: dict[str, str]) -> dict[str, str]:
        """Final per-host adjustment of the resolved comm env before launch.

        Called once per host in the native-cluster launch path with that
        host's merged comm env (shared + per-host overrides, including
        ``NODE_IP`` after any fabric-init re-pin).  The base implementation
        is a no-op; runtimes override to derive runtime-specific per-host
        vars from the finalized network selection — e.g. vLLM mirrors
        ``NODE_IP`` into ``VLLM_HOST_IP`` so vLLM advertises the same address
        the init network resolved to, rather than inferring it from the
        default route.

        Args:
            host_env: The host's resolved comm env.  Do not mutate; return a
                new dict when adding keys.

        Returns:
            The (possibly augmented) per-host env dict.
        """
        return host_env

    def get_extra_docker_opts(self) -> list[str]:
        """Return additional ``docker run`` options for this runtime.

        Override in subclasses to inject runtime-specific docker flags
        (e.g. ulimit settings).  Called by ``_run_solo`` and
        ``_generate_node_script``.

        Returns:
            List of extra docker CLI arguments (empty by default).
        """
        return []

    def validate_recipe(self, recipe: Recipe) -> list[str | RecipeIssue]:
        """Return runtime-specific findings for *recipe*.

        Two return forms, and the difference is severity:

        * a plain ``str`` leaves severity **undeclared** and is reported as a
          *suggestion* — the least severe level, never fatal by default and
          not printed by ``sparkrun run`` at all.  This is the original
          contract; a plugin written against an older base class keeps
          behaving exactly as it did.
        * a :class:`~sparkrun.core.validation.RecipeIssue` **declares** it.
          :meth:`recipe_error` for a configuration this runtime genuinely
          cannot serve (an unsupported parallelism, a missing tokenizer for a
          GGUF model) — that aborts the launch before any side effect.
          :meth:`recipe_warning` for one that *will* run but does something
          different off the cluster it was written on.

        The dividing question for the middle tier is in
        :mod:`sparkrun.core.validation`: *if this runs on someone else's
        cluster, does it break or behave differently?*  Declare anything a
        launch would otherwise only fail on later; leave genuine advice as a
        bare string.  Subclasses should call ``super().validate_recipe(recipe)``
        and extend the returned list.
        """
        issues: list[str | RecipeIssue] = []
        if not recipe.model:
            issues.append(self.recipe_error("model is required"))
        return issues

    def recipe_error(self, message: str, code: str = "runtime-field") -> RecipeIssue:
        """Build a launch-blocking :class:`RecipeIssue` tagged with this runtime.

        Sugar for :meth:`validate_recipe` implementations so declaring severity
        costs one word rather than an import and a constructor.
        """
        return RecipeIssue(ERROR, code, "[%s] %s" % (self.runtime_name, message))

    def recipe_warning(self, message: str, code: str = "runtime-field") -> RecipeIssue:
        """Build a portability-class :class:`RecipeIssue` tagged with this runtime.

        Not fatal by default; fatal under ``--strict`` / ``validation.fail_on:
        warning``.  The peer of :meth:`recipe_error` for findings that run but
        run *differently* somewhere else.
        """
        return RecipeIssue(WARNING, code, "[%s] %s" % (self.runtime_name, message))

    def known_config_keys(self) -> frozenset[str] | None:
        """Config-chain keys this runtime does something with, or ``None``.

        A structured runtime builds its serve command by iterating a flag
        map, so a ``defaults:`` key (or a ``-o key=value``) the map doesn't
        list reaches nothing at all and is dropped without a trace.  That
        is how an ``@atlas`` recipe's ``lm_head_dtype: bf16`` correctness
        pin served weeks of traffic at NVFP4 (issue #276), and the same
        shape as the ``--disable-tool-grammar`` gap in #221.

        Declaring the answer here lets
        :func:`sparkrun.core.launcher.report_unmapped_config_keys` say so
        at launch.  The set is *everything the runtime understands*, not
        just its flag map: keys consumed by ``prepare()``, parallelism
        resolution, the builder or the executor belong here too, or they
        would be reported as dropped when they are merely handled
        elsewhere.  :data:`BASE_CONSUMED_CONFIG_KEYS` covers the ones the
        shared machinery reads for every runtime, so subclasses typically
        return ``frozenset(_MY_FLAG_MAP) | {…runtime extras…}``.

        ``None`` — the default — means "not declared" and disables the
        check for this runtime.  A wrong answer here is worse than no
        answer: it either cries wolf on a working recipe or, if a real key
        is listed by mistake, restores exactly the silence being fixed.
        """
        return None

    def serve_flag_map(self) -> Mapping[str, str] | None:
        """This runtime's ``{config_key: serve_flag}`` map, or ``None``.

        The *spelling* peer of :meth:`known_config_keys`: that answers which
        keys reach something, this answers what each one is called on the
        engine's command line (``kv_cache_dtype`` → ``--kv-cache-dtype`` for
        vLLM, ``max_model_len`` → ``--ctx-size`` for llama.cpp).

        Used by :func:`sparkrun.core.validation.validate_recipe` to spot a
        flag written *literally* into a recipe's ``command:`` template when
        sparkrun reads the same value from the config chain — a hardcoded
        ``--kv-cache-dtype auto`` is invisible to VRAM estimation (issue
        #248), and a hardcoded ``--served-model-name`` is invisible to the
        benchmark's request target (#257).  Only the small curated set in
        :data:`~sparkrun.core.validation.SPARKRUN_READ_CONFIG_KEYS` is
        checked, so a runtime may return its whole map without generating
        noise about flags recipes are meant to hardcode.

        ``None`` — the default — disables that check for this runtime,
        matching the discipline on :meth:`known_config_keys`.
        """
        return None

    #: Config key holding this engine's per-accelerator memory fraction, for
    #: engines whose setting bounds *total* device memory (vLLM's
    #: ``gpu_memory_utilization``). Setting it opts the runtime into
    #: :meth:`declared_gpu_utilization`'s shared reading; ``None`` declares none.
    gpu_utilization_key: ClassVar[str | None] = None

    def engine_setting(
        self,
        recipe: Recipe,
        overrides: Mapping[str, Any] | None,
        key: str,
        flags: tuple[str, ...] | None = None,
        *,
        required: bool = False,
    ) -> Any:
        """The value of *key* the engine will actually be given, or ``None``.

        Without a ``command:`` template the serve command is built from the
        config chain, so the chain's value is what runs. A template is
        rendered verbatim and nothing is appended for unreferenced keys, so
        there the template decides: its flag's literal, or the placeholder it
        names resolved through the chain; a template without the flag leaves
        the engine's own default (``None`` here), whatever ``-o`` says.

        *flags* default to this runtime's serve flag for *key*; the last
        occurrence wins, as in argparse. An unresolvable placeholder is
        ``None``, or raises ``ValueError`` when *required*.
        """
        from sparkrun.utils.command_flags import command_flag_value

        config = recipe.build_config_chain(dict(overrides or {}))
        if not recipe.command:
            return config.get(key)
        if flags is None:
            flag = (self.serve_flag_map() or {}).get(key)
            flags = (flag,) if flag else ()
        raw = command_flag_value(recipe.command, *flags, literal_only=False) if flags else None
        if isinstance(raw, str) and raw.startswith("{") and raw.endswith("}"):
            raw = config.get(raw[1:-1])
            if raw is None and required:
                raise ValueError("Unresolved %s command parameter" % key)
        return raw

    def declared_gpu_utilization(self, recipe: Recipe, overrides: Mapping[str, Any] | None = None) -> float | None:
        """The memory fraction this launch tells the engine, or ``None`` when unset or unknown.

        :attr:`gpu_utilization_key` as the engine receives it
        (:meth:`engine_setting`). ``None`` for a runtime that declares no key,
        a value outside (0, 1], or a template that leaves it to the engine's
        own default; a non-numeric config value raises. The VRAM estimate's
        runtime budget; :meth:`scheduler_gpu_fraction` is the scheduling claim.
        """
        import math

        from sparkrun.utils.data import float_setting

        key = self.gpu_utilization_key
        if key is None:
            return None
        value = self.engine_setting(recipe, overrides, key)
        if value is None:
            return None
        try:
            fraction = float_setting(value, key=key)
        except ValueError:
            if isinstance(value, str) and recipe.command:
                return None  # an unparsable template literal says nothing usable
            raise  # malformed config, as any setting does
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            return None
        return fraction

    def declared_kv_cache_memory_bytes(self, recipe: Recipe, overrides: Mapping[str, Any] | None = None) -> int | None:
        """An explicit per-GPU KV allocation in bytes, or ``None`` when the engine sizes it itself.

        For engines that accept a fixed KV budget (vLLM's
        ``--kv-cache-memory-bytes``), which then replaces the fraction-based
        sizing in the VRAM estimate. Default ``None``. An invalid budget
        raises ``ValueError``, so planning fails rather than estimating.
        """
        return None

    def scheduler_gpu_fraction(self, recipe: Recipe, overrides: Mapping[str, Any] | None = None) -> float:
        """Fraction of each assigned accelerator this launch claims, in (0, 1].

        The scheduler's ``ResourceRequest.util_fraction``: below
        ``EXCLUSIVE_GPU_THRESHOLD`` (0.8) an occupancy scheduler may share the
        GPU, at or above it the launch owns the GPU outright. One value for
        every rank: engines apply a single fraction to each device.

        :meth:`declared_gpu_utilization`, else ``1.0`` (exclusive): a runtime
        that does not know how its engine bounds memory, or a malformed value,
        never under-claims. A runtime whose engine expresses its claim
        differently overrides this.
        """
        try:
            declared = self.declared_gpu_utilization(recipe, overrides)
        except ValueError:
            logger.debug("Malformed %s; claiming the whole GPU", self.gpu_utilization_key, exc_info=True)
            return 1.0
        return declared if declared is not None else 1.0

    # noinspection PyUnusedLocal
    def world_size(
        self,
        parallelism: ParallelismConfig,
        *,
        recipe: Recipe,
        cluster: ClusterDefinition,
    ) -> int:
        """Total rank count this runtime needs for *parallelism*.

        Default: ``parallelism.total_gpus`` (``tp * pp * dp``).  Override
        when parallelism dimensions multiply differently (e.g. Atlas's
        MoE mesh where ``world_size == tp * ep``) or when hardware
        shape affects rank count.

        The result is threaded through
        :attr:`sparkrun.core.scheduler.SchedulingRequest.total_ranks`
        so schedulers stay agnostic to runtime-specific rank-count
        semantics.

        Args:
            parallelism: Resolved parallelism dimensions.
            recipe: The loaded recipe (passed by keyword for future use
                — runtimes may inspect recipe fields to refine the
                count).
            cluster: The cluster the workload will run on (passed by
                keyword for future use — runtimes may consult hardware
                shape via ``cluster.hardware_for(host)``).
        """
        return parallelism.total_gpus

    @staticmethod
    def reconcile_flag_in_command(command: str, flag: str, value: object, *, override: bool = False) -> str:
        """Reconcile a rendered command string with a desired ``flag value``.

        ``Recipe.render_command`` only substitutes ``{placeholders}``; a
        literal flag baked into a recipe ``command`` is passed through
        untouched, so a config/CLI value that is not wired as a placeholder
        gets silently dropped.  This is the single primitive for fixing that
        class of template exception, with two policies:

        - ``override=False`` (*fill*): append ``flag value`` only when *flag*
          is absent; an existing occurrence is left exactly as the template
          author wrote it.  (Used for ``served_model_name``.)
        - ``override=True``: force *flag* to *value* — replace the value of
          an existing ``flag <token>`` occurrence, or append when absent.
          (Used so e.g. ``-o distributed_executor_backend=mp`` wins over a
          recipe command that hardcodes ``--distributed-executor-backend
          ray``.)

        Both spellings of an existing occurrence are recognized
        (``--flag value`` and ``--flag=value``), and only as a whole token,
        so ``--port`` never matches ``--port-range``.

        Idempotent; *value* is stringified.
        """
        if RuntimePlugin.command_has_flag(command, flag):
            if not override:
                return command
            # A function replacement: a value is data, never a regex escape.
            replaced, count = re.subn(
                r"(?<!\S)%s(=|\s+(?:\\\n\s*)?)\S+" % re.escape(flag),
                lambda m: "%s%s%s" % (flag, m.group(1), value),
                command,
                count=1,
            )
            if count:
                return replaced
        return RuntimePlugin.append_args(command, "%s %s" % (flag, value))

    @staticmethod
    def command_has_flag(command: str, flag: str) -> bool:
        """True when *flag* is a whole token of *command* (``--flag`` or ``--flag=value``)."""
        return re.search(r"(?<!\S)%s(?=[=\s]|$)" % re.escape(flag), command or "") is not None

    @staticmethod
    def append_args(command: str, *args: str) -> str:
        """Append *args* to a (possibly rendered) serve command.

        Every flag sparkrun appends to a command goes through here.  A recipe
        ``command:`` may end in a dangling line continuation, which
        ``Recipe.render_command`` keeps; joining after it would make bash read
        the escaped space as part of the next word, so ``" --nnodes"`` reached
        the engine as one argument.
        """
        parts = [str(a) for a in args if a]
        if not command:
            return " ".join(parts)
        return " ".join([strip_dangling_line_continuations(command), *parts])

    @staticmethod
    def _augment_served_model_name(
        command: str,
        config,
        flag: str,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Append ``served_model_name`` to a rendered command if missing.

        When a recipe uses an explicit command template that omits the
        ``{served_model_name}`` placeholder, CLI overrides for
        ``--served-model-name`` are silently dropped.  This helper appends
        the flag (fill policy — an existing value is left intact) so the
        override is honored.

        Args:
            command: The rendered command string.
            config: Config chain (must support ``.get(key)``).
            flag: The CLI flag to use (e.g. ``"--served-model-name"``
                or ``"--alias"`` for llama.cpp).
            skip_keys: Keys being suppressed by the caller.

        Returns:
            The command string, possibly with the flag appended.
        """
        if "served_model_name" in skip_keys:
            return command
        value = config.get("served_model_name")
        if value is None:
            return command
        return RuntimePlugin.reconcile_flag_in_command(command, flag, value, override=False)

    @staticmethod
    def build_flags_from_map(
        config,
        flag_map: dict[str, str],
        bool_keys: set[str] | frozenset[str] = frozenset(),
        skip_keys: set[str] | frozenset[str] = frozenset(),
        negatable_keys: set[str] | frozenset[str] = frozenset(),
    ) -> list[str]:
        """Build CLI flag list from a config-key to CLI-flag mapping.

        Iterates *flag_map* and looks up each key in *config*.  Keys in
        *bool_keys* are treated as boolean toggles (flag appended when
        truthy, omitted otherwise).  All other keys emit ``[flag, value]``
        pairs.  Keys listed in *skip_keys* are skipped entirely.

        *negatable_keys* (a subset of *bool_keys*) render ``False`` as
        ``--no-<flag>``. That is for flags the engine turns **on** by default,
        where omitting the flag silently ignores the recipe's ``false``. Keep
        default-off flags out of it: an image predating the ``--no-`` spelling
        would reject a flag that changes nothing.

        Mapping and list values, and strings that already hold a JSON object
        or array, are emitted as one shell-quoted compact JSON argument
        (:func:`render_flag_value`). The parts are joined into a ``bash -c``
        command, so ``str()`` of a dict (a Python repr, and several words) was
        wrong twice over.

        Args:
            config: Config chain object (must support ``.get(key)``).
            flag_map: Mapping of recipe config key to CLI flag string.
            bool_keys: Set of keys that should be treated as boolean flags.
            skip_keys: Keys to skip (already handled by the caller).
            negatable_keys: Boolean keys whose ``False`` emits ``--no-<flag>``.

        Returns:
            Flat list of CLI argument strings.
        """
        parts: list[str] = []
        for key, flag in flag_map.items():
            if key in skip_keys:
                continue
            value = config.get(key)
            if value is None:
                continue
            if key in bool_keys:
                if ext_parse_bool(value):
                    parts.append(flag)
                elif key in negatable_keys and flag.startswith("--"):
                    parts.append("--no-" + flag[2:])
            else:
                parts.extend([flag, render_flag_value(value)])
        return parts

    @staticmethod
    def strip_flags_from_command(
        command: str,
        skip_keys: set[str] | frozenset[str],
        flag_map: dict[str, str],
        bool_keys: set[str] | frozenset[str] = frozenset(),
        flag_aliases: dict[str, list[str]] | None = None,
    ) -> str:
        """Strip CLI flags for *skip_keys* from a rendered command string.

        Used when ``recipe.render_command()`` produces the command via template
        substitution, bypassing ``build_flags_from_map()``'s skip_keys support.
        Each runtime calls this with its own flag_map.

        Args:
            command: The rendered command string.
            skip_keys: Config keys whose flags should be removed.
            flag_map: Mapping of config key to CLI flag string.
            bool_keys: Set of keys treated as boolean (flag-only, no value).
            flag_aliases: Optional mapping of config key to additional flag
                forms (e.g. short flags) that should also be stripped.

        Returns:
            Command string with the specified flags removed.
        """
        for key in skip_keys:
            # Collect all flag forms for this key: canonical + aliases
            flags_to_strip: list[str] = []
            canonical = flag_map.get(key)
            if canonical:
                flags_to_strip.append(canonical)
            if flag_aliases and key in flag_aliases:
                flags_to_strip.extend(flag_aliases[key])
            if not flags_to_strip:
                continue

            for flag in flags_to_strip:
                escaped = re.escape(flag)
                if key in bool_keys:
                    command = re.sub(r"\s*(?<!\S)" + escaped + r"(?=\s|$)", "", command)
                else:
                    # Match the flag (whole token, either ``--flag value`` or
                    # ``--flag=value``), its value, and an optional trailing
                    # backslash continuation on the same line.
                    command = re.sub(
                        r"(?<!\S)" + escaped + r"(?:=|\s+)\S+\s*\\?\s*\n?",
                        "",
                        command,
                    )

        # Clean up artifacts from removed lines:
        # - collapse double backslash-continuations (``\ \``) into one
        # - remove blank continuation lines (``\`` followed by only whitespace)
        command = re.sub(r"\\\s*\\\s*\n", "\\\n", command)
        command = re.sub(r"\\\s*\n(\s*\\\s*\n)", r"\\\n", command)
        # Remove lines that are only whitespace (left behind after removal)
        command = re.sub(r"\n\s*\n", "\n", command)
        return command

    def presynced_gguf_overrides(self, recipe: Recipe, cache_dir: str) -> dict[str, Any]:
        """Extra serve overrides for a GGUF model pre-synced into *cache_dir*.

        Called by the launcher after it has pointed ``model`` at the resident
        GGUF file (not under ``--dry-run``, and not for pre-placed weights), so
        a runtime can resolve companion files beside it, e.g. llama.cpp's
        multimodal projector. The base runtime needs none.
        """
        return {}

    def is_delegating_runtime(self) -> bool:
        """True if this runtime delegates entirely to external scripts.

        Delegating runtimes bypass sparkrun's orchestration layer and
        instead call external tools directly.  No built-in runtimes
        currently delegate — all use native orchestration.
        """
        return False

    def runtime_metrics_spec(self, context: RuntimeMetricsContext) -> RuntimeMetricsSpec | None:
        """Optional pure HTTP/JSON metric declaration; no declaration means unsupported.

        context and return types are exported through sparkrun.plugins. Runtime
        plugins own metric semantics; the executor owns access to the source.
        """
        return None

    def log_vocabulary(self) -> LogVocabulary | None:
        """Optional description of this runtime's log shapes, for log viewers.

        Rules carry semantic roles (``sparkrun.plugins.LOG_ROLES``), not
        styles; the frontend owns presentation and the generic vocabulary
        (levels, numbers, HTTP codes). ``None`` leaves this runtime's lines to
        that generic vocabulary.
        """
        return None

    # --- Log following interface ---

    def log_sources(
        self,
        cluster_id: str,
        hosts: list[str],
        *,
        is_solo: bool = False,
        scope: str = SCOPE_HEAD,
    ) -> list["LogSource"]:
        """Describe where this workload's output lives, as data.

        The declarative half of the log path: the runtime knows *what* to
        read (which containers, and whether each one's output is on the
        container's stdout or in an in-container file), the executor knows
        *how* to read it on its substrate, and
        :func:`sparkrun.api.logs` composes the two.  Returning a list rather
        than printing is what lets the CLI, the desktop sidecar, and
        ``--json`` all render the same stream.

        Naming is derived from :meth:`_head_container_name` rather than
        re-branching on :meth:`cluster_strategy`, so a runtime that
        overrides the head name gets consistent worker names for free
        (llama.cpp declares the ``native`` strategy but uses the
        ``head``/``worker`` scheme — one override, not two).

        Args:
            cluster_id: Cluster identifier the containers are named for.
            hosts: Cluster hosts; ``hosts[0]`` is the head. Rank *i* maps to
                ``hosts[i]``, matching the positional convention the ranked
                teardown path uses.
            is_solo: Force the single-container solo shape.
            scope: :data:`SCOPE_HEAD` (default) for just the primary log,
                :data:`SCOPE_ALL` to also name every worker/rank.

        Returns:
            Sources ordered head-first, then workers by rank — which is also
            the grouping order a non-follow read emits them in.
        """
        executor = self._resolve_executor()
        host_list = list(hosts) or ["localhost"]

        if is_solo or len(host_list) <= 1:
            return [
                LogSource(
                    host=host_list[0],
                    container=executor.container_name(cluster_id, "solo"),
                    role="solo",
                    rank=0,
                    mode=MODE_FILE,
                    path=SERVE_LOG_PATH,
                )
            ]

        head_mode = MODE_FILE if self._cluster_log_mode() == "file" else MODE_STDOUT
        head_name = self._head_container_name(cluster_id)
        # Ranked scheme ({cid}_node_N) vs head/worker scheme ({cid}_head +
        # {cid}_worker), decided by what the head-name hook actually returned.
        ranked = head_name == executor.node_container_name(cluster_id, 0)

        head = LogSource(
            host=host_list[0],
            container=head_name,
            role="node_0" if ranked else "head",
            rank=0,
            mode=head_mode,
            path=SERVE_LOG_PATH if head_mode == MODE_FILE else None,
        )
        if scope != SCOPE_ALL:
            return [head]

        sources = [head]
        for rank, host in enumerate(host_list[1:], start=1):
            sources.append(self._worker_log_source(cluster_id, host, rank, ranked=ranked, head_mode=head_mode))
        return sources

    def _worker_log_source(
        self,
        cluster_id: str,
        host: str,
        rank: int,
        *,
        ranked: bool,
        head_mode: str,
    ) -> "LogSource":
        """Describe one worker's log source (hook for :meth:`log_sources`).

        Workers inherit the head's mode by default because a runtime
        launches every node the same way — llama.cpp's RPC workers, like its
        head, go through ``generate_exec_serve_script`` and write to the
        in-container serve log.  Ray is the exception (its workers run
        ``ray start --block`` as PID 1 and never host a serve process), and
        overrides this.
        """
        executor = self._resolve_executor()
        return LogSource(
            host=host,
            container=(executor.node_container_name(cluster_id, rank) if ranked else executor.container_name(cluster_id, "worker")),
            role=("node_%d" % rank) if ranked else "worker",
            rank=rank,
            mode=head_mode,
            path=SERVE_LOG_PATH if head_mode == MODE_FILE else None,
        )

    def follow_logs(
        self,
        hosts: list[str],
        cluster_id: str = "sparkrun0",
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
        tail: int | None = 100,
        follow: bool = True,
        scope: str = SCOPE_HEAD,
    ) -> None:
        """Print this workload's logs, optionally following.

        A thin printing shim over :meth:`log_sources` +
        :func:`~sparkrun.orchestration.logs.print_log_sources`, kept for the
        post-launch attach in ``cli/_run.py`` (which streams inline during a
        launch rather than rendering an :func:`sparkrun.api.logs` iterator).
        Sharing the source machinery means the attach and ``sparkrun logs``
        can't disagree about which container to read.

        Args:
            tail: Number of existing log lines to show; ``None`` shows
                the whole log.
            follow: When ``True`` (default — post-launch attach), keep
                streaming new lines; when ``False``, dump and exit.
            scope: :data:`SCOPE_HEAD` (default) or :data:`SCOPE_ALL`.
        """
        from sparkrun.orchestration.logs import print_log_sources
        from sparkrun.orchestration.primitives import build_ssh_kwargs

        sources = self.log_sources(cluster_id, hosts, is_solo=len(hosts) <= 1, scope=scope)
        print_log_sources(
            self._resolve_executor(),
            sources,
            follow=follow,
            tail=tail,
            ssh_kwargs=build_ssh_kwargs(config),
            dry_run=dry_run,
        )

    def get_head_container_name(self, cluster_id: str, is_solo: bool = False) -> str:
        """Return the expected head/solo container name for *cluster_id*.

        Solo mode always uses ``{cluster_id}_solo``.  Cluster mode
        delegates to :meth:`_head_container_name` which subclasses
        override when they use non-standard naming (e.g.
        ``{cluster_id}_node_0`` for SGLang and vLLM distributed).
        """
        if is_solo:
            return self._resolve_executor().container_name(cluster_id, "solo")
        return self._head_container_name(cluster_id)

    def _head_container_name(self, cluster_id: str) -> str:
        """Return the head container name for log following.

        Native-cluster runtimes (``cluster_strategy() == "native"``)
        default to ``{cluster_id}_node_0``.  Ray-based runtimes default
        to ``{cluster_id}_head``.  Subclasses can still override.
        """
        if self.cluster_strategy() == "native":
            return self._resolve_executor().node_container_name(cluster_id, 0)
        return self._resolve_executor().container_name(cluster_id, "head")

    def _cluster_log_mode(self) -> str:
        """Return the log tailing mode for cluster containers.

        ``"file"`` reads a log file inside the container (``MODE_FILE``
        sources, which the executor reads with an in-container ``tail``).
        ``"docker"`` reads the container's own stdout (``docker logs``).

        Default is ``"file"`` for native-cluster runtimes (which use
        the sleep-infinity + exec pattern) and ``"docker"`` for others.
        Override in subclasses to change.
        """
        if self.cluster_strategy() == "native":
            return "file"
        return "docker"

    # --- Launch / Stop interface ---
    #
    # The base class handles the solo-vs-cluster dispatch.  Runtimes that
    # support multi-node clustering override ``_run_cluster`` and
    # ``_stop_cluster`` to compose their specific flow from orchestration
    # primitives.

    def run(
        self,
        hosts: list[str],
        image: str,
        serve_command: str,
        recipe: Recipe,
        overrides: dict[str, Any],
        *,
        cluster_id: str = "sparkrun0",
        env: dict[str, str] | None = None,
        cache_dir: str | None = None,
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
        detached: bool = True,
        comm_env: ClusterCommEnv | None = None,
        ib_ip_map: dict[str, str] | None = None,
        ib_iface_map: dict[str, str] | None = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        executor: Executor | None = None,
        extra_docker_opts: list[str] | None = None,
        backends: "dict[str, BackendBundle] | None" = None,
        trust: bool = False,
        runtime_cache: "RuntimeCacheMounts | None" = None,
        platform_env_by_host: dict[str, dict[str, str]] | None = None,
        **kwargs,
    ) -> int:
        """Launch a workload -- delegates to solo or cluster implementation.

        Args:
            hosts: List of hostnames/IPs (first = head).
            image: Container image to use.
            serve_command: The inference serve command to run.
            recipe: The loaded recipe.
            overrides: CLI override values.
            cluster_id: Identifier for container naming.
            env: Additional environment variables from the recipe.
            cache_dir: HuggingFace cache directory path.
            config: SparkrunConfig instance for SSH settings.
            dry_run: Show what would be done without executing.
            detached: Run serve command in background.
            comm_env: Pre-detected :class:`ClusterCommEnv` (cluster
                inter-node comm env with shared + per-host overrides).
                When provided (not ``None``), skips runtime IB
                detection and uses this env directly.
            ib_ip_map: Pre-detected InfiniBand IP mapping
                (management host -> IB IP).  Used by runtimes that need
                IB addresses for inter-node communication (e.g. llama.cpp
                RPC).  When ``None``, the runtime may detect IB IPs
                itself if ``comm_env`` is also ``None``.
            skip_keys: Config keys to omit when the runtime regenerates
                serve commands internally (e.g. native-cluster runtimes
                that call ``generate_node_command()`` instead of using
                the pre-built *serve_command*).
            executor: Container executor (defaults to DockerExecutor).
            extra_docker_opts: Additional docker run arguments (e.g., ports).
            backends: Optional per-host :class:`BackendBundle` map (one
                entry per host in *hosts*).  When provided, the cluster
                orchestrator uses ``backends[host].collective.env_for_host``
                to emit provider-specific env vars. An omitted map is resolved
                from selected hardware; required providers must be implemented.
            trust: When True, suppress the interactive confirmation
                prompt for recipe-defined ``pre_exec`` hooks.  Resolved
                upstream by :func:`sparkrun.core.launcher.resolve_recipe_trust`
                (CLI ``--trust`` OR local recipe OR default-registry).
            platform_env_by_host: Platform default env per host (the lowest
                container-env tier), resolved by the launcher from each host's
                hardware.
            **kwargs: Runtime-specific keyword arguments (e.g. ray_port,
                dashboard_port, init_port, rpc_port).

        Returns:
            Exit code (0 = success).
        """
        if executor is not None:
            self.executor = executor

        # Extract progress from kwargs (flows through from launcher)
        progress = kwargs.pop("progress", None)

        if len(hosts) <= 1:
            # Pop cluster-aware kwargs that solo path doesn't need yet
            # (placement is meaningless for single-host workloads).  The
            # cluster's pinned management interface *is* needed though: solo
            # still runs IB detection, so a bad interface name reaches
            # GLOO_SOCKET_IFNAME and kills the launch (issue #275).
            solo_cluster = kwargs.pop("cluster", None)
            solo_placement = kwargs.pop("placement", None)
            if backends is None:
                from sparkrun.core.launcher import resolve_per_host_backends
                from sparkrun.core.parallelism import extract_parallelism

                parallelism = extract_parallelism(recipe.build_config_chain(overrides))
                backends = resolve_per_host_backends(
                    hosts or ["localhost"], solo_cluster, placement=solo_placement, require_collectives=parallelism.world_size() > 1
                )
            return self._run_solo(
                placement=solo_placement,
                mgmt_interface=solo_cluster.mgmt_interface if solo_cluster is not None else None,
                host=hosts[0] if hosts else "localhost",
                image=image,
                serve_command=serve_command,
                cluster_id=cluster_id,
                env=env,
                cache_dir=cache_dir,
                config=config,
                dry_run=dry_run,
                detached=detached,
                comm_env=comm_env,
                recipe=recipe,
                overrides=overrides,
                progress=progress,
                extra_docker_opts=extra_docker_opts,
                backends=backends,
                trust=trust,
                runtime_cache=runtime_cache,
                platform_env=(platform_env_by_host or {}).get(hosts[0] if hosts else "localhost", {}),
                # TODO: kwargs?
            )
        return self._run_cluster(
            hosts=hosts,
            image=image,
            serve_command=serve_command,
            recipe=recipe,
            overrides=overrides,
            cluster_id=cluster_id,
            env=env,
            cache_dir=cache_dir,
            config=config,
            dry_run=dry_run,
            detached=detached,
            comm_env=comm_env,
            ib_ip_map=ib_ip_map,
            ib_iface_map=ib_iface_map,
            skip_keys=skip_keys,
            progress=progress,
            extra_docker_opts=extra_docker_opts,
            backends=backends,
            trust=trust,
            runtime_cache=runtime_cache,
            platform_env_by_host=platform_env_by_host,
            **kwargs,
        )

    def _run_cluster(
        self,
        hosts: list[str],
        image: str,
        serve_command: str,
        recipe: Recipe,
        overrides: dict[str, Any],
        **kwargs,
    ) -> int:
        """Launch a multi-node cluster workload.

        Override in subclasses to implement cluster launch.
        The default raises :class:`NotImplementedError`.
        """
        raise NotImplementedError("Cluster mode not supported by %s" % self.runtime_name)

    def stop(
        self,
        hosts: list[str],
        cluster_id: str = "sparkrun0",
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
    ) -> int:
        """Stop a running workload -- delegates to solo or cluster implementation.

        Args:
            hosts: List of hostnames/IPs in the workload.
            cluster_id: Cluster identifier used when launching.
            config: SparkrunConfig instance for SSH settings.
            dry_run: Show what would be done without executing.

        Returns:
            Exit code (0 = success).
        """
        if len(hosts) <= 1:
            return self._stop_solo(
                host=hosts[0] if hosts else "localhost",
                cluster_id=cluster_id,
                config=config,
                dry_run=dry_run,
            )
        return self._stop_cluster(
            hosts=hosts,
            cluster_id=cluster_id,
            config=config,
            dry_run=dry_run,
        )

    def _stop_cluster(
        self,
        hosts: list[str],
        cluster_id: str,
        config: SparkrunConfig | None,
        dry_run: bool,
    ) -> int:
        """Stop a multi-node cluster workload.

        Override in subclasses to implement cluster teardown.
        The default raises :class:`NotImplementedError`.
        """
        raise NotImplementedError("Cluster stop not supported by %s" % self.runtime_name)

    # --- Default solo implementation (used by base and simple runtimes) ---

    def _run_solo(
        self,
        host: str,
        image: str,
        serve_command: str,
        cluster_id: str = "sparkrun0",
        env: dict[str, str] | None = None,
        cache_dir: str | None = None,
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
        detached: bool = True,
        comm_env: ClusterCommEnv | None = None,
        recipe: Recipe | None = None,
        overrides: dict[str, Any] | None = None,
        progress=None,
        extra_docker_opts: list[str] | None = None,
        backends: "dict[str, BackendBundle] | None" = None,
        trust: bool = False,
        runtime_cache: "RuntimeCacheMounts | None" = None,
        mgmt_interface: str | None = None,
        placement=None,
        platform_env: dict[str, str] | None = None,
    ) -> int:
        """Launch a single-node inference workload.

        Steps:
        1. Detect InfiniBand on the target host (optional).
        2. Launch container with ``sleep infinity``.
        3. Execute the serve command inside the container.

        A supplied backend map also governs solo transport environment generation.
        Single-rank platforms without collectives use an explicit no-provider
        bundle; they do not receive NVIDIA communication settings.
        """
        import time
        from sparkrun.orchestration.primitives import (
            build_ssh_kwargs,
            build_volumes,
            detect_infiniband,
            detect_infiniband_local,
            resolved_model_volume,
            run_script_on_host,
            should_run_locally,
        )

        ssh_kwargs = build_ssh_kwargs(config)
        is_local = should_run_locally(host, ssh_kwargs.get("ssh_user"))
        container_name = self._resolve_executor().container_name(cluster_id, "solo")
        volumes = build_volumes(
            cache_dir,
            extra={
                **(runtime_cache.volumes if runtime_cache else {}),
                **self.get_extra_volumes(),
                **resolved_model_volume(recipe),
            },
        )
        from sparkrun.core.env_templates import render_launch_env

        template_env = render_launch_env(recipe, host, volumes, runtime_cache, self._resolve_executor().for_host(host))
        from sparkrun.core.launch_env import compose_launch_env

        all_env = compose_launch_env(
            platform=platform_env,
            runtime_cache=runtime_cache.env if runtime_cache else None,
            runtime_common=self.get_common_env(),
            runtime_mode=self.get_solo_env(),
            recipe=env,  # literal CLI overrides already suppress templates
            templates=template_env,
            runtime_extra=self.get_extra_env(),
        )

        combined_docker_opts = (self.get_extra_docker_opts() or []) + (extra_docker_opts or [])

        if backends is not None and comm_env is None:
            from sparkrun.orchestration.infiniband import detect_ib_for_hosts

            comm_env = detect_ib_for_hosts(
                [host], ssh_kwargs=ssh_kwargs, dry_run=dry_run, mgmt_interface=mgmt_interface, backends=backends
            ).comm_env

        # Step 1: InfiniBand detection (skip if pre-detected comm_env provided)
        if progress:
            progress.begin_runtime_steps(3)
        t0 = time.monotonic()
        if comm_env is not None:
            if progress:
                progress.step("Using pre-detected comm env")
            else:
                logger.info("Step 1/3: Using pre-detected comm env (%d vars)", len(comm_env))
        else:
            if progress:
                progress.step("Detecting InfiniBand")
            else:
                logger.info("Step 1/3: Detecting InfiniBand on %s...", host)
            if is_local:
                comm_env = detect_infiniband_local(dry_run=dry_run, mgmt_interface=mgmt_interface)
            else:
                comm_env = detect_infiniband(
                    [host],
                    ssh_kwargs=ssh_kwargs,
                    dry_run=dry_run,
                    mgmt_interface=mgmt_interface,
                )
            logger.info("Step 1/3: IB detection done (%.1fs)", time.monotonic() - t0)

        # Step 2: Launch container
        t0 = time.monotonic()
        if progress:
            progress.step("Launching container")
        else:
            logger.info(
                "Step 2/3: Launching container %s on %s (image: %s)...",
                container_name,
                host,
                image,
            )
        executor = self._resolve_executor().for_host(host)
        sparkrun_labels = executor.workload_labels_for_cluster(
            cluster_id=cluster_id,
            recipe=recipe,
            runtime=self,
            placement=placement,
            host=host,
        )
        launch_script = executor.generate_launch_script(
            image=image,
            container_name=container_name,
            command="sleep infinity",
            env=all_env,
            volumes=volumes,
            nccl_env=comm_env.get_env(host) if comm_env else None,
            extra_docker_opts=combined_docker_opts or None,
            sparkrun_labels=sparkrun_labels or None,
        )
        result = run_script_on_host(
            host,
            launch_script,
            ssh_kwargs=ssh_kwargs,
            timeout=120,
            dry_run=dry_run,
        )
        if not result.success and not dry_run:
            logger.error("Failed to launch container on %s (rc=%d):", host, result.returncode)
            for line in (result.stderr or "").rstrip().splitlines():
                logger.error("  %s", line)
            from sparkrun.orchestration.launch_diagnostics import log_launch_failure_hint

            log_launch_failure_hint(logger, result.stderr)
            from sparkrun.runtimes._cluster_ops import cleanup_solo_after_failure

            cleanup_solo_after_failure(
                executor,
                host,
                container_name,
                ssh_kwargs,
                dry_run=dry_run,
                cluster_id=cluster_id,
                reason="solo container launch failed",
            )
            return 1
        logger.info("Step 2/3: Container launched (%.1fs)", time.monotonic() - t0)

        # Pre-serve hook (e.g., apply mods to container, run pre_exec)
        config_chain = recipe.build_config_chain(overrides) if recipe else None
        from sparkrun.orchestration.hooks import build_hook_launch_context, hook_launch_scope

        hook_context = build_hook_launch_context(
            [host],
            config_chain,
            recipe=recipe,
            runtime=self.runtime_name,
            cluster_id=cluster_id,
            runtime_cache=runtime_cache,
            volumes=volumes,
        )
        with hook_launch_scope(hook_context):
            self._pre_serve(
                [(host, container_name)],
                ssh_kwargs,
                dry_run,
                recipe=recipe,
                config_chain=config_chain,
                trust=trust,
                cache_dir=cache_dir,
            )

        # Step 3: Execute serve command
        t0 = time.monotonic()
        if progress:
            progress.step("Executing serve command")
        else:
            logger.info("Step 3/3: Executing serve command in %s...", container_name)
        logger.debug("Serve command: %s", serve_command)
        foreground = None
        serve_container = container_name
        if not detached and not dry_run:
            from sparkrun.orchestration.foreground import ForegroundInstances

            foreground = ForegroundInstances.capture(executor, [(host, container_name)], ssh_kwargs, config=config)
            serve_container = foreground.target(host, container_name)
        exec_script = executor.generate_exec_serve_script(
            container_name=serve_container,
            serve_command=serve_command,
            env=all_env,
            detached=detached,
            volumes=volumes,
            sparkrun_labels=sparkrun_labels or None,
        )
        # Detached dispatch returns once the serve process is started, so a
        # wall-clock cap guards against a hung dispatch.  Foreground exec *is*
        # the serve process: it blocks for the server's lifetime and its exit
        # status is the server's, which is what lets a supervisor (systemd's
        # Restart=on-failure from ``export systemd``) react to a crash.  A cap
        # there kills every healthy foreground server after 60s (rc 124).
        if not detached:
            from sparkrun.core.coordination import release_reservations

            # The launch is done; what follows only waits on the server. The
            # host reservation must not outlive it: held for the server's
            # life, an unclean exit (power loss, OOM, SIGKILL) leaves a
            # dead-owner claim that refuses every later run on the host,
            # including the service's own restart.
            release_reservations()
        try:
            result = run_script_on_host(
                host,
                exec_script,
                ssh_kwargs=ssh_kwargs,
                timeout=60 if detached else None,
                dry_run=dry_run,
            )
        except BaseException:
            if foreground is not None:
                foreground.cleanup(failed=True)
            raise
        if foreground is not None:
            foreground.cleanup(failed=not result.success)
        logger.info("Step 3/3: Serve command dispatched (%.1fs)", time.monotonic() - t0)

        if dry_run:
            return 0

        if result.returncode != 0:
            # Serve process failed to start — print captured output
            logger.error("Serve process failed to start (rc=%d)", result.returncode)
            if result.stderr:
                for line in result.stderr.rstrip().splitlines():
                    logger.error("  %s", line)
            elif result.stdout:
                for line in result.stdout.rstrip().splitlines():
                    logger.error("  %s", line)
            from sparkrun.runtimes._cluster_ops import cleanup_solo_after_failure

            if foreground is None:
                cleanup_solo_after_failure(
                    executor,
                    host,
                    container_name,
                    ssh_kwargs,
                    dry_run=dry_run,
                    cluster_id=cluster_id,
                    reason="solo serve exec failed",
                )

        return result.returncode

    def _stop_solo(
        self,
        host: str,
        cluster_id: str = "sparkrun0",
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
    ) -> int:
        """Stop a solo workload by removing the container."""
        from sparkrun.orchestration.primitives import (
            build_ssh_kwargs,
            cleanup_containers,
            cleanup_containers_local,
            should_run_locally,
        )

        executor = self._resolve_executor()
        container_name = executor.container_name(cluster_id, "solo")
        ssh_kwargs = build_ssh_kwargs(config)
        is_local = should_run_locally(host, ssh_kwargs.get("ssh_user"))

        if is_local:
            cleanup_containers_local([container_name], dry_run=dry_run, executor=executor)
        else:
            cleanup_containers([host], [container_name], ssh_kwargs=ssh_kwargs, dry_run=dry_run, executor=executor)

        logger.info("Solo workload '%s' stopped on %s", cluster_id, host)
        return 0

    def _generate_node_script(
        self,
        image: str,
        container_name: str,
        serve_command: str,
        label: str = "node",
        env: dict[str, str] | None = None,
        volumes: dict[str, str] | None = None,
        nccl_env: dict[str, str] | None = None,
        extra_docker_opts: list[str] | None = None,
        *,
        sparkrun_labels: dict[str, str] | None = None,
    ) -> str:
        """Generate a script that launches a container with a direct entrypoint command.

        Unlike the sleep-infinity + exec pattern used in solo mode, the
        serve command runs as the container's entrypoint.  Used for native
        and RPC cluster nodes where each container runs its own serve process.

        Args:
            image: Container image reference.
            container_name: Name for the container.
            serve_command: Command to run as the container entrypoint.
            label: Human-readable label for log messages (e.g. "sglang node").
            env: Additional environment variables.
            volumes: Volume mounts (host_path -> container_path).
            nccl_env: NCCL-specific environment variables.
            extra_docker_opts: Additional ``docker run`` options.

        Returns:
            Complete bash script as a string.
        """
        return self._resolve_executor().generate_node_script(
            image=image,
            container_name=container_name,
            serve_command=serve_command,
            label=label,
            env=env,
            volumes=volumes,
            nccl_env=nccl_env,
            extra_docker_opts=extra_docker_opts,
            sparkrun_labels=sparkrun_labels,
        )

    # --- Banner / connection info ---

    def _print_cluster_banner(self, title, hosts, image, cluster_id, ports, dry_run, images_by_node=None):
        """Print standardized cluster launch banner.

        Args:
            title: Banner title (e.g. "Ray Cluster Launcher").
            hosts: All hosts in the cluster.
            image: Container image reference.
            cluster_id: Cluster identifier.
            ports: Mapping of label to value for port lines.
            dry_run: Whether this is a dry-run invocation.
            images_by_node: Optional per-node images aligned with *hosts*.  When
                they are not all the same, the banner lists them per host — a
                single ``Image:`` line would misreport which build each machine
                is actually running.
        """
        mode = "DRY-RUN" if dry_run else "LIVE"
        logger.info("=" * 60)
        logger.info("sparkrun %s", title)
        logger.info("=" * 60)
        logger.info("Cluster ID:     %s", cluster_id)
        if images_by_node and len(set(images_by_node)) > 1:
            logger.info("Images:")
            # strict=False: this is the launch banner.  A skew is reported by the
            # resolution path that owns the invariant (``resolve_image_plan`` /
            # ``resolve_image_identities``); printing must not be what raises.
            for host, node_image in zip(hosts, images_by_node, strict=False):
                logger.info("  %-14s%s", host + ":", node_image)
        else:
            logger.info("Image:          %s", image)
        logger.info("Head Node:      %s", hosts[0])
        logger.info(
            "Worker Nodes:   %s",
            ", ".join(hosts[1:]) if len(hosts) > 1 else "<none>",
        )
        for label, value in ports.items():
            logger.info("%-16s%s", label + ":", value)
        logger.info("Mode:           %s", mode)
        logger.info("=" * 60)

    def _stop_native_cluster(
        self,
        hosts: list[str],
        cluster_id: str,
        config=None,
        dry_run: bool = False,
    ) -> int:
        """Stop a native cluster by iterating ranked node containers.

        Shared implementation for runtimes using the native clustering
        strategy (SGLang, vllm-distributed) where each node has a
        ``{cluster_id}_node_{rank}`` container.

        Args:
            hosts: All hosts in the cluster.
            cluster_id: Cluster identifier.
            config: SparkrunConfig instance for SSH settings.
            dry_run: Show what would be done without executing.

        Returns:
            Exit code (0 = success).
        """
        from sparkrun.orchestration.primitives import build_ssh_kwargs
        from sparkrun.orchestration.ssh import run_remote_command

        ssh_kwargs = build_ssh_kwargs(config)
        for rank, host in enumerate(hosts):
            container_name = self._resolve_executor().node_container_name(cluster_id, rank)
            run_remote_command(
                host,
                self._resolve_executor().stop_cmd(container_name),
                timeout=30,
                dry_run=dry_run,
                **ssh_kwargs,
            )

        logger.info("Cluster '%s' stopped on %d host(s)", cluster_id, len(hosts))
        return 0

    def _run_native_cluster(
        self,
        hosts: list[str],
        image: str,
        serve_command: str = "",
        recipe=None,
        overrides=None,
        *,
        cluster_id: str = "sparkrun0",
        env: dict[str, str] | None = None,
        cache_dir: str | None = None,
        config=None,
        dry_run: bool = False,
        detached: bool = True,
        comm_env: ClusterCommEnv | None = None,
        ib_ip_map: dict[str, str] | None = None,
        ib_iface_map: dict[str, str] | None = None,
        init_port: int = 25000,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        banner_title: str = "Native Cluster Launcher",
        port_label: str = "Init Port",
        node_label: str = "node",
        progress=None,
        extra_docker_opts: list[str] | None = None,
        backends: "dict[str, BackendBundle] | None" = None,
        trust: bool = False,
        **kwargs,
    ) -> int:
        """Orchestrate a multi-node native cluster (shared by SGLang, vLLM distributed).

        Uses the two-phase launch pattern (sleep infinity + exec) so that
        ``_pre_serve`` hooks (e.g. ``pre_exec`` from recipes) run between
        container startup and serve execution — identical to solo mode.

        Steps:
        1. Clean up existing containers on all hosts.
        2. Detect InfiniBand on all hosts (parallel).
        3. Detect head node IP.
        4. Launch ALL containers with ``sleep infinity``.
        5. Run pre-serve hooks (pre_exec) on all containers.
        6. Exec head serve command, wait for init port.
        7. Exec worker serve commands in parallel.

        Args:
            hosts: All hosts in the cluster (first = head).
            image: Container image reference.
            serve_command: Unused (commands are generated per-node).
            recipe: The loaded recipe.
            overrides: CLI override values.
            cluster_id: Cluster identifier for container naming.
            env: Additional environment variables from the recipe.
            cache_dir: HuggingFace cache directory path.
            config: SparkrunConfig instance for SSH settings.
            dry_run: Show what would be done without executing.
            detached: Run serve command in background.
            nccl_env: Pre-detected NCCL environment variables.
            init_port: Coordination port for distributed init.
            skip_keys: Config keys to omit from generated commands.
            banner_title: Title for the launch banner.
            port_label: Label for the port in the banner (e.g. "Init Port").
            node_label: Label for nodes in log messages (e.g. "sglang node").
            progress: Optional LaunchProgress for structured output.
            extra_docker_opts: Additional docker run arguments.
        """
        from sparkrun.runtimes._cluster_ops import ClusterContext, run_native_cluster

        topology = kwargs.pop("topology", None)
        cluster = kwargs.pop("cluster", None)
        placement = kwargs.pop("placement", None)
        runtime_cache = kwargs.pop("runtime_cache", None)
        images_by_node = kwargs.pop("images_by_node", None)
        platform_env_by_host = kwargs.pop("platform_env_by_host", None)
        ctx = ClusterContext.build(
            runtime=self,
            hosts=hosts,
            image=image,
            cluster_id=cluster_id,
            env=env,
            cache_dir=cache_dir,
            config=config,
            dry_run=dry_run,
            topology=topology,
            cluster=cluster,
            recipe=recipe,
            placement=placement,
            runtime_cache=runtime_cache,
            images_by_node=images_by_node,
            platform_env_by_host=platform_env_by_host,
        )
        if recipe is None:
            raise ValueError("Native cluster launch requires a recipe")
        return run_native_cluster(
            runtime=self,
            ctx=ctx,
            recipe=recipe,
            overrides=overrides,
            comm_env=comm_env,
            ib_ip_map=ib_ip_map,
            ib_iface_map=ib_iface_map,
            init_port=init_port,
            skip_keys=skip_keys,
            banner_title=banner_title,
            port_label=port_label,
            node_label=node_label,
            detached=detached,
            follow=kwargs.get("follow", True),
            progress=progress,
            extra_docker_opts=extra_docker_opts,
            backends=backends,
            trust=trust,
            cache_dir=cache_dir,
        )

    def _print_connection_info(self, hosts, cluster_id, *, per_node_logs=False):
        """Print standardized post-launch connection info.

        Args:
            hosts: All hosts in the cluster.
            cluster_id: Cluster identifier.
            per_node_logs: If True, print per-node ``docker logs`` commands
                using ranked container names (for native-cluster runtimes).
        """
        logger.info("=" * 60)
        logger.info("Cluster launched successfully. Nodes: %d", len(hosts))
        logger.info("")
        logger.info("To view logs:    sparkrun logs <recipe> --hosts %s", ",".join(hosts))
        logger.info("To stop cluster: sparkrun stop <recipe> --hosts %s", ",".join(hosts))
        if per_node_logs:
            logger.info("")
            for rank, host in enumerate(hosts):
                logger.info(
                    "  Node %d: ssh %s 'docker logs %s'",
                    rank,
                    host,
                    self._resolve_executor().node_container_name(cluster_id, rank),
                )
        logger.info("=" * 60)

    # --- Runtime version detection ---

    def version_commands(self) -> dict[str, str]:
        """Return label→shell command pairs for version detection.

        Base implementation provides common GPU stack versions.
        Subclasses should call super() and add runtime-specific entries.

        **There are two NCCL versions in a container and they routinely
        differ**, so neither is reported under a bare ``nccl``. ``torch.cuda
        .nccl.version()`` is the version torch was *compiled against* — its
        bundled ``nvidia-nccl-cu*`` wheel — while an engine's own communicator
        (vLLM's ``pynccl``) ``dlopen``s ``libnccl.so.2`` through the dynamic
        loader and gets whatever the image installed system-wide. Observed on
        the eugr b12x nightly: torch says 2.29.7, the loaded library is 2.31.2,
        and 2.31.2 is what performs every all-reduce in the workload.

        Reporting only torch's answer named the one library that is *not* doing
        the work — in job metadata and in the benchmark artifact, where the NCCL
        version is exactly what a collective hang or an all-reduce regression
        gets investigated against. So both are reported under names that say
        which is which, and the compiled-vs-loaded gap becomes visible instead
        of being silently resolved in favour of the wrong one.

        Both are normalized to dotted strings so they are comparable to each
        other and to what engines print; ``nccl`` previously emitted a Python
        tuple repr (``(2, 29, 7)``).
        """
        return {
            "cuda": "nvcc --version 2>/dev/null | grep 'release' | sed 's/.*release //' | sed 's/,.*//' || nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo unknown",
            "python": "python3 --version 2>/dev/null | awk '{print $2}' || echo unknown",
            "torch": "python3 -c 'import torch; print(torch.__version__)' 2>/dev/null || echo unknown",
            "nccl_torch": "python3 -c 'import torch;print(\".\".join(map(str,torch.cuda.nccl.version())))' 2>/dev/null || echo unknown",
            # NCCL_VERSION packs as major*10000 + minor*100 + patch, except for
            # <= 2.8 which used major*1000; 20900 is the unambiguous boundary
            # (a 1000-based code never reaches it).
            "nccl_lib": 'python3 -c \'import ctypes;v=ctypes.c_int();ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(v));n=v.value;b=10000 if n>=20900 else 1000;print("%d.%d.%d"%(n//b,n%b//100,n%100))\' 2>/dev/null || echo unknown',
        }

    def _collect_runtime_info(
        self,
        host: str,
        container_name: str,
        ssh_kwargs: dict,
        dry_run: bool = False,
        builder=None,
    ) -> dict[str, str]:
        """Run version commands inside a container, return {label: version}.

        Builds a single bash script from :meth:`version_commands`, executes
        it inside the container via ``docker exec``, and parses the output.
        When a *builder* is provided, its :meth:`version_info_commands` are
        appended to the same script using delimited blocks, and the raw
        output is post-processed via :meth:`builder.process_version_info`.
        All exceptions are caught — version capture never blocks a launch.
        """
        if dry_run:
            return {}
        cmds = self.version_commands()
        builder_cmds = builder.version_info_commands() if builder else {}
        if not cmds and not builder_cmds:
            return {}

        # Build an inner script that runs inside the container.
        # Each command outputs a SPARKRUN_VER_KEY=<value> line.  Only the last
        # non-empty line of a command's output is kept: images that patch the
        # engine at import time print banners to stdout before the version
        # (observed: "[replicated_split] armed for ..."), and the parser below
        # reads one line per key.
        inner_lines = ["#!/bin/bash"]
        for key, cmd in sorted(cmds.items()):
            inner_lines.append("echo \"SPARKRUN_VER_%s=$( { %s; } | awk 'NF {last=$0} END {print last}')\"" % (key.upper(), cmd))

        # Builder commands use delimited blocks for multi-line output.
        for label, cmd in sorted(builder_cmds.items()):
            inner_lines.append('echo "SPARKRUN_BUILDER_START_%s"' % label)
            inner_lines.append(cmd)
            inner_lines.append('echo "SPARKRUN_BUILDER_END_%s"' % label)

        inner_script = "\n".join(inner_lines)

        # Pass the inner script via the executor's exec context.
        # This replaces the hardcoded `docker exec` and correctly utilizes
        # b64_wrap_bash internally (for DockerExecutor) to avoid quoting issues.
        outer_script = self._resolve_executor().exec_cmd(
            container_name=container_name,
            command=inner_script,
            detach=False,
        )

        try:
            from sparkrun.orchestration.primitives import run_script_on_host

            result = run_script_on_host(host, outer_script, ssh_kwargs=ssh_kwargs, timeout=30, dry_run=False)
            if result.returncode != 0:
                logger.debug("Version collection failed (rc=%d): %s", result.returncode, result.stderr)
                return {}
            info = {}
            # Parse runtime SPARKRUN_VER_ lines
            for line in result.stdout.splitlines():
                if line.startswith("SPARKRUN_VER_"):
                    key_val = line.removeprefix("SPARKRUN_VER_")
                    if "=" in key_val:
                        k, v = key_val.split("=", 1)
                        v = v.strip()
                        if v and v != "unknown":
                            info[k.lower()] = v

            # Extract builder delimited blocks and post-process
            if builder and builder_cmds:
                raw_builder: dict[str, str] = {}
                stdout = result.stdout
                for label in builder_cmds:
                    start_marker = "SPARKRUN_BUILDER_START_%s" % label
                    end_marker = "SPARKRUN_BUILDER_END_%s" % label
                    start_idx = stdout.find(start_marker)
                    end_idx = stdout.find(end_marker)
                    if start_idx >= 0 and end_idx > start_idx:
                        block = stdout[start_idx + len(start_marker) : end_idx]
                        # Strip the leading newline from the marker line
                        if block.startswith("\n"):
                            block = block[1:]
                        # Strip trailing newline before end marker
                        if block.endswith("\n"):
                            block = block[:-1]
                        raw_builder[label] = block
                try:
                    builder_info = builder.process_version_info(raw_builder)
                    # Merge builder results (don't overwrite runtime keys)
                    for k, v in builder_info.items():
                        if k not in info:
                            info[k] = v
                except Exception:
                    logger.debug("Builder version info processing failed", exc_info=True)

            logger.debug("Collected runtime info: %s", info)
            return info
        except Exception:
            logger.debug("Version collection error", exc_info=True)
            return {}

    def __repr__(self) -> str:
        return "%s(runtime_name=%r)" % (self.__class__.__name__, self.runtime_name)
