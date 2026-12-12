"""llama.cpp runtime for sparkrun via llama-server."""

from __future__ import annotations

from sparkrun.core.operation import submit as _operation_submit

import logging
from typing import Any, TYPE_CHECKING

from sparkrun.core.config import SparkrunConfig
from sparkrun.runtimes._util import resolve_api_key
from sparkrun.core.validation import RecipeIssue
from sparkrun.runtimes.base import RuntimePlugin

if TYPE_CHECKING:
    from sparkrun.core.recipe import Recipe
    from sparkrun.orchestration.comm_env import ClusterCommEnv

logger = logging.getLogger(__name__)

# llama-server CLI flag mapping (recipe key -> CLI flag)
_LLAMA_CPP_FLAG_MAP = {
    "port": "--port",
    "host": "--host",
    "ctx_size": "--ctx-size",
    "n_gpu_layers": "--n-gpu-layers",
    "parallel": "--parallel",
    "threads": "--threads",
    "chat_template": "--chat-template",
    "reasoning_format": "--reasoning-format",
    "split_mode": "--split-mode",
    "served_model_name": "--alias",
    "api_key": "--api-key",
    # Sampling controls — let command-less recipes specify them via defaults.
    "top_p": "--top-p",
    "top_k": "--top-k",
    "temperature": "--temp",
    "min_p": "--min-p",
    "presence_penalty": "--presence-penalty",
    # ``flash_attn`` is valued in modern llama.cpp (``on``/``off``/``auto``).
    # Listed here so flag-stripping treats it as valued; emission is handled
    # by ``_special_flags`` to normalise bool/string values.
    "flash_attn": "--flash-attn",
}

# Defaults injected when not set in recipe config
_LLAMA_CPP_DEFAULTS = {
    "split_mode": "layer",
    # Serves Prometheus /metrics for the runtime metrics API and the monitor;
    # ``-o metrics=false`` turns it off. Templates are rendered as written.
    "metrics": True,
}

# Boolean flags (present when truthy, absent when falsy)
_LLAMA_CPP_BOOL_FLAGS = {
    "cont_batching": "--cont-batching",
    "no_webui": "--no-webui",
    "jinja": "--jinja",
    "metrics": "--metrics",
}

# Keys with bespoke emission logic (handled by ``_special_flags``), excluded
# from the generic ``build_flags_from_map`` pass to avoid double emission.
#   * ``flash_attn`` — valued, with bool compatibility (True→on, False→off).
#   * ``webui`` / ``mmap`` — inverted booleans (emit ``--no-webui`` /
#     ``--no-mmap`` only when explicitly disabled; default-on emits nothing).
_LLAMA_CPP_SPECIAL_KEYS = frozenset({"flash_attn", "webui", "mmap"})

# Short-form flag aliases recognised when stripping flags from rendered
# command templates (e.g. ``-a`` is the short form of ``--alias``).
_LLAMA_CPP_FLAG_ALIASES: dict[str, list[str]] = {
    "served_model_name": ["-a"],
}

# Default RPC port for llama.cpp distributed inference
_DEFAULT_RPC_PORT = 50052

# first party images for special handling -- TODO: ensure specific tag for image available as label for spark-arena snapshot
_FIRST_PARTY_IMAGES = (
    "scitrera/dgx-spark-llama-cpp:latest",
    "ghcr.io/spark-arena/dgx-llama-cpp:latest",
)


class LlamaCppRuntime(RuntimePlugin):
    """llama.cpp runtime using llama-server for GGUF model inference.

    Provides lightweight inference via llama-server with OpenAI-compatible
    API.  Supports GGUF quantized models loaded directly from HuggingFace
    (e.g. ``Qwen/Qwen3-1.7B-GGUF:Q4_K_M``) or from local paths.

    **Solo mode**: Single-node inference using ``_run_solo`` (sleep infinity
    + exec).

    **Cluster mode** (experimental): Multi-node tensor-parallel inference
    via llama.cpp RPC.  Worker nodes run ``rpc-server`` and the head node
    runs ``llama-server --rpc worker1:port,worker2:port,...``.

    **Parallelism mapping**: In llama.cpp ``--split-mode`` selects the
    strategy.  ``--tp`` (tensor parallel) maps to ``--split-mode row``
    and ``--pp`` (pipeline parallel) maps to ``--split-mode layer``.
    They cannot be used simultaneously.
    """

    required_feature_flag = "runtime.llama_cpp"

    runtime_name = "llama-cpp"
    default_image_prefix = "scitrera/dgx-spark-llama-cpp"

    def known_config_keys(self) -> frozenset[str]:
        """Flag-map keys, bool toggles, and the bespoke-emission keys.

        ``_LLAMA_CPP_SPECIAL_KEYS`` (``flash_attn`` / ``webui`` / ``mmap``)
        are emitted by ``_special_flags`` rather than the generic map pass,
        and ``mmproj`` is resolved into a container path by the launcher.
        See :func:`sparkrun.core.launcher.report_unmapped_config_keys`.
        """
        return frozenset(_LLAMA_CPP_FLAG_MAP) | frozenset(_LLAMA_CPP_BOOL_FLAGS) | _LLAMA_CPP_SPECIAL_KEYS | {"mmproj"}

    def serve_flag_map(self):
        return {**_LLAMA_CPP_FLAG_MAP, **_LLAMA_CPP_BOOL_FLAGS}

    def log_vocabulary(self):
        """llama.cpp's ``0.00.035.064 I llama_model_load: …`` (common/log: timestamp, level letter)."""
        from sparkrun.core.log_vocabulary import LogRule, LogVocabulary

        return LogVocabulary(
            rules=(
                LogRule(r"\b(?:llama|common|ggml|metal|cuda|vulkan|sycl|tokeniz|model)\w*(?=:)", "process"),
                LogRule(r"\b\w{2,20}: (\d[\d.]*)", "data", group=1),  # n_ctx: 4096
            ),
            signature=r"^(?:\[\d[\d.]*\]\s*|\d[\d.]+\s+)[IWEDC]\s",
            aliases=("llamacpp",),
        )

    def runtime_metrics_spec(self, context):
        """llama-server's Prometheus ``/metrics`` (served with ``--metrics``).

        Structured recipes enable it by default. A template without the flag
        answers 404 and a server with ``--api-key`` answers 401; the reader
        reports both as unsupported rather than polling them.
        """
        from sparkrun.core.runtime_metrics import WellKnownMetrics as M
        from sparkrun.runtimes._prometheus_metrics import SeriesMapping as S, prometheus_metrics_spec

        return prometheus_metrics_spec(
            (
                S(M.ACTIVE_REQUESTS, "requests", "gauge", ("llamacpp:requests_processing",)),
                S(M.PENDING_REQUESTS, "requests", "gauge", ("llamacpp:requests_deferred",)),
                S(M.PREFILL_TOKENS_TOTAL, "tokens", "counter", ("llamacpp:prompt_tokens_total",)),
                S(M.GENERATED_TOKENS_TOTAL, "tokens", "counter", ("llamacpp:tokens_predicted_total",)),
                S(M.KV_CACHE_USED_FRACTION, "fraction", "gauge", ("llamacpp:kv_cache_usage_ratio",)),
            ),
        )

    # RPC workers talk to the head over llama.cpp's own RPC protocol rather than
    # sharing a process group, so a worker genuinely may run a different build.
    supports_heterogeneous_images = True

    def cluster_strategy(self) -> str:
        """llama.cpp uses native RPC-based distribution, not Ray."""
        return "native"

    def presynced_gguf_overrides(self, recipe, cache_dir: str) -> dict[str, Any]:
        """Resolve the multimodal projector (mmproj) beside a pre-synced GGUF.

        The selector lives in ``runtime_config`` (the top-level ``mmproj:`` key
        is swept there). The resolved container path lands in the override
        layer so ``{mmproj}`` substitutes and ``--mmproj`` is auto-injected.
        """
        from sparkrun.models.download import resolve_mmproj_container_path

        selector = recipe.runtime_config.get("mmproj")
        if selector is not None and str(selector).lower() in ("false", "none", "off", "no", "0", "disable", "disabled"):
            return {}
        path = resolve_mmproj_container_path(recipe.model, cache_dir, selector=None if selector is None else str(selector))
        if not path:
            return {}
        logger.info("mmproj projector resolved, container path: %s", path)
        return {"_mmproj_path": path, "mmproj": path}

    def managed_rendezvous_flags(self) -> tuple[str, ...]:
        """``--rpc`` carries the worker address list, built from the placement.

        The whole set is one flag, and it shares no spelling with any other
        runtime — llama.cpp's workers are ``rpc-server`` processes the head
        dials out to, not ranks in a process group.
        """
        return ("--rpc",)

    def resolve_api_key(
        self,
        recipe: "Recipe",
        overrides: dict | None = None,
    ) -> str | None:
        """Resolve the llama-server ``--api-key`` value for proxy/discovery use.

        Delegates to :func:`sparkrun.runtimes._util.resolve_api_key` with
        ``env_var="LLAMA_API_KEY"`` and ``flag_name="--api-key"``.
        """
        return resolve_api_key(recipe, overrides, "LLAMA_API_KEY", "--api-key")

    # --- Parallelism helpers ---

    @staticmethod
    def _resolve_split_mode(config) -> str | None:
        """Derive ``--split-mode`` from tensor/pipeline parallelism settings.

        In llama.cpp ``--split-mode row`` ≈ tensor parallelism and
        ``--split-mode layer`` ≈ pipeline parallelism.  They are
        mutually exclusive.

        Returns:
            ``"row"`` when tensor_parallel is set, ``"layer"`` when
            pipeline_parallel is set, or ``None`` to fall through to
            recipe defaults.

        Raises:
            ValueError: If both tensor_parallel and pipeline_parallel
                are present in the config.
        """
        tp = config.get("tensor_parallel")
        pp = config.get("pipeline_parallel")

        if tp is not None and pp is not None:
            tp_val, pp_val = int(tp), int(pp)
            # Both > 1 is genuinely mutually exclusive
            if tp_val > 1 and pp_val > 1:
                raise ValueError(
                    "llama.cpp does not support tensor_parallel and pipeline_parallel "
                    "simultaneously; use --tp for row splitting or --pp for layer "
                    "splitting, not both"
                )
            # One > 1 and the other == 1: the 1 is a no-op, use the active one
            if tp_val > 1:
                return "row"
            if pp_val > 1:
                return "layer"
            # Both are 1 — no override needed (falls through to _LLAMA_CPP_DEFAULTS)
            return None

        if tp is not None:
            return "row" if int(tp) > 1 else None
        if pp is not None:
            return "layer" if int(pp) > 1 else None
        return None

    @staticmethod
    def _inject_split_mode_in_command(command: str, split_mode: str) -> str:
        """Strip existing ``--split-mode`` from *command* and append the correct one."""
        import re

        command = re.sub(r"(?<!\S)--split-mode(?:=|\s+)\S+", "", command).strip()
        return RuntimePlugin.append_args(command, "--split-mode %s" % split_mode)

    @staticmethod
    def _special_flags(config, skip_keys: set[str] | frozenset[str] = frozenset()) -> list[str]:
        """Emit flags with bespoke value handling (see ``_LLAMA_CPP_SPECIAL_KEYS``).

        ``flash_attn`` is valued in modern llama.cpp; booleans are normalised
        (``True`` → ``on``, ``False`` → ``off``) while strings pass through.
        ``webui`` and ``mmap`` are inverted toggles — ``--no-webui`` /
        ``--no-mmap`` are emitted only when the value is explicitly falsy.
        """
        from scitrera_app_framework import ext_parse_bool

        parts: list[str] = []

        if "flash_attn" not in skip_keys:
            fa = config.get("flash_attn")
            if fa is not None:
                if isinstance(fa, bool):
                    parts.extend(["--flash-attn", "on" if fa else "off"])
                else:
                    parts.extend(["--flash-attn", str(fa)])

        if "webui" not in skip_keys:
            webui = config.get("webui")
            if webui is not None and not ext_parse_bool(webui):
                parts.append("--no-webui")

        if "mmap" not in skip_keys:
            mmap = config.get("mmap")
            if mmap is not None and not ext_parse_bool(mmap):
                parts.append("--no-mmap")

        return parts

    @staticmethod
    def _inject_mmproj(command: str, mmproj_path: str | None) -> str:
        """Append ``--mmproj <path>`` to *command* when not already present.

        The projector path is resolved by the launcher and exposed via
        ``config["_mmproj_path"]``.  Recipes that already reference it
        explicitly (literal ``--mmproj`` or via the ``{mmproj}`` placeholder)
        are left untouched, so this only fills in the auto case.
        """
        if not mmproj_path or RuntimePlugin.command_has_flag(command, "--mmproj"):
            return command
        return RuntimePlugin.append_args(command, "--mmproj %s" % mmproj_path)

    def prepare(
        self,
        recipe: Recipe,
        hosts: list[str],
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
        transfer_mode: str = "auto",
        overrides: dict[str, Any] | None = None,
    ) -> None:
        # if multiple hosts, then we patch distribution config to only distribute model to head node
        # (llama.cpp RPC distributes model from head node to other nodes)
        if len(hosts) > 1:
            # TODO: verify correct model, etc. (for now, this should be relatively safe though)
            recipe.distribution_config.models.entries[0].target = [0]
        return

    # --- Command generation ---

    def generate_command(
        self,
        recipe: Recipe,
        overrides: dict[str, Any],
        is_cluster: bool,
        num_nodes: int = 1,
        head_ip: str | None = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Generate the llama-server command.

        When a pre-resolved GGUF path is available (``_gguf_model_path``
        in overrides / config), the ``model`` override contains the
        container-internal cache path.  The recipe command template is
        still rendered normally (``{model}`` resolves to the cache path),
        but ``-hf`` is switched to ``-m`` since the model is now a local
        file rather than a HuggingFace download spec.

        TP/PP parallelism settings are resolved into ``--split-mode``
        automatically (row for TP, layer for PP).
        """
        # Translate max_model_len → ctx_size so the cross-runtime CLI flag
        # works transparently (vLLM/SGLang use max_model_len, llama.cpp uses ctx_size).
        # This covers both CLI overrides and recipe defaults, and applies to
        # both template-rendered and structured command paths.
        if "ctx_size" not in overrides:
            if "max_model_len" in overrides:
                overrides = {**overrides, "ctx_size": overrides["max_model_len"]}
            else:
                # Check recipe defaults for max_model_len
                config = recipe.build_config_chain(overrides)
                max_model_len = config.get("max_model_len")
                if max_model_len is not None and config.get("ctx_size") is None:
                    overrides = {**overrides, "ctx_size": max_model_len}

        config = recipe.build_config_chain(overrides)
        split_mode = self._resolve_split_mode(config)
        gguf_path = config.get("_gguf_model_path")

        # If recipe has an explicit command template, render it
        rendered = recipe.render_command(config)
        if rendered:
            if gguf_path:
                # Template rendered with the GGUF cache path as {model},
                # but -hf expects a HF repo spec, not a local file.
                # Switch to -m (model file path) instead.
                rendered = rendered.replace("-hf ", "-m ", 1)
            # Override --split-mode when TP/PP forces a specific strategy
            if split_mode is not None:
                rendered = self._inject_split_mode_in_command(rendered, split_mode)
            rendered = self._augment_served_model_name(
                rendered,
                config,
                "--alias",
                skip_keys,
            )
            if skip_keys:
                all_flags = {**_LLAMA_CPP_FLAG_MAP, **_LLAMA_CPP_BOOL_FLAGS}
                rendered = self.strip_flags_from_command(
                    rendered,
                    skip_keys,
                    all_flags,
                    set(_LLAMA_CPP_BOOL_FLAGS),
                    flag_aliases=_LLAMA_CPP_FLAG_ALIASES,
                )
            # Auto-inject the multimodal projector when the recipe didn't
            # reference it explicitly (literal --mmproj or {mmproj}).
            mmproj_path = config.get("_mmproj_path")
            rendered = self._inject_mmproj(rendered, str(mmproj_path) if mmproj_path is not None else None)
            return rendered

        # Otherwise, build command from structured defaults
        return self._build_command(recipe, config, skip_keys=skip_keys, split_mode_override=split_mode)

    def _build_command(
        self, recipe: Recipe, config, skip_keys: set[str] | frozenset[str] = frozenset(), split_mode_override: str | None = None
    ) -> str:
        """Build the llama-server command from structured config."""
        from scitrera_app_framework.api import Variables, EnvPlacement

        # TP/PP → split_mode takes highest priority, then config, then defaults.
        # Export config to dict first — Variables cannot nest as a source
        # because its .get() returns None for missing keys instead of raising
        # KeyError, which stops the outer chain from checking later sources.
        config_dict = config.export_all_variables() if isinstance(config, Variables) else config
        parallelism_layer = {"split_mode": split_mode_override} if split_mode_override else {}
        config = Variables(sources=(parallelism_layer, config_dict, _LLAMA_CPP_DEFAULTS), env_placement=EnvPlacement.IGNORED)

        model = recipe.model

        # Check for pre-resolved GGUF path from distribution pre-sync
        gguf_path = config.get("_gguf_model_path")

        # Determine model source flag:
        #   - Pre-synced GGUF -> -m <container_cache_path>
        #   - Local .gguf path -> -m <path>
        #   - HuggingFace repo (contains '/') -> -hf <repo>
        if gguf_path:
            parts = ["llama-server", "-m", str(gguf_path)]
        elif model and model.lower().endswith(".gguf"):
            parts = ["llama-server", "-m", model]
        elif model and "/" in model:
            parts = ["llama-server", "-hf", model]
        else:
            parts = ["llama-server", "-m", model or ""]

        # Multimodal projector for vision GGUF models (resolved by the launcher).
        mmproj_path = config.get("_mmproj_path")
        if mmproj_path and "mmproj" not in skip_keys:
            parts.extend(["--mmproj", str(mmproj_path)])

        # Add valued and boolean flags from config.  Keys with bespoke emission
        # (flash_attn / webui / mmap) are skipped here and handled separately.
        all_flags = {**_LLAMA_CPP_FLAG_MAP, **_LLAMA_CPP_BOOL_FLAGS}
        generic_skip = set(skip_keys) | _LLAMA_CPP_SPECIAL_KEYS
        parts.extend(
            self.build_flags_from_map(
                config,
                all_flags,
                bool_keys=set(_LLAMA_CPP_BOOL_FLAGS),
                skip_keys=generic_skip,
            )
        )
        parts.extend(self._special_flags(config, skip_keys=skip_keys))

        return " ".join(parts)

    def _build_rpc_head_command(
        self, recipe: Recipe, config, worker_hosts: list[str], rpc_port: int, skip_keys: set[str] | frozenset[str] = frozenset()
    ) -> str:
        """Build the llama-server head command with --rpc for worker nodes."""
        base = self._build_command(recipe, config, skip_keys=skip_keys)
        rpc_addrs = ",".join("%s:%d" % (h, rpc_port) for h in worker_hosts)
        return self.append_args(base, "--rpc %s" % rpc_addrs)

    @staticmethod
    def _build_rpc_worker_command(rpc_port: int) -> str:
        """Build the rpc-server command for a worker node."""
        return "rpc-server --host 0.0.0.0 --port %d" % rpc_port

    def version_commands(self) -> dict[str, str]:
        cmds = super().version_commands()
        cmds["llama_cpp"] = "llama-server --version 2>/dev/null | head -1 || echo unknown"
        return cmds

    def validate_recipe(self, recipe: Recipe) -> list[str | RecipeIssue]:
        """Validate llama.cpp-specific recipe fields.

        llama.cpp distributes across nodes via ``--split-mode row`` (TP)
        or ``--split-mode layer`` (PP) but cannot combine the two on the
        same job, and has no native multi-replica DP coordination.
        """
        issues = super().validate_recipe(recipe)
        defaults = recipe.defaults or {}
        tp = defaults.get("tensor_parallel")
        pp = defaults.get("pipeline_parallel")
        if tp and pp and int(tp) > 1 and int(pp) > 1:
            issues.append(
                self.recipe_error(
                    "tensor_parallel and pipeline_parallel are mutually "
                    "exclusive; use one for --split-mode row (TP) or layer (PP), not both"
                )
            )
        dp = defaults.get("data_parallel")
        if dp is not None and int(dp) > 1:
            issues.append(
                self.recipe_error(
                    "data_parallel > 1 is not supported (got %d); llama.cpp has no native multi-replica DP coordination" % int(dp)
                )
            )
        return issues

    # --- Log following hooks ---

    def _head_container_name(self, cluster_id: str) -> str:
        """llama.cpp names the head container ``{cluster_id}_head``."""
        return self._container_name(cluster_id, "head")

    # --- Cluster stop ---

    def _stop_cluster(
        self,
        hosts: list[str],
        cluster_id: str,
        config=None,
        dry_run: bool = False,
    ) -> int:
        """Stop a llama.cpp RPC cluster."""
        from sparkrun.orchestration.primitives import build_ssh_kwargs
        from sparkrun.orchestration.ssh import run_remote_command

        ssh_kwargs = build_ssh_kwargs(config)

        # Stop head
        head_container = self._container_name(cluster_id, "head")
        run_remote_command(
            hosts[0],
            self._resolve_executor().stop_cmd(head_container),
            timeout=30,
            dry_run=dry_run,
            **ssh_kwargs,
        )

        # Stop workers
        for host in hosts[1:]:
            worker_container = self._container_name(cluster_id, "worker")
            run_remote_command(
                host,
                self._resolve_executor().stop_cmd(worker_container),
                timeout=30,
                dry_run=dry_run,
                **ssh_kwargs,
            )

        logger.info("llama.cpp cluster '%s' stopped on %d host(s)", cluster_id, len(hosts))
        return 0

    @staticmethod
    def _container_name(cluster_id: str, role: str) -> str:
        """Generate container name: ``{cluster_id}_{role}``."""
        return "%s_%s" % (cluster_id, role)

    # --- Cluster launch ---

    def _run_cluster(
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
        comm_env: "ClusterCommEnv | None" = None,
        ib_ip_map: dict[str, str] | None = None,
        rpc_port: int = _DEFAULT_RPC_PORT,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        extra_docker_opts: list[str] | None = None,
        **kwargs,
    ) -> int:
        """Orchestrate a multi-node llama.cpp cluster using RPC.

        Uses the two-phase launch pattern (sleep infinity + exec) so that
        ``_pre_serve`` hooks (e.g. ``pre_exec`` from recipes) run between
        container startup and serve execution.

        Steps:
        1. Clean up existing containers on all hosts.
        2. Detect InfiniBand on all hosts (parallel).
        3. Launch ALL containers with ``sleep infinity``.
        4. Run pre-serve hooks (pre_exec) on all containers.
        5. Exec RPC workers, wait for RPC ports.
        6. Exec llama-server on head with --rpc pointing to workers.

        .. note:: Experimental. The llama.cpp RPC backend is still evolving.
        """
        if recipe is None:
            raise ValueError("RPC cluster launch requires a recipe")
        import time
        from sparkrun.runtimes._cluster_ops import (
            ClusterContext,
            cleanup_after_failure,
            cleanup_named_containers,
            detect_ib_with_ips,
            dump_serve_log,
            launch_containers_parallel,
            run_pre_serve_hooks,
            exec_serve_on_container,
        )
        from sparkrun.orchestration.primitives import wait_for_port
        from sparkrun.orchestration.ssh import run_remote_script

        logger.warning("llama.cpp RPC clustering is EXPERIMENTAL. Behavior may change in future versions.")

        progress = kwargs.pop("progress", None)
        cluster = kwargs.pop("cluster", None)
        backends = kwargs.pop("backends", None)
        trust = kwargs.pop("trust", False)
        placement = kwargs.pop("placement", None)
        runtime_cache = kwargs.pop("runtime_cache", None)
        platform_env_by_host = kwargs.pop("platform_env_by_host", None)
        images_by_node = kwargs.pop("images_by_node", None)

        executor = self._resolve_executor()
        ctx = ClusterContext.build(
            self,
            hosts,
            image,
            cluster_id,
            env,
            cache_dir,
            config,
            dry_run,
            cluster=cluster,
            recipe=recipe,
            placement=placement,
            runtime_cache=runtime_cache,
            images_by_node=images_by_node,
            platform_env_by_host=platform_env_by_host,
        )
        head_container = self._container_name(cluster_id, "head")
        worker_container_name = self._container_name(cluster_id, "worker")

        self._print_cluster_banner(
            "llama.cpp RPC Cluster Launcher (EXPERIMENTAL)",
            hosts,
            image,
            cluster_id,
            {"RPC Port": rpc_port},
            dry_run,
            images_by_node=ctx.images_by_node,
        )

        if progress:
            progress.begin_runtime_steps(6)

        # Step 1: Cleanup
        t0 = time.monotonic()
        if progress:
            progress.step("Cleaning up existing containers")
        else:
            logger.info("Step 1/6: Cleaning up existing containers for cluster '%s'...", cluster_id)
        cleanup_named_containers(ctx, [head_container, worker_container_name], self._resolve_executor())
        logger.info("Step 1/6: Cleanup done (%.1fs)", time.monotonic() - t0)

        # Step 2: InfiniBand detection (also resolves IB IPs for RPC routing)
        t0 = time.monotonic()
        if progress:
            progress.step("Detecting InfiniBand")
        else:
            logger.info("Step 2/6: InfiniBand detection...")
        comm_env, ib_ip_map, _ib_iface_map = detect_ib_with_ips(ctx, comm_env, ib_ip_map, backends=backends)
        logger.info("Step 2/6: IB step done (%.1fs)", time.monotonic() - t0)

        # Resolve worker RPC addresses: prefer IB IPs for high-speed fabric
        rpc_hosts = []
        for h in ctx.worker_hosts:
            ib_ip = ib_ip_map.get(h)
            if ib_ip:
                logger.info("  Worker %s RPC via IB: %s", h, ib_ip)
                rpc_hosts.append(ib_ip)
            else:
                logger.info("  Worker %s RPC via management IP (no IB)", h)
                rpc_hosts.append(h)

        # Step 3: Launch ALL containers with sleep infinity
        t0 = time.monotonic()
        if progress:
            progress.step("Launching containers")
        else:
            logger.info("Step 3/6: Launching containers with sleep infinity on all %d host(s)...", len(hosts))

        all_containers: list[tuple[str, str]] = [(ctx.head_host, head_container)]
        for host in ctx.worker_hosts:
            all_containers.append((host, worker_container_name))

        combined_docker_opts = (self.get_extra_docker_opts() or []) + (extra_docker_opts or [])
        # llama.cpp uses role-based container names (head, worker) rather
        # than ranked ones, so we don't emit per-container rank labels —
        # workload_labels_for_cluster picks up cluster_id + recipe + runtime.
        rc = launch_containers_parallel(
            ctx,
            all_containers,
            executor,
            comm_env,
            extra_docker_opts=combined_docker_opts or None,
            runtime=self,
            recipe=recipe,
        )
        if rc != 0:
            return rc
        logger.info("Step 3/6: All containers launched (%.1fs)", time.monotonic() - t0)

        # Step 4: Pre-serve hooks (pre_exec)
        t0 = time.monotonic()
        if progress:
            progress.step("Running pre-serve hooks")
        else:
            logger.info("Step 4/6: Running pre-serve hooks...")
        run_pre_serve_hooks(self, ctx, all_containers, recipe, overrides, trust=trust, cache_dir=cache_dir)
        logger.info("Step 4/6: Pre-serve hooks done (%.1fs)", time.monotonic() - t0)

        # Step 5: Exec RPC workers and wait for RPC ports
        t0 = time.monotonic()
        config_chain = recipe.build_config_chain(overrides) if recipe else None
        if ctx.worker_hosts:
            if progress:
                progress.step("Starting RPC workers")
            else:
                logger.info(
                    "Step 5/6: Executing RPC server on %d worker(s) on %s...",
                    len(ctx.worker_hosts),
                    ", ".join(ctx.worker_hosts),
                )
            rpc_worker_command = self._build_rpc_worker_command(rpc_port)

            from concurrent.futures import ThreadPoolExecutor, as_completed
            from sparkrun.orchestration.ssh import resolve_parallel_cap
            from sparkrun.runtimes._cluster_ops import _config_ssh_cap

            with ThreadPoolExecutor(max_workers=resolve_parallel_cap(len(ctx.worker_hosts), _config_ssh_cap(ctx.config))) as pool:
                futures = {}
                for host in ctx.worker_hosts:
                    # Same label set the container was launched with (no rank:
                    # llama.cpp names containers by role, see step 3).
                    worker_labels = executor.workload_labels_for_cluster(
                        cluster_id=ctx.cluster_id,
                        recipe=recipe,
                        runtime=self,
                        placement=ctx.placement,
                        host=host,
                    )
                    exec_script = executor.for_host(host).generate_exec_serve_script(
                        container_name=worker_container_name,
                        serve_command=rpc_worker_command,
                        env=ctx.env_for_host(host),
                        detached=True,
                        sparkrun_labels=worker_labels or None,
                    )
                    future = _operation_submit(
                        pool,
                        run_remote_script,
                        host,
                        exec_script,
                        timeout=60,
                        dry_run=dry_run,
                        **ctx.ssh_kwargs,
                    )
                    futures[future] = host

                worker_failures = []
                for future in as_completed(futures):
                    host = futures[future]
                    result = future.result()
                    if not result.success and not dry_run:
                        worker_failures.append((host, result))

                if worker_failures:
                    for host, result in worker_failures:
                        logger.error(
                            "RPC worker on %s failed to exec (rc=%d):",
                            host,
                            result.returncode,
                        )
                        for line in (result.stderr or "").rstrip().splitlines():
                            logger.error("  %s", line)
                    cleanup_after_failure(
                        ctx,
                        executor,
                        container_names=[head_container, worker_container_name],
                        reason=f"{len(worker_failures)} RPC worker(s) failed exec",
                    )
                    return 1

            # Wait for RPC ports (probe via management IPs -- SSH
            # connectivity is guaranteed there; the IB IPs are used for the
            # actual RPC data path in step 6)
            if not dry_run:
                logger.info("  Waiting for RPC workers to be ready...")
                for host in ctx.worker_hosts:
                    ready = wait_for_port(
                        host,
                        rpc_port,
                        max_retries=30,
                        retry_interval=2,
                        ssh_kwargs=ctx.ssh_kwargs,
                        dry_run=dry_run,
                        container_name=worker_container_name,
                    )
                    if not ready:
                        logger.error(
                            "RPC worker on %s failed to become ready (port %d).",
                            host,
                            rpc_port,
                        )
                        dump_serve_log(host, worker_container_name, ctx.ssh_kwargs, dry_run=dry_run, executor=executor)
                        cleanup_after_failure(
                            ctx,
                            executor,
                            container_names=[head_container, worker_container_name],
                            reason=f"RPC worker on {host} did not open port",
                        )
                        return 1

            if not progress:
                logger.info("Step 5/6: RPC workers ready (%.1fs)", time.monotonic() - t0)
        else:
            if progress:
                progress.step("Starting RPC workers")
                progress.detail("  No worker hosts, skipping")
            else:
                logger.info("Step 5/6: No worker hosts, skipping")

        # Step 6: Exec llama-server on head with --rpc (uses IB IPs when available)
        t0 = time.monotonic()
        head_command = self._build_rpc_head_command(
            recipe,
            config_chain,
            rpc_hosts,
            rpc_port,
            skip_keys=skip_keys,
        )
        if progress:
            progress.step("Executing llama-server on head")
        else:
            logger.info("Step 6/6: Executing llama-server on head %s...", ctx.head_host)
        logger.info("  Command: %s", head_command[:120])

        head_labels = executor.workload_labels_for_cluster(
            cluster_id=ctx.cluster_id,
            recipe=recipe,
            runtime=self,
            placement=ctx.placement,
            host=ctx.head_host,
        )
        rc = exec_serve_on_container(ctx, executor, ctx.head_host, head_container, head_command, sparkrun_labels=head_labels)
        if rc != 0:
            dump_serve_log(ctx.head_host, head_container, ctx.ssh_kwargs, dry_run=dry_run, executor=executor)
            cleanup_after_failure(
                ctx,
                executor,
                container_names=[head_container, worker_container_name],
                reason="llama-server head exec failed",
            )
            return rc
        logger.info("Step 6/6: Head launched (%.1fs)", time.monotonic() - t0)

        self._print_connection_info(hosts, cluster_id)

        if not detached and not dry_run:
            from sparkrun.runtimes._cluster_ops import _attach_foreground

            _attach_foreground(self, ctx, kwargs.get("follow", True))

        return 0
