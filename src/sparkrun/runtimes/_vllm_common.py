"""Shared base for vLLM runtimes (vllm-ray and vllm-distributed)."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING
from sparkrun.core.readiness import OPENAI_CHAT_STREAM, OPENAI_RESPONSES_STREAM, ANTHROPIC_MESSAGES_STREAM
from sparkrun.runtimes.base import RuntimePlugin
from sparkrun.runtimes._util import default_env_hf_offline, ptrace_executor_config, resolve_api_key

if TYPE_CHECKING:
    from sparkrun.core.recipe import Recipe


class VllmRuntimeBase(RuntimePlugin):
    """Shared methods for vLLM runtimes.

    Provides tuning config auto-mounting and version detection
    that are identical between vllm-ray and vllm-distributed.
    """

    required_feature_flag = "runtime.vllm"

    gpu_utilization_key = "gpu_memory_utilization"

    def declared_kv_cache_memory_bytes(self, recipe, overrides=None):
        """``kv_cache_memory_bytes`` as vLLM receives it (:meth:`engine_setting`).

        A template names it with ``--kv-cache-memory-bytes`` (or the
        ``--kv-cache-memory`` alias); a placeholder there must resolve.
        ``8G`` means 8 GiB, ``8g`` 8 billion bytes (vLLM's convention).
        """
        from sparkrun.utils.data import byte_size_setting

        flags = ("--kv-cache-memory-bytes", "--kv-cache-memory")
        value = self.engine_setting(recipe, overrides, "kv_cache_memory_bytes", flags, required=True)
        return byte_size_setting(value, key="kv_cache_memory_bytes") if value is not None else None

    readiness_styles = (OPENAI_CHAT_STREAM, OPENAI_RESPONSES_STREAM, ANTHROPIC_MESSAGES_STREAM)
    readiness_health_path = "/health"
    replica_service_domains = True

    def native_api_options(self) -> list[str]:
        return ["chat_completions", "responses", "messages"]

    def native_apis(self, recipe) -> list[str]:
        if (getattr(recipe, "metadata", None) or {}).get("native_apis") is not None:
            return super().native_apis(recipe)
        # Current vLLM serves all three APIs, including nightly/custom tags.
        # A known older release keeps the Chat floor; recipe metadata can
        # explicitly narrow or override the family default for custom builds.
        # https://docs.vllm.ai/en/v0.12.0/api/vllm/entrypoints/openai/api_server/
        match = re.search(r":v?(\d+)\.(\d+)\.(\d+)(?:$|[-+])", getattr(recipe, "container", "") or "")
        if match and tuple(map(int, match.groups())) < (0, 12, 0):
            return ["chat_completions"]
        return self.native_api_options()

    def get_common_env(self):
        return default_env_hf_offline()

    def log_vocabulary(self):
        """vLLM's logger format: ``(EngineCore pid=9527) INFO 10-11 08:12:34 [core.py:130] …``."""
        from sparkrun.core.log_vocabulary import LogRule, LogVocabulary

        return LogVocabulary(
            rules=(LogRule(r"(?<=\()(?:EngineCore|Worker|APIServer|AsyncLLMEngine)(?:_\d+)?(?=[)\s])", "process"),),
            signature=(
                r"^\(?(?:EngineCore|Worker|APIServer|AsyncLLMEngine)[\w_]*[\):]"
                r"|\b(?:TRACE|DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL) \d\d-\d\d \d\d:\d\d:\d\d \["
            ),
            aliases=("vllm",),
        )

    def runtime_metrics_spec(self, context):
        """vLLM's Prometheus ``/metrics`` (on by default, outside ``--api-key``).

        V1 spellings first, then the V0 names they replaced. Data-parallel
        engines label their rows by ``engine``; counts add up and KV usage
        averages across them.
        """
        from sparkrun.core.runtime_metrics import MetricDescriptor, WellKnownMetrics as M
        from sparkrun.runtimes._prometheus_metrics import SeriesMapping as S, prometheus_metrics_spec

        return prometheus_metrics_spec(
            (
                S(M.ACTIVE_REQUESTS, "requests", "gauge", ("vllm:num_requests_running",)),
                S(M.PENDING_REQUESTS, "requests", "gauge", ("vllm:num_requests_waiting",)),
                S(M.PREFILL_TOKENS_TOTAL, "tokens", "counter", ("vllm:prompt_tokens_total",)),
                S(M.GENERATED_TOKENS_TOTAL, "tokens", "counter", ("vllm:generation_tokens_total",)),
                S(M.REQUESTS_COMPLETED_TOTAL, "requests", "counter", ("vllm:request_success_total",)),
                S(
                    M.KV_CACHE_USED_FRACTION,
                    "fraction",
                    "gauge",
                    ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
                    combine="mean",
                ),
                S(M.PREFIX_CACHE_HITS_TOTAL, "tokens", "counter", ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")),
                S(
                    M.PREFIX_CACHE_QUERIES_TOTAL,
                    "tokens",
                    "counter",
                    ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
                ),
                S(M.DRAFT_TOKENS_ACCEPTED_TOTAL, "tokens", "counter", ("vllm:spec_decode_num_accepted_tokens_total",)),
                S(M.DRAFT_TOKENS_PROPOSED_TOTAL, "tokens", "counter", ("vllm:spec_decode_num_draft_tokens_total",)),
                # V0 reports its prefix-cache hit rate as a gauge only.
                S("vllm.gpu_prefix_cache_hit_rate", "fraction", "gauge", ("vllm:gpu_prefix_cache_hit_rate",), combine="mean"),
            ),
            ratios=(M.PREFIX_CACHE_HIT_RATIO, M.DRAFT_ACCEPTANCE_RATIO),
            descriptors=(MetricDescriptor("vllm.gpu_prefix_cache_hit_rate", "hit", "fraction", 61),),
        )

    def model_revision_flags(self) -> tuple[str, ...]:
        """vLLM spells the model repo pin ``--revision``.

        Declared on the mixin rather than per runtime because every vLLM
        variant shares the argument parser — unlike ``managed_rendezvous_flags``,
        where ``vllm-ray`` rendezvouses through Ray and so declares nothing.

        Note ``get_common_env`` is what makes this load-bearing: it sets
        ``HF_HUB_OFFLINE``, so an unpassed pin cannot be papered over by the
        engine reaching the Hub at startup.
        """
        return ("--revision",)

    #: The structured command passes a pinned ``model_revision`` itself (see
    #: :meth:`structured_revision_args`), so ``check_unpinned_model_revision``
    #: only needs to police ``command:`` templates.
    structured_command_passes_revision = True

    def structured_revision_args(self, recipe: "Recipe", config) -> list[str]:
        """``--revision <sha>`` for a pinned repo id, else nothing.

        sparkrun downloads a pinned model by commit SHA, which writes no
        ``refs/`` entry in the HuggingFace cache, and the container runs
        ``HF_HUB_OFFLINE=1`` (see :meth:`model_revision_flags`). An engine
        handed the bare repo id then fails with ``LocalEntryNotFoundError``
        after the weights have synced. Not for pre-placed weights (an absolute
        ``model:`` or ``cluster_config.resolved_model_path``), which have no
        revision to look up.
        """
        from sparkrun.core.recipe import is_local_model_path
        from sparkrun.utils.shell import quote

        revision = config.get("_prepared_model_revision") or getattr(recipe, "model_revision", None)
        if not revision or is_local_model_path(recipe.model):
            return []
        if ":" in recipe.model:
            # ``repo:quant`` is GGUF quant selection; the weights are resolved
            # to a local file, not looked up by revision.
            return []
        if getattr(getattr(recipe, "cluster_config", None), "resolved_model_path", None):
            return []
        return ["--revision", quote(str(revision))]

    def known_config_keys(self) -> frozenset[str]:
        """Flag-map keys plus the vLLM keys read outside it.

        ``data_parallel_rpc_port`` is consumed by the vllm-distributed rank
        wiring rather than emitted from the map.  See
        :func:`sparkrun.core.launcher.report_unmapped_config_keys`.
        """
        return frozenset(VLLM_FLAG_MAP) | {"data_parallel_rpc_port"}

    def serve_flag_map(self):
        return VLLM_FLAG_MAP

    def default_executor_config(self) -> dict:
        """Allow attaching a stack sampler to a hung vLLM engine.

        vLLM's own hang-debugging guidance is ``py-spy dump --pid <EngineCore
        pid>``, which needs ``CAP_SYS_PTRACE`` because EngineCore is a sibling
        of whatever shell the operator execs in.  See
        :func:`~sparkrun.runtimes._util.ptrace_executor_config`.
        """
        return {**super().default_executor_config(), **ptrace_executor_config()}

    def get_extra_volumes(self) -> dict[str, str]:
        """Mount vLLM tuning configs if available."""
        from sparkrun.tuning.vllm import get_vllm_tuning_volumes

        return get_vllm_tuning_volumes() or {}

    def get_extra_env(self) -> dict[str, str]:
        """Set VLLM_TUNED_CONFIG_FOLDER if tuning configs exist."""
        from sparkrun.tuning.vllm import get_vllm_tuning_env

        env = super().get_extra_env()
        env.update(get_vllm_tuning_env() or {})
        return env

    def runtime_cache_paths(self, *, fingerprint: str = "") -> dict:
        """Persist vLLM's compile / JIT caches across container restarts.

        All of these are content-addressed internally (torch.compile hashes its
        config, Triton and FlashInfer key by kernel signature, CuTeDSL
        fingerprints its sources and toolchain), which is why vLLM does not
        need ``key_by_image`` — see :mod:`sparkrun.core.runtime_cache`.

        ``VLLM_CACHE_ROOT`` and the FlashInfer pair are named explicitly rather
        than left to the ``XDG_CACHE_HOME`` catch-all because those libraries
        expand ``~/.cache/...`` directly instead of consulting XDG.

        **FlashInfer needs two entries, and the one that works is the
        workspace base.**  ``FLASHINFER_CACHE_DIR`` reads like the lever but is
        not an environment variable at all — in ``flashinfer/jit/env.py`` it is
        a module *attribute* derived as ``FLASHINFER_WORKSPACE_BASE /
        ".cache" / "flashinfer"``, with the base defaulting to
        ``Path.home()``.  So the JIT output (``cached_ops``, ``generated``)
        followed the container's throwaway ``HOME`` and was recompiled on every
        launch.  Verified against flashinfer 0.6.11 and 0.6.18.  Both vars
        point at the same subtree: the base grows a ``.cache/flashinfer/...``
        tree under it, and ``FLASHINFER_CACHE_DIR`` is kept — harmless today,
        and correct if a later release starts honoring it.

        ``CUTE_DSL_CACHE_DIR`` is NVIDIA's CuTeDSL generated-IR cache
        (``nvidia_cutlass_dsl``), which vLLM's ``vllm_flash_attn.cute``,
        FlashInfer's sparse kernels and the b12x kernel stack all compile
        through.  Unset it goes to ``$TMPDIR/<user>/cutlass_python_cache`` —
        neither XDG nor ``HOME``, so nothing else here reaches it.
        ``FLASH_ATTENTION_CUTE_DSL_CACHE_DIR`` is the peer used by the vendored
        FlashAttention CuTe copies; that cache is opt-in
        (``FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1``) but pointing it costs an
        empty directory and makes enabling it actually persist.

        b12x itself needs no entry: its compile cache resolves
        ``B12X_COMPILE_CACHE_DIR`` → ``$XDG_CACHE_HOME/b12x/compile``, so the
        catch-all already covers it.  Relocating these is safe with respect to
        b12x's own cache key, which treats ``B12X_COMPILE_CACHE_DIR`` and
        ``CUTE_DSL_CACHE_DIR`` as operational and excludes them from the digest.
        """
        from sparkrun.core.runtime_cache import CachePath

        return {
            "VLLM_CACHE_ROOT": CachePath("vllm"),
            "TORCH_HOME": CachePath("torch"),
            "TORCH_EXTENSIONS_DIR": CachePath("torch_extensions"),
            "TORCHINDUCTOR_CACHE_DIR": CachePath("inductor"),
            "TRITON_CACHE_DIR": CachePath("triton"),
            "FLASHINFER_CACHE_DIR": CachePath("flashinfer"),
            "FLASHINFER_WORKSPACE_BASE": CachePath("flashinfer"),
            "CUTE_DSL_CACHE_DIR": CachePath("cute_dsl"),
            "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": CachePath("flash_attn_cute_dsl"),
        }

    def finalize_host_comm_env(self, host_env: dict[str, str]) -> dict[str, str]:
        """Advertise vLLM on the host's resolved ``NODE_IP``.

        vLLM infers its message-queue / distributed host address from the
        default route unless ``VLLM_HOST_IP`` is set.  Mirror the finalized
        per-host ``NODE_IP`` (which the init-network selection may have pinned
        to the IB/CX7 fabric) so vLLM binds the same network as the rendezvous
        address instead of the default-route interface.
        """
        host_env = super().finalize_host_comm_env(host_env)
        node_ip = host_env.get("NODE_IP")
        if node_ip:
            host_env = {**host_env, "VLLM_HOST_IP": node_ip}
        return host_env

    def version_commands(self) -> dict[str, str]:
        cmds = super().version_commands()
        cmds["vllm"] = "python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown"
        return cmds

    def _apply_distributed_backend(self, command: str, config, skip_keys: set[str] | frozenset[str] = frozenset()) -> str:
        """Sync a rendered command's ``--distributed-executor-backend`` value.

        ``render_command`` leaves a literal ``--distributed-executor-backend
        ray`` in a recipe ``command`` untouched, so a CLI override
        (``-o distributed_executor_backend=mp``) would otherwise be ignored.
        When the config chain resolves a value for the key — i.e. it was set
        in ``defaults`` or via ``-o`` — force the command to that value;
        when it resolves nothing (the value lives only in the literal
        command), leave the command as-is.
        """
        if "distributed_executor_backend" in skip_keys:
            return command
        value = config.get("distributed_executor_backend")
        if value is None:
            return command
        return self.reconcile_flag_in_command(command, "--distributed-executor-backend", value, override=True)

    def resolve_api_key(
        self,
        recipe: "Recipe",
        overrides: dict | None = None,
    ) -> str | None:
        """Resolve the vLLM ``--api-key`` value for proxy/discovery use.

        Delegates to :func:`sparkrun.runtimes._util.resolve_api_key` with
        ``env_var="VLLM_API_KEY"`` and ``flag_name="--api-key"``.
        """
        return resolve_api_key(recipe, overrides, "VLLM_API_KEY", "--api-key")

    def _augment_vllm_served_model_name(
        self,
        command: str,
        recipe: "Recipe",
        config,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Keep vLLM's public model name stable across local-path rewrites.

        The base :meth:`~sparkrun.runtimes.base.RuntimePlugin._augment_served_model_name`
        only fills the flag when the *config chain* names one, which was
        sufficient while vLLM derived the served name from the model id it was
        given.  Newer offline builds replace that id with the mounted snapshot
        path first, so with no explicit flag the endpoint advertises an
        implementation path — and everything that routes on the model name
        (proxy discovery, benchmarks, validation) asks for a name the server
        does not serve.

        A configured alias still wins; otherwise fall back to the recipe's
        effective public name, which is the same value
        :func:`~sparkrun.core.recipe.resolve_served_model_name` reports for
        display and routing.  ``generate_intent_id`` is unaffected: it hashes
        the *declared* name, never the rendered command.
        """
        if "served_model_name" in skip_keys:
            return command
        value = config.get("served_model_name")
        if value is None:
            value = recipe.effective_served_model_name
        if not value:
            return command
        return self.reconcile_flag_in_command(command, "--served-model-name", value, override=False)

    def _build_base_command(
        self,
        recipe: "Recipe",
        config,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Build the ``vllm serve`` command without cluster-specific arguments.

        Emits ``vllm serve <model> [-tp N] [--flag value ...]`` from the
        config chain.  ``tensor_parallel`` and ``distributed_executor_backend``
        are always added to the skip set since callers append them
        explicitly (or omit them) based on the clustering strategy.
        """
        from sparkrun.utils.shell import quote

        prepared = config.get("_prepared_model_path")
        parts = ["vllm", "serve", quote(str(prepared)) if prepared else recipe.model]
        if prepared and not config.get("served_model_name"):
            parts.extend(["--served-model-name", quote(recipe.model)])
        parts.extend(self.structured_revision_args(recipe, config))

        tp = config.get("tensor_parallel")
        if tp:
            parts.extend(["-tp", str(tp)])

        skip = {"tensor_parallel", "distributed_executor_backend"}
        skip.update(skip_keys)
        parts.extend(
            self.build_flags_from_map(
                config,
                VLLM_FLAG_MAP,
                bool_keys=VLLM_BOOL_FLAGS,
                skip_keys=skip,
                negatable_keys=VLLM_NEGATABLE_BOOL_FLAGS,
            )
        )

        return self._augment_vllm_served_model_name(
            " ".join(parts),
            recipe,
            config,
            skip_keys,
        )

    def _build_command(
        self,
        recipe: "Recipe",
        config,
        is_cluster: bool,
        num_nodes: int,
        head_ip: str | None = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        *,
        cluster_backend: str | None = None,
        master_port: int = 25000,
    ) -> str:
        """Build the ``vllm serve`` command from structured config.

        The non-cluster path produces the bare ``vllm serve`` invocation.
        Cluster mode appends either:

        * ``--distributed-executor-backend <backend>`` when
          *cluster_backend* is set (Ray runtime), or
        * ``--nnodes <num_nodes> --master-addr <head_ip> --master-port
          <master_port>`` when *head_ip* is supplied (native distributed).

        For native distributed, ``--node-rank`` is intentionally omitted —
        that is the responsibility of :meth:`generate_node_command`.

        Args:
            recipe: The loaded recipe.
            config: Resolved config chain (``recipe.build_config_chain(...)``).
            is_cluster: Whether the workload is multi-node.
            num_nodes: Total node count (used for ``--nnodes``).
            head_ip: Head IP for native distributed cluster.  Ignored when
                *cluster_backend* is set.
            skip_keys: Config keys to omit from flag emission.
            cluster_backend: Optional distributed-executor backend
                (e.g. ``"ray"``); when set, appends
                ``--distributed-executor-backend`` instead of native
                ``--nnodes``/``--master-addr`` flags.
            master_port: Master coordination port for native distributed.
        """
        base = self._build_base_command(recipe, config, skip_keys=skip_keys)

        if not is_cluster:
            return base

        if cluster_backend:
            return base + " --distributed-executor-backend %s" % cluster_backend

        if head_ip:
            return base + " --nnodes %d --master-addr %s --master-port %d" % (num_nodes, head_ip, master_port)

        return base

    def detect_spec_config_draft(self, recipe: "Recipe") -> tuple[str | None, str | None]:
        """Return ``(draft_model, draft_revision)`` from ``speculative_config``.

        The revision is read from the same JSON object as the model — it is
        vLLM's own ``revision`` field, and it pins the *draft* repo.  It is
        deliberately not defaulted to the recipe's ``model_revision``: that SHA
        belongs to the served model's repo and does not exist in the draft's,
        so inheriting it fails the download with ``Revision Not Found``.

        Accepts both spellings ``render_flag_value`` renders: a JSON string
        and a YAML mapping. Reading only the string form skipped the draft
        download for every mapping-shaped config (the lil catalog emits them),
        and the offline container then could not find the drafter.
        """
        try:
            # noinspection PyProtectedMember
            spec_cfg = recipe._effective_default("speculative_config")
            spec_cfg_dict = (spec_cfg if isinstance(spec_cfg, dict) else json.loads(spec_cfg)) or {}
            # intended primarily for dflash, but we allow any "model" field for future extensibility
            return spec_cfg_dict.get("model", None), spec_cfg_dict.get("revision", None)
        except Exception:
            return None, None


# Standard vLLM CLI flags and their recipe default keys
VLLM_FLAG_MAP = {
    "port": "--port",
    "host": "--host",
    "tensor_parallel": "-tp",
    "gpu_memory_utilization": "--gpu-memory-utilization",
    "max_model_len": "--max-model-len",
    "max_num_batched_tokens": "--max-num-batched-tokens",
    "max_num_seqs": "--max-num-seqs",
    "served_model_name": "--served-model-name",
    "dtype": "--dtype",
    "quantization": "--quantization",
    "enforce_eager": "--enforce-eager",
    "enable_prefix_caching": "--enable-prefix-caching",
    "trust_remote_code": "--trust-remote-code",
    "distributed_executor_backend": "--distributed-executor-backend",
    "pipeline_parallel": "-pp",
    "data_parallel": "--data-parallel-size",
    "kv_cache_dtype": "--kv-cache-dtype",
    "otlp_traces_endpoint": "--otlp-traces-endpoint",
    "api_key": "--api-key",
    # Serving-behaviour flags. These are spelled in nearly every real recipe's
    # ``command:`` template; without them a command-less recipe silently serves
    # a differently-configured server (no tool parsing, default attention
    # backend, default weight loader).
    "attention_backend": "--attention-backend",
    "load_format": "--load-format",
    "reasoning_parser": "--reasoning-parser",
    "tool_call_parser": "--tool-call-parser",
    "chat_template": "--chat-template",
    "speculative_config": "--speculative-config",
    "tokenizer_mode": "--tokenizer-mode",
    "mm_encoder_tp_mode": "--mm-encoder-tp-mode",
    "block_size": "--block-size",
    "seed": "--seed",
    # NOTE: ``enable_auto_tool_choice`` / ``enable_chunked_prefill`` /
    # ``async_scheduling`` are booleans, but they must ALSO appear here.
    # ``build_flags_from_map`` iterates this map and consults ``bool_keys``
    # only to decide how to *render* a key it has already found, so a key
    # listed solely in VLLM_BOOL_FLAGS is unreachable. Keep the two in sync.
    "enable_auto_tool_choice": "--enable-auto-tool-choice",
    "enable_chunked_prefill": "--enable-chunked-prefill",
    "async_scheduling": "--async-scheduling",
    # Upstream serving flags the lil catalog and B12X recipes rely on. Emitted
    # only when set, so a recipe that never names them renders as before.
    "generation_config": "--generation-config",
    "hf_overrides": "--hf-overrides",
    "compilation_config": "--compilation-config",
    "attention_config": "--attention-config",
    "model_loader_extra_config": "--model-loader-extra-config",
    "default_chat_template_kwargs": "--default-chat-template-kwargs",
    "limit_mm_per_prompt": "--limit-mm-per-prompt",
    "mm_processor_cache_gb": "--mm-processor-cache-gb",
    "kv_cache_memory_bytes": "--kv-cache-memory-bytes",
    "max_cudagraph_capture_size": "--max-cudagraph-capture-size",
    "long_prefill_token_threshold": "--long-prefill-token-threshold",
    "mamba_cache_mode": "--mamba-cache-mode",
    "mamba_cache_dtype": "--mamba-cache-dtype",
    "mamba_ssm_cache_dtype": "--mamba-ssm-cache-dtype",
    "reasoning_parser_plugin": "--reasoning-parser-plugin",
    "media_io_kwargs": "--media-io-kwargs",
    "video_pruning_rate": "--video-pruning-rate",
    "allowed_local_media_path": "--allowed-local-media-path",
    "prefix_match_unit": "--prefix-match-unit",
    "enable_mamba_shared_prefix_checkpoint": "--enable-mamba-shared-prefix-checkpoint",
    "safetensors_load_strategy": "--safetensors-load-strategy",
    "moe_backend": "--moe-backend",
    "enable_prompt_tokens_details": "--enable-prompt-tokens-details",
    "enable_force_include_usage": "--enable-force-include-usage",
    "enable_request_id_headers": "--enable-request-id-headers",
    "enable_flashinfer_autotune": "--enable-flashinfer-autotune",
    # B12X-fork flags (the vLLM branch the lil launcher targets; present in
    # ghcr.io/spark-arena/dgx-vllm-eugr-nightly-b12x). A stock image rejects
    # them, which is the right outcome for a recipe that asks for them.
    "linear_backend": "--linear-backend",
    "gdn_prefill_backend": "--gdn-prefill-backend",
    "gdn_decode_kernel": "--gdn-decode-kernel",
    "kda_prefill_backend": "--kda-prefill-backend",
    "mamba_backend": "--mamba-backend",
    "recurrent_checkpoint_policy": "--recurrent-checkpoint-policy",
    "prefix_cache_retention_interval": "--prefix-cache-retention-interval",
    "engram_config": "--engram-config",
    "dcp_comm_backend": "--dcp-comm-backend",
    "prefill_policy": "--prefill-policy",
    "prefill_compute_share": "--prefill-compute-share",
    "prefill_compute_half_life": "--prefill-compute-half-life",
    "prefill_schedule_interval": "--prefill-schedule-interval",
    "max_parallel_prefills": "--max-parallel-prefills",
    "decode_refill_target": "--decode-refill-target",
    "scheduler_reserve_full_isl": "--scheduler-reserve-full-isl",
    "jit_monitor_mode": "--jit-monitor-mode",
    "disable_custom_all_reduce": "--disable-custom-all-reduce",
}

# Boolean flags (present = True, absent = False).
# Every entry here MUST also have an entry in VLLM_FLAG_MAP — see the note above.
VLLM_BOOL_FLAGS = {
    "enforce_eager",
    "enable_prefix_caching",
    "trust_remote_code",
    "enable_auto_tool_choice",
    "enable_chunked_prefill",
    "async_scheduling",
    "enable_prompt_tokens_details",
    "enable_force_include_usage",
    "enable_request_id_headers",
    "enable_flashinfer_autotune",
    "scheduler_reserve_full_isl",
    "disable_custom_all_reduce",
    "enable_mamba_shared_prefix_checkpoint",
}

# Boolean flags the engine turns on by default (or decides itself), so
# ``false`` must render as ``--no-<flag>``. Omitting it would silently serve
# with the feature on. Default-off flags are deliberately absent: see
# RuntimePlugin.build_flags_from_map.
VLLM_NEGATABLE_BOOL_FLAGS = frozenset(
    {
        "enable_prefix_caching",
        "enable_chunked_prefill",
        "async_scheduling",
        "enable_flashinfer_autotune",
        "scheduler_reserve_full_isl",
    }
)
