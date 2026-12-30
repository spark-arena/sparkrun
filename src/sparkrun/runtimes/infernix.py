"""Infernix runtime for sparkrun via ``infernix-serve``.

Supports both upstream Infernix and compatible forks (such as GameAsset-Infer)
through ``container:`` selection.

Infernix runs one GPU per process (``infernix-serve <model.infernix> ...``) and
exposes OpenAI Chat Completions (``/v1/chat/completions``), OpenAI Responses
(``/v1/responses``), Anthropic Messages (``/v1/messages``), ``/health``, and
Prometheus ``/metrics``.

* **Solo mode** (default, ``data_parallel == 1``): launches a single
  ``infernix-serve`` container via ``_run_solo``.
* **Multi-node mode** (``data_parallel > 1``): launches one independent
  ``infernix-serve`` replica per host via ``_run_native_cluster`` with
  ``native_rendezvous_port() -> None`` (no collective rendezvous needed).
  Tensor/pipeline/expert/context parallelism across nodes is rejected cleanly.
* **Artifact resolution**: ``infernix-serve`` expects a path to a
  ``.infernix`` artifact file (plus optional ``--ngram-volume`` and
  ``--draft-model`` files). When a recipe supplies a direct ``.infernix`` file
  path, ``infernix-serve`` is invoked directly. When a recipe supplies a
  Hugging Face repo ID or prepared snapshot directory, a POSIX ``sh`` launcher
  resolves the ``.infernix`` file (and optional sibling ``.infernix.ngram`` and
  draft ``.infernix`` artifacts) inside the mounted cache before ``exec``ing
  ``infernix-serve``, so the runtime works with any upstream Infernix image.
"""

from __future__ import annotations

import logging
import shlex
from typing import Any, TYPE_CHECKING

from sparkrun.core.parallelism import extract_parallelism
from sparkrun.core.readiness import (
    ANTHROPIC_MESSAGES_STREAM,
    OPENAI_CHAT_STREAM,
    OPENAI_RESPONSES_STREAM,
)
from sparkrun.core.validation import RecipeIssue
from sparkrun.runtimes._util import default_env_hf_offline, resolve_api_key
from sparkrun.runtimes.base import RuntimePlugin

if TYPE_CHECKING:
    from sparkrun.core.cluster_manager import ClusterDefinition
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.core.parallelism import ParallelismConfig
    from sparkrun.core.recipe import Recipe
    from sparkrun.orchestration.comm_env import ClusterCommEnv

logger = logging.getLogger(__name__)

# Standardized sparkrun config keys + Infernix serve options -> CLI flags.
# Exhaustive against ``kServeOptionArities`` in ``src/serve/serve_options.cpp``.
_INFERNIX_FLAG_MAP: dict[str, str] = {
    # Portable sparkrun keys
    "host": "--host",
    "port": "--port",
    "api_key": "--api-key",
    "served_model_name": "--model-id",
    "max_model_len": "--max-context",
    "max_num_seqs": "--max-concurrency",
    "kv_cache_dtype": "--kv-dtype",
    # Config file
    "config_file": "--config",
    # Model, LoRA, n-gram & memory
    "lora": "--lora",
    "lora_scale": "--lora-scale",
    "ablate": "--ablate",
    "ngram_volume": "--ngram-volume",
    "ngram_residency": "--ngram-residency",
    "ngram_cache_mib": "--ngram-cache-mib",
    "expert_stripe": "--expert-stripe",
    "expert_state": "--expert-state",
    "chat_template": "--chat-template",
    "claude_code_prompt": "--claude-code-prompt",
    "rope_yarn_factor": "--rope-yarn-factor",
    "kv_capacity": "--kv-capacity",
    "vram_headroom_mib": "--vram-headroom-mib",
    "expert_tail_skip": "--expert-tail-skip",
    "decode_share": "--decode-share",
    "prefill_layer_steps": "--prefill-layer-steps",
    "max_pending_requests": "--max-pending-requests",
    "pending_timeout_ms": "--pending-timeout-ms",
    "prefill_chunk": "--prefill-chunk",
    "prefill_split_workspace_mib": "--prefill-split-workspace-mib",
    "fast_path": "--fast-path",
    "context_cost_presets": "--context-cost-presets",
    "log_stats_interval_ms": "--log-stats-interval-ms",
    "log_colours": "--log-colours",
    "log_stats_panel": "--log-stats-panel",
    "log_level": "--log-level",
    "max_request_mib": "--max-request-mib",
    "media_cache_mib": "--media-cache-mib",
    "media_live_mib": "--media-live-mib",
    "media_preprocess_threads": "--media-preprocess-threads",
    "device_snapshot_slots": "--device-snapshot-slots",
    "cache_taps_per_request": "--cache-taps-per-request",
    "cache_tap_ladder": "--cache-tap-ladder",
    "prefix_cache_file": "--prefix-cache-file",
    "prefix_cache_save_mins": "--prefix-cache-save-mins",
    "cache_tool_hold_secs": "--cache-tool-hold-secs",
    "cache_next_turn_ms": "--cache-next-turn-ms",
    "cache_host_state": "--cache-host-state",
    "cache_tap_min_gap": "--cache-tap-min-gap",
    "host_context_mib": "--host-context-mib",
    "request_log_jsonl": "--request-log-jsonl",
    "request_log_max_mib": "--request-log-max-mib",
    "request_log_keep": "--request-log-keep",
    "route_trace": "--route-trace",
    "response_store_max_records": "--response-store-max-records",
    "response_store_max_mib": "--response-store-max-mib",
    "device": "--device",
    "ram_free_mib": "--ram-free-mib",
    "expert_ram_mib": "--expert-ram-mib",
    "expert_ram_layout": "--expert-ram-layout",
    "expert_pin_mib": "--expert-pin-mib",
    "kv_window_dtype": "--kv-window-dtype",
    "logits_dtype": "--logits-dtype",
    # Speculative decoding
    "spec": "--spec",
    "draft_tokens": "--draft-tokens",
    "draft_model": "--draft-model",
    "spec_min_p": "--spec-min-p",
    "draft_tree_nodes": "--draft-tree-nodes",
    "draft_tree_paths": "--draft-tree-paths",
    "ngram_draft_tokens": "--ngram-draft-tokens",
    "ngram_min_match": "--ngram-min-match",
    "ngram_archive_mib": "--ngram-archive-mib",
    "ngram_session_mib": "--ngram-session-mib",
    # Generation, reasoning & vision
    "default_max_tokens": "--default-max-tokens",
    "default_thinking_budget": "--default-thinking-budget",
    "thinking_budget_message": "--thinking-budget-message",
    "reasoning_loop": "--reasoning-loop",
    "reasoning_effort": "--reasoning-effort",
    "content_guard": "--content-guard",
    "vision_offload": "--vision-offload",
    "vision_max_merged": "--vision-max-merged",
    # Sampling
    "temperature": "--temperature",
    "top_p": "--top-p",
    "top_k": "--top-k",
    "min_p": "--min-p",
    "presence_penalty": "--presence-penalty",
    "frequency_penalty": "--frequency-penalty",
    "dry_multiplier": "--dry-multiplier",
    "dry_base": "--dry-base",
    "dry_allowed_length": "--dry-allowed-length",
    "dry_penalty_last_n": "--dry-penalty-last-n",
    "seed": "--seed",
    # Boolean toggles (presence-only when truthy)
    "plan": "--plan",
    "use_original_int8_prefill_kernel": "--use-original-int8-prefill-kernel",
    "use_original_nvfp4_prefill_kernel": "--use-original-nvfp4-prefill-kernel",
    "reproducible": "--reproducible",
    "lossless": "--lossless",
    "expert_a4_activations": "--expert-a4-activations",
    "a16_activations": "--a16-activations",
    "a8_activations": "--a8-activations",
    "q8_weights": "--q8-weights",
    "w4_weights": "--w4-weights",
    "embedding_host": "--embedding-host",
    "no_queue_holds": "--no-queue-holds",
    "ngram_native_sessions": "--ngram-native-sessions",
    "no_thinking_answer_room": "--no-thinking-answer-room",
    "vision": "--vision",
    "no_cuda_graph": "--no-cuda-graph",
    "no_prefix_reuse": "--no-prefix-reuse",
    "lm_head_draft": "--lm-head-draft",
    "no_thinking": "--no-thinking",
    "preserve_thinking": "--preserve-thinking",
    "tolerant_tool_calls": "--tolerant-tool-calls",
    "ban_cjk": "--ban-cjk",
    "restore_tool_reasoning": "--restore-tool-reasoning",
    "any_model_name": "--any-model-name",
    "cors": "--cors",
    "usage_chunk_choice": "--usage-chunk-choice",
    "greedy": "--greedy",
}

_INFERNIX_BOOL_FLAGS: frozenset[str] = frozenset(
    {
        "plan",
        "use_original_int8_prefill_kernel",
        "use_original_nvfp4_prefill_kernel",
        "reproducible",
        "lossless",
        "expert_a4_activations",
        "a16_activations",
        "a8_activations",
        "q8_weights",
        "w4_weights",
        "embedding_host",
        "no_queue_holds",
        "ngram_native_sessions",
        "no_thinking_answer_room",
        "vision",
        "no_cuda_graph",
        "no_prefix_reuse",
        "lm_head_draft",
        "no_thinking",
        "preserve_thinking",
        "tolerant_tool_calls",
        "ban_cjk",
        "restore_tool_reasoning",
        "any_model_name",
        "cors",
        "usage_chunk_choice",
        "greedy",
    }
)

# Options that infernix-serve accepts multiple times (e.g. ``--fast-path a --fast-path b``).
_INFERNIX_REPEATABLE_FLAGS: frozenset[str] = frozenset({"fast_path", "lora", "ablate"})

# Infernix-native aliases folded into portable sparkrun keys before flag emission.
_INFERNIX_KEY_ALIASES: dict[str, str] = {
    "model_id": "served_model_name",
    "max_context": "max_model_len",
    "max_concurrency": "max_num_seqs",
    "kv_dtype": "kv_cache_dtype",
}

# Keys consumed by sparkrun/InfernixRuntime rather than emitted directly from the map.
_INFERNIX_OWNED_KEYS: frozenset[str] = frozenset(
    {
        "command_binary",
        "model_file",
        "ngram_file",
        "draft_model_file",
        "draft_model_revision",
        "data_parallel",
        *_INFERNIX_KEY_ALIASES,
    }
)

# POSIX sh helper that resolves a Hugging Face repo ID or prepared snapshot
# directory into concrete ``.infernix`` (and optional ``.infernix.ngram`` /
# ``--draft-model``) file paths before exec'ing ``infernix-serve``.
#
# Positional arguments after ``infernix``:
#   $1 = binary (e.g. infernix-serve)
#   $2 = model path or HF repo ID (exact prepared snapshot path when bound)
#   $3 = optional model_file selector (basename or relative subpath)
#   $4 = ngram_volume setting ("" = auto, "none" = disabled, or path/repo)
#   $5 = optional ngram_file selector
#   $6 = draft_model setting ("" = none, path, or HF repo ID / prepared dir)
#   $7 = optional draft_model_file selector
#   $8.. = remaining infernix-serve CLI arguments
_RESOLVE_AND_EXEC_SCRIPT = (
    'bin="$1"; model_in="$2"; model_sel="$3"; ngram_in="$4"; ngram_sel="$5"; '
    'draft_in="$6"; draft_sel="$7"; shift 7; '
    "hf_root() { "
    '  r="$1"; '
    '  if [ -d "$r" ] || [ -f "$r" ]; then printf "%s" "$r"; return 0; fi; '
    '  hub="${HF_HUB_CACHE:-${HF_HOME:-/cache/huggingface}/hub}"; '
    '  safe=$(printf "%s" "$r" | sed "s|/|--|g"); '
    '  snaps="$hub/models--$safe/snapshots"; '
    '  if [ -d "$snaps" ]; then '
    '    if [ -f "$hub/models--$safe/refs/main" ]; then '
    '      rev=$(cat "$hub/models--$safe/refs/main"); '
    '      if [ -d "$snaps/$rev" ]; then printf "%s" "$snaps/$rev"; return 0; fi; '
    "    fi; "
    '    d=$(find "$snaps" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1); '
    '    if [ -n "$d" ]; then printf "%s" "$d"; return 0; fi; '
    "  fi; "
    '  printf "%s" "$r"; '
    "}; "
    "pick_file() { "
    '  root="$1"; sel="$2"; ext="$3"; '
    '  if [ -f "$root" ]; then printf "%s" "$root"; return 0; fi; '
    '  if [ ! -d "$root" ]; then return 1; fi; '
    '  if [ -n "$sel" ]; then '
    '    if [ -f "$root/$sel" ]; then printf "%s" "$root/$sel"; return 0; fi; '
    '    f=$(find -L "$root" -type f -name "$sel" | sort | head -n 1); '
    '    if [ -n "$f" ]; then printf "%s" "$f"; return 0; fi; '
    '    f=$(find -L "$root" -type f -name "*$sel*$ext" | sort | head -n 1); '
    '    if [ -n "$f" ]; then printf "%s" "$f"; return 0; fi; '
    "    return 1; "
    "  fi; "
    '  f=$(find -L "$root" -type f -name "*$ext" | sort | { '
    '    best=""; best_sz=-1; '
    "    while IFS= read -r p; do "
    '      sz=$(stat -L -c %s "$p" 2>/dev/null || stat -L -f %z "$p" 2>/dev/null || echo 0); '
    '      if [ "$sz" -gt "$best_sz" ]; then best="$p"; best_sz="$sz"; fi; '
    "    done; "
    '    printf "%s" "$best"; '
    "  }); "
    '  if [ -n "$f" ]; then printf "%s" "$f"; return 0; fi; '
    "  return 1; "
    "}; "
    'mroot=$(hf_root "$model_in"); '
    'mfile=$(pick_file "$mroot" "$model_sel" ".infernix") || { '
    '  echo "infernix: could not locate .infernix artifact for $model_in" >&2; exit 1; '
    "}; "
    'if [ "$ngram_in" != "none" ]; then '
    '  if [ -z "$ngram_in" ] || [ "$ngram_in" = "auto" ]; then '
    '    if [ -f "$mfile.ngram" ]; then nfile="$mfile.ngram"; '
    '    else nfile=$(pick_file "$mroot" "$ngram_sel" ".infernix.ngram" || true); fi; '
    "  else "
    '    nroot=$(hf_root "$ngram_in"); '
    '    nfile=$(pick_file "$nroot" "$ngram_sel" ".infernix.ngram") || { '
    '      echo "infernix: could not locate .infernix.ngram volume for $ngram_in" >&2; exit 1; '
    "    }; "
    "  fi; "
    '  if [ -n "$nfile" ]; then set -- --ngram-volume "$nfile" "$@"; fi; '
    "fi; "
    'if [ -n "$draft_in" ]; then '
    '  droot=$(hf_root "$draft_in"); '
    '  dfile=$(pick_file "$droot" "$draft_sel" ".infernix") || { '
    '    echo "infernix: could not locate draft .infernix artifact for $draft_in" >&2; exit 1; '
    "  }; "
    '  set -- --draft-model "$dfile" "$@"; '
    "fi; "
    'if [ -n "$bin" ]; then exec "$bin" "$mfile" "$@"; else exec "$mfile" "$@"; fi'
)


def _is_hf_repo_id(value: str) -> bool:
    """Return True when *value* looks like a Hugging Face ``owner/repo`` ID."""
    v = value.strip()
    if not v or v.startswith(("/", "./", "../", "~")):
        return False
    if v.endswith((".infernix", ".infernix.ngram")):
        return False
    parts = v.split("/")
    return len(parts) == 2 and all(bool(p) for p in parts)


def _is_direct_artifact_path(value: str, suffix: str) -> bool:
    """Return True when *value* already points directly at an artifact file."""
    v = value.strip()
    return bool(v) and v.endswith(suffix)


def _is_disabled_selector(value: Any) -> bool:
    """Return True when a selector explicitly disables auto-resolution."""
    if value is False:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"false", "none", "off", "no", "0", "disable", "disabled"}
    return False


class InfernixRuntime(RuntimePlugin):
    """Native Infernix runtime using ``infernix-serve``.

    Works with both upstream Infernix containers and compatible forks (such as
    ``ghcr.io/studie-tech/gameasset-infer``) via ``container:``.
    """

    required_feature_flag = "runtime.infernix"

    runtime_name = "infernix"
    default_image_prefix = "ghcr.io/studie-tech/gameasset-infer"

    # Upstream Infernix supports CUDA Blackwell (sm_120a / sm_121a / sm_100a / sm_103a)
    # and compatible CUDA builds; platform defaults qualify the DGX Spark image.
    requires_capability = frozenset({"cuda"})

    readiness_health_path = "/health"
    readiness_styles = (OPENAI_CHAT_STREAM, OPENAI_RESPONSES_STREAM, ANTHROPIC_MESSAGES_STREAM)

    # Multi-node runs independent data-parallel replicas (one GPU per process).
    replica_service_domains = True
    supports_heterogeneous_images = True

    def native_api_options(self) -> list[str]:
        return ["chat_completions", "responses", "messages"]

    def native_apis(self, recipe: "Recipe") -> list[str]:
        if (getattr(recipe, "metadata", None) or {}).get("native_apis") is not None:
            return super().native_apis(recipe)
        return self.native_api_options()

    def cluster_strategy(self) -> str:
        """Multi-node launches run independent ``infernix-serve`` replicas."""
        return "native"

    def native_rendezvous_port(
        self,
        recipe: "Recipe | None",
        overrides: dict[str, Any] | None = None,
        *,
        num_nodes: int = 1,
        init_port: int = 25000,
    ) -> int | None:
        """``None``: Infernix replicas are standalone HTTP servers with no rendezvous."""
        return None

    def known_config_keys(self) -> frozenset[str]:
        return frozenset(_INFERNIX_FLAG_MAP) | _INFERNIX_OWNED_KEYS

    def serve_flag_map(self) -> dict[str, str]:
        return _INFERNIX_FLAG_MAP

    def resolve_api_key(
        self,
        recipe: "Recipe",
        overrides: dict | None = None,
    ) -> str | None:
        return resolve_api_key(recipe, overrides, "INFERNIX_API_KEY", "--api-key")

    def log_vocabulary(self):
        """Infernix's spdlog lines: ``[2026-...] [infernix-serve] [info] ...``."""
        from sparkrun.core.log_vocabulary import LogRule, LogVocabulary

        return LogVocabulary(
            rules=(LogRule(r"(?<=\[)infernix(?:-serve)?(?=\])", "process"),),
            signature=r"^\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}[^\]]*\]?\s+\[infernix(?:-serve)?\]",
            aliases=("gameasset-infer",),
        )

    def runtime_metrics_spec(self, context):
        """Infernix's Prometheus ``/metrics`` (enabled by default)."""
        from sparkrun.core.runtime_metrics import WellKnownMetrics as M
        from sparkrun.runtimes._prometheus_metrics import SeriesMapping as S, prometheus_metrics_spec

        return prometheus_metrics_spec(
            (
                S(M.ACTIVE_REQUESTS, "requests", "gauge", ("infernix_requests_running", "vllm:num_requests_running")),
                S(M.PENDING_REQUESTS, "requests", "gauge", ("infernix_requests_waiting", "vllm:num_requests_waiting")),
                S(M.PREFILL_TOKENS_TOTAL, "tokens", "counter", ("infernix_prompt_tokens_total",)),
                S(M.GENERATED_TOKENS_TOTAL, "tokens", "counter", ("infernix_generation_tokens_total",)),
                S(M.REQUESTS_COMPLETED_TOTAL, "requests", "counter", ("vllm:request_success_total",)),
                S(M.PREFIX_CACHE_HITS_TOTAL, "tokens", "counter", ("infernix_prompt_tokens_cached_total", "vllm:prefix_cache_hits_total")),
                S(M.PREFIX_CACHE_QUERIES_TOTAL, "tokens", "counter", ("infernix_prompt_tokens_total", "vllm:prefix_cache_queries_total")),
            ),
            ratios=(M.PREFIX_CACHE_HIT_RATIO,),
        )

    def version_commands(self) -> dict[str, str]:
        cmds = super().version_commands()
        cmds["infernix"] = (
            "command -v infernix-serve >/dev/null && (infernix-serve --version 2>/dev/null || echo infernix-serve) || echo unknown"
        )
        return cmds

    def get_common_env(self) -> dict[str, str]:
        return default_env_hf_offline()

    # --- Parallelism & validation ---

    def world_size(
        self,
        parallelism: "ParallelismConfig",
        *,
        recipe: "Recipe",
        cluster: "ClusterDefinition",
    ) -> int:
        """Infernix runs one GPU per process; multi-node scaling uses ``data_parallel``."""
        if (
            parallelism.tensor_parallel > 1
            or parallelism.pipeline_parallel > 1
            or parallelism.expert_parallel > 1
            or parallelism.context_parallel > 1
        ):
            raise ValueError(
                "infernix runs one GPU per process and does not support multi-GPU "
                "tensor/pipeline/expert/context parallelism; use data_parallel (--dp N) "
                "to launch independent replicas across hosts."
            )
        return max(1, parallelism.data_parallel)

    def validate_recipe(self, recipe: "Recipe") -> list[str | RecipeIssue]:
        issues = super().validate_recipe(recipe)
        p = extract_parallelism(recipe.build_config_chain({}))
        if p.tensor_parallel > 1 or p.pipeline_parallel > 1 or p.expert_parallel > 1 or p.context_parallel > 1:
            issues.append(
                self.recipe_error(
                    "infernix runs one GPU per process: tensor_parallel=%d, pipeline_parallel=%d, "
                    "expert_parallel=%d, context_parallel=%d is not supported. Use data_parallel "
                    "(--dp N) for multi-node replicas." % (p.tensor_parallel, p.pipeline_parallel, p.expert_parallel, p.context_parallel)
                )
            )
        return issues

    def prepare(
        self,
        recipe: "Recipe",
        hosts: list[str],
        config: "SparkrunConfig | None" = None,
        dry_run: bool = False,
        transfer_mode: str = "auto",
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """Pre-sync the speculative draft model repo when configured as a Hugging Face ID."""
        # noinspection PyProtectedMember
        draft_model = (overrides or {}).get("draft_model") or recipe._effective_default("draft_model")
        if draft_model and _is_hf_repo_id(str(draft_model)):
            # noinspection PyProtectedMember
            draft_revision = (overrides or {}).get("draft_model_revision") or recipe._effective_default("draft_model_revision")
            recipe.distribution_config.add_model(
                str(draft_model),
                revision=str(draft_revision) if draft_revision else None,
            )

    # --- Command construction ---

    @staticmethod
    def _normalize_config(config) -> None:
        """Fold Infernix-native key aliases into canonical portable sparkrun keys."""
        for alias, canonical in _INFERNIX_KEY_ALIASES.items():
            if config.get(canonical) is None:
                val = config.get(alias)
                if val is not None:
                    config.set(canonical, val)

    @staticmethod
    def _collect_repeatable_args(config, skip_keys: set[str] | frozenset[str]) -> list[str]:
        """Emit repeatable options such as ``--fast-path`` from strings or lists."""
        args: list[str] = []
        for key in sorted(_INFERNIX_REPEATABLE_FLAGS):
            if key in skip_keys:
                continue
            val = config.get(key)
            if val is None or val is False:
                continue
            flag = _INFERNIX_FLAG_MAP[key]
            items = val if isinstance(val, (list, tuple)) else [val]
            for item in items:
                if item is None:
                    continue
                text = str(item).strip()
                if text:
                    args.extend([flag, text])
        return args

    def _augment_infernix_served_model_name(
        self,
        command: str,
        recipe: "Recipe",
        config,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Keep Infernix's public model ID aligned with sparkrun's served model name.

        Without ``--model-id``, ``infernix-serve`` advertises the ``.infernix``
        filename stem rather than the recipe's model ID, which causes readiness
        probes, proxy routing, and benchmarks to query a name the server does
        not serve.  An explicit ``served_model_name`` / ``model_id`` (or an
        inline ``--model-id`` in a ``command:`` template) always wins; otherwise
        fall back to :attr:`Recipe.effective_served_model_name`.
        """
        if "served_model_name" in skip_keys:
            return command
        value = config.get("served_model_name")
        if value is None:
            value = recipe.effective_served_model_name
        if not value:
            return command
        return self.reconcile_flag_in_command(command, "--model-id", value, override=False)

    def _build_option_argv(
        self,
        config,
        *,
        recipe: "Recipe",
        skip_keys: set[str] | frozenset[str] = frozenset(),
        omit_ngram_and_draft: bool = False,
    ) -> list[str]:
        """Build the ``infernix-serve`` option tokens (excluding binary & positional model)."""
        argv: list[str] = []
        host = config.get("host") or "0.0.0.0"
        port = config.get("port") or 8000
        if "host" not in skip_keys:
            argv.extend(["--host", str(host)])
        if "port" not in skip_keys:
            argv.extend(["--port", str(port)])
        if "served_model_name" not in skip_keys and config.get("served_model_name") is None:
            default_model_id = recipe.effective_served_model_name
            if default_model_id:
                argv.extend(["--model-id", default_model_id])

        skip = set(skip_keys) | {"host", "port"} | _INFERNIX_REPEATABLE_FLAGS
        if omit_ngram_and_draft:
            skip.update({"ngram_volume", "draft_model"})

        for key, flag in _INFERNIX_FLAG_MAP.items():
            if key in skip:
                continue
            val = config.get(key)
            if val is None:
                continue
            if key in _INFERNIX_BOOL_FLAGS:
                if bool(val):
                    argv.append(flag)
            else:
                if key == "ngram_volume" and _is_disabled_selector(val):
                    continue
                argv.extend([flag, str(val)])

        argv.extend(self._collect_repeatable_args(config, skip_keys))
        return argv

    def _build_command(
        self,
        recipe: "Recipe",
        config,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Build the serve command from structured recipe configuration."""
        binary_cfg = config.get("command_binary")
        binary = "infernix-serve" if binary_cfg is None else str(binary_cfg)

        prepared_model = config.get("_prepared_model_path")
        model_spec = str(prepared_model or config.get("model") or recipe.model)
        model_file = str(config.get("model_file") or "")

        ngram_raw = config.get("ngram_volume")
        ngram_disabled = _is_disabled_selector(ngram_raw)
        ngram_spec = "none" if ngram_disabled else ("" if ngram_raw is None else str(ngram_raw))
        ngram_file = str(config.get("ngram_file") or "")

        prepared_draft = config.get("_prepared_draft_model_path")
        draft_raw = config.get("draft_model")
        draft_spec = "" if not draft_raw else str(prepared_draft or draft_raw)
        draft_file = str(config.get("draft_model_file") or "")

        needs_resolver = (
            not _is_direct_artifact_path(model_spec, ".infernix")
            or bool(model_file)
            or (ngram_spec == "auto")
            or (ngram_spec not in ("", "none") and not _is_direct_artifact_path(ngram_spec, ".infernix.ngram"))
            or (bool(draft_spec) and not _is_direct_artifact_path(draft_spec, ".infernix"))
            or bool(draft_file)
        )

        if not needs_resolver:
            argv = ([binary] if binary else []) + [model_spec]
            argv.extend(self._build_option_argv(config, recipe=recipe, skip_keys=skip_keys, omit_ngram_and_draft=False))
            return shlex.join(argv)

        option_argv = self._build_option_argv(config, recipe=recipe, skip_keys=skip_keys, omit_ngram_and_draft=True)
        argv = [
            "sh",
            "-ec",
            _RESOLVE_AND_EXEC_SCRIPT,
            "infernix",
            binary,
            model_spec,
            model_file,
            ngram_spec,
            ngram_file,
            draft_spec,
            draft_file,
            *option_argv,
        ]
        return shlex.join(argv)

    def generate_command(
        self,
        recipe: "Recipe",
        overrides: dict[str, Any],
        is_cluster: bool,
        num_nodes: int = 1,
        head_ip: str | None = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Generate the ``infernix-serve`` command for solo or replica mode."""
        config = recipe.build_config_chain(overrides)
        self._normalize_config(config)

        rendered = recipe.render_command(config)
        if rendered:
            rendered = self._augment_infernix_served_model_name(
                rendered,
                recipe,
                config,
                skip_keys,
            )
            if skip_keys:
                rendered = self.strip_flags_from_command(
                    rendered,
                    skip_keys,
                    _INFERNIX_FLAG_MAP,
                    _INFERNIX_BOOL_FLAGS,
                )
            return rendered

        return self._build_command(recipe, config, skip_keys=skip_keys)

    def generate_node_command(
        self,
        recipe: "Recipe",
        overrides: dict[str, Any],
        head_ip: str,
        num_nodes: int,
        node_rank: int,
        init_port: int = 25000,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        hosts: list[str] | None = None,
        placement=None,
    ) -> str:
        """Per-node command for independent data-parallel replicas."""
        return self.generate_command(
            recipe,
            overrides,
            is_cluster=num_nodes > 1,
            num_nodes=num_nodes,
            head_ip=head_ip,
            skip_keys=skip_keys,
        )

    # --- Cluster lifecycle (independent replicas via native orchestrator) ---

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
        init_port: int = 25000,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        **kwargs,
    ) -> int:
        return self._run_native_cluster(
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
            init_port=init_port,
            skip_keys=skip_keys,
            banner_title="Infernix Cluster Launcher",
            port_label="Serve Port",
            node_label="Infernix replica",
            **kwargs,
        )

    def _stop_cluster(
        self,
        hosts: list[str],
        cluster_id: str,
        config=None,
        dry_run: bool = False,
    ) -> int:
        return self._stop_native_cluster(hosts, cluster_id, config=config, dry_run=dry_run)
