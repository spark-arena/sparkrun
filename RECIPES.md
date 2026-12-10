# sparkrun Recipe Reference

A recipe is a YAML file defining an inference workload: model, container, runtime, configuration, and lifecycle hooks.

```bash
sparkrun run my-recipe --solo          # use defaults
sparkrun run my-recipe -H host1,host2  # override hosts
sparkrun run my-recipe -o port=9000    # override any default
```

## Minimal Recipe

```yaml
model: Qwen/Qwen3-1.7B
runtime: vllm
container: scitrera/dgx-spark-vllm:latest
defaults:
  port: 8000
  tensor_parallel: 1
```

Everything else is optional. When `command` is omitted, the runtime generates it from `defaults`.

---

## Field Reference

### Core

| Field             | Type   | Required    | Default         | Description                                                       |
|-------------------|--------|-------------|-----------------|-------------------------------------------------------------------|
| `model`           | string | **yes**     | —               | HuggingFace model ID, GGUF spec (`Qwen/Qwen3-1.7B-GGUF:Q4_K_M`), or an absolute path to pre-placed on-disk weights |
| `model_revision`  | string | no          | `null`          | Pin to a specific HF revision (branch, tag, or commit hash)       |
| `runtime`         | string | no          | auto-detected   | Runtime identifier. See [Runtime Resolution](#runtime-resolution) |
| `runtime_version` | string | no          | `""`            | Informational version tag                                         |
| `container`       | string | recommended | runtime default | Container image reference                                         |
| `containers`      | list   | no          | `[]`            | Per-machine image overrides. See [Per-machine images](#per-machine-images) |

GGUF models use colon syntax (`repo:quant`) to download only the matching quantization files. When pre-synced, sparkrun
rewrites `-hf` to `-m` with the resolved container cache path.

**Local model weights:** an *absolute path* in `model:` (e.g. `model: /nfs/models/qwen3`) is treated as pre-placed
on-disk weights that already exist on every node (typically a shared NFS mount). sparkrun then skips model download +
distribution entirely, identity-mounts that directory into the container at the same path, and serves the runtime
directly from it; the served-model name defaults to the directory basename. Only absolute paths trigger this — an
ordinary repo id (`org/name`) or GGUF spec is never mistaken for a path, and `~`/relative paths are not expanded.
Because this bind-mounts a host directory into the container, it is honored only for **trusted** recipes (local,
default-registry, or `--trust`); an untrusted registry/URL recipe with an absolute-path model fails closed. This is the
ergonomic front-end for the lower-level `cluster_config.resolved_model_path` escape hatch.

Since distribution is skipped, the path must already exist on **every target node**; the control machine need not
see it. Before launch, native vLLM, SGLang, Atlas and MAX launches check HF directories for readable, valid
`config.json`, weight files and shards named by weight indexes. Local GGUF files are checked separately, including
the other files of a split GGUF. Other runtime directory formats do not require HF-specific files.
Failures identify the host and path. Docker and local executors also check access through the workload's mounts
and execution user before replacing an existing workload; custom executors can provide `model_access_command`.
These checks read metadata and open weights without reading their payloads. A directory without a trusted manifest
remains **unverified**: basic usability checks do not establish checksum integrity, an HF revision, or identical
contents across nodes. No manifest is created and local weights are not downloaded, copied, or repaired.

`model_revision` affects download, cache checking, VRAM auto-detection, and model sync. Pin to a commit hash for
reproducible deployments.

It pins **`model` only**. A launch may distribute several repos — notably a speculative draft model, which the runtime
adds automatically — and a commit hash is only valid in the repo it came from, so nothing else inherits it. Pin a draft
model with its own key:

| Runtime                          | Draft model key                  | Revision key                          |
|----------------------------------|----------------------------------|---------------------------------------|
| `sglang`                         | `speculative_draft_model_path`   | `speculative_draft_model_revision`    |
| `vllm-ray`, `vllm-distributed`   | `speculative_config` → `model`   | `speculative_config` → `revision`     |
| `atlas`                          | `draft_model`                    | `draft_model_revision`                |

The same rule applies to a hand-written `distribution_config`: each entry's `revision` is authoritative, and an entry
without one is fetched unpinned.

### Additional models and distribution overrides

Use `distribution_config.additional_models` to distribute auxiliary models while keeping the primary model, its
`model_revision`, runtime-added models (such as speculative drafts), and the normal container distribution:

```yaml
model: org/primary
model_revision: primary-sha
distribution_config:
  additional_models:
    - org/tokenizer
    - name: org/auxiliary
      revision: auxiliary-sha
      target: [0]
```

Each entry is a model name or a mapping with `name`, optional `revision`, and optional `target` node indices. Targets
are zero-based in the selected host list; omitted targets, `[]`, and `[-1]` all mean every selected node. An auxiliary
model never inherits the primary model's revision. The additional list may be omitted, empty, or `null`.

The existing `distribution_config.models` and `distribution_config.containers` blocks replace their respective default
sections. Additions append to either default or explicit models after runtime preparation. For example,
`models: {entries: []}` with `additional_models` distributes the extras without restoring the default primary entry.
`models.enabled: false` and model-distribution skip controls disable the entire combined list, including additions.
This includes the existing skip behavior when `model` is a local path or `cluster_config.resolved_model_path` is set.

Before distribution, sparkrun resolves templates such as `{model}` and deduplicates the combined configuration:

- Models with the same resolved name, revision, **and file patterns** become one entry. Different revisions, including
  an unpinned request versus a pinned request, remain distinct. GGUF quantization selectors remain part of the name.
- Containers with the same resolved image name become one entry.
- Duplicate entries combine their targets; an all-node request takes precedence. Repeated node indices are removed,
  and entries retain their first-appearance order.

Recipe export preserves the additional list and keeps implicit default sections implicit. With `include`, the normal
list-replacement rule applies: a child's `additional_models` replaces the inherited list; `[]` or `null` clears it.
Omitting the key inherits the base recipe's additions.

#### Download selected files from an auxiliary model

Model mappings in both `models.entries` and `additional_models` accept `allow_patterns` and `ignore_patterns` lists.
For example, stage configuration and Python files from an upstream model alongside fine-tuned weights:

```yaml
model: org/finetuned-model
distribution_config:
  additional_models:
    - name: org/original-model
      revision: upstream-commit-sha
      allow_patterns: ["*.json", "*.py"]
      ignore_patterns: ["*.safetensors.index.json", "*.bin.index.json"]
```

- Patterns are case-sensitive globs matched against repository-relative paths. `*`, `?`, and character classes such
  as `[ab]` are supported; `*.json` also matches `subdir/config.json`. Quote globs in YAML.
- Omitted or `null` `allow_patterns` allows all files. With an allow list, a file must match at least one pattern.
  `ignore_patterns` then removes any matching files; exclusions win. An omitted, `null`, or empty ignore list excludes
  nothing. An empty allow list or any other selection matching no files fails with an error.
- Explicit filters replace automatic weight/GGUF file selection for that entry. Only selected files are downloaded,
  validated, and transferred; matching a weight index does not automatically include its referenced shards. Include
  every file you need. Existing cached files outside the selection are left in place.
- Pattern order and repeated patterns do not affect deduplication. Full requests and distinct filtered requests stay
  separate, so exclusions from one entry cannot discard files required by another. Overlapping requests at the same
  resolved commit reuse cached files.
- Filtered requests require an authoritative inventory (online or previously saved for the same selection). They
  never fall back to an unfiltered repository download, even with legacy cache validation enabled.

Files remain in the upstream repository's normal HF snapshot directory. This stages files only; it does not copy or
link them into the fine-tuned model's directory.

### Per-machine images

Normally every node runs `container:`. A recipe serving **pre-optimized, machine-tuned images** instead declares a
`containers:` block binding an image to a hostname:

```yaml
container: nvcr.io/nvidia/vllm:25.09          # fallback for unlisted machines
containers:
  - image: myorg/vllm-spark:node-01
    host: spark-01
  - image: myorg/vllm-spark:node-02
    host: spark-02
```

The key is the **hostname**, because the image is a property of the machine. Binding to a rank would be silently wrong
the moment the scheduler ordered hosts differently. Declaring more machines than a given launch uses is expected — the
block usually covers the whole cluster, and a `--tp 2` launch still picks whichever two hosts the scheduler prefers.

Because a wrong image on a tuned machine fails in confusing ways rather than loudly, resolution is strict:

- A `host:` not in the cluster raises (a typo would otherwise silently fall through to the generic image).
- A duplicate `host:` raises.
- A selected host with no entry **and** no `container:` fallback raises.
- A selected host that falls back to `container:` is logged by name at default verbosity — never silent.

Two constraints:

- **Runtime must opt in.** Supported by `sglang`, `vllm-distributed` and `llama-cpp`. `vllm-ray` and `trtllm` fail
  closed: Ray requires one build across head and workers, and MPI ranks must share an ABI.
- **No image-building builder.** `prepare()` produces a single image, so `containers:` cannot be combined with a
  builder that builds one. Build the per-machine images out of band and reference them by tag. Environment builders
  (`uv-venv`) and `docker-pull` compose fine — they return the image ref untouched.

`--image` overrides the whole block: every node runs the named image, and the override is logged.

Distribution follows automatically. sparkrun ships each image only to the machines that run it, and switches to
per-node parallel pulls (see `--transfer-mode pull`) rather than the head-pull-and-fan-out path, which would copy a
machine-tuned image onto the wrong machine. Note the per-node pull skips an image that is already present by tag, so an
image re-pushed under the same tag needs `--rebuild`.

### Topology

| Field          | Type                                | Default  | Description                                               |
|----------------|-------------------------------------|----------|-----------------------------------------------------------|
| `mode`         | `"auto"` \| `"solo"` \| `"cluster"` | `"auto"` | Deployment mode. `auto` = decided by host count           |
| `min_nodes`    | int                                 | `1`      | Minimum hosts. `> 1` forces `mode: cluster`               |
| `max_nodes`    | int                                 | `null`   | Maximum hosts. `null` = no limit. `1` forces `mode: solo` |
| `solo_only`    | bool                                | `false`  | Shorthand: `max_nodes: 1, mode: solo`                     |
| `cluster_only` | bool                                | `false`  | Shorthand: `min_nodes: 2, mode: cluster`                  |

> **Deprecated: `mode`, `solo_only`, `cluster_only`.** Retained for backward compatibility with v1 recipes and
> deprecated for v2 and later. Each is applied by rewriting `min_nodes`/`max_nodes`, so each is already an indirect
> spelling of the node range — use the range directly: it is explicit and composes with the rest of the recipe
> surface. The one exception is `mode: cluster`, which does *not* fold into the range: it only makes `sparkrun run`
> print a warning when the launch lands on one host, whereas `min_nodes: 2` is enforced by validation and by
> placement. `sparkrun recipe validate` reports these (`deprecated-topology`) with the replacement for each.

On DGX Spark (1 GPU per node), `tensor_parallel: N` = N hosts.

### Configuration

| Field            | Type   | Default | Description                                                                                    |
|------------------|--------|---------|------------------------------------------------------------------------------------------------|
| `defaults`       | map    | `{}`    | Default values for serve flags. CLI overrides take priority                                    |
| `env`            | map    | `{}`    | Container environment; optional `{config.NAME}` and `{launch.NAME}` interpolation |
| `command`        | string | `null`  | Command template. `{key}` placeholders resolved from config chain                              |
| `runtime_config` | map    | `{}`    | Runtime-specific config. Unknown top-level keys are auto-swept here                            |

> **Host environment variables are never expanded in recipe `env`.** They are
> no longer substituted into recipe `env`. A `${HF_TOKEN}` in a recipe reaches
> the container as the literal string `${HF_TOKEN}`, not the token. This closed
> an exfiltration path: a third-party recipe could otherwise write
> `env: {LEAK: "${AWS_SECRET_ACCESS_KEY}"}` and have the control machine's
> secrets substituted into a container it controls.
>
> To forward a secret, use a **cluster-level** `env` block with an `env_file`
> (`core/cluster_manager.py:ClusterDefinition.resolve_env`) — `${VAR}`
> references there resolve at launch time from that file only, never from
> `os.environ`, so secrets stay out of both the recipe and the cluster YAML.

**Container env tiers** (highest priority first):

1. Recipe `env`, with reserved template tokens rendered — including both CLI forms, which are written into `env`:
   - `-e KEY=VALUE` / `--env KEY=VALUE` (repeatable) — value used **verbatim**.
     Hidden from `--help` unless `SPARKRUN_ADVANCED=1`.
   - `-o env.KEY=VALUE` — the generic override path, so the value goes through
     `coerce_value`: `-o env.X=true` arrives as `True`, not `true`. Prefer `-e`
     for anything a runtime parses itself.

   Both split on the **first** `=` only (`-e ALLOC=expandable_segments:True` is
   safe), and `-e KEY=` sets an empty value — the way to blank out a platform or
   cluster default. `-e` wins if a key is given both ways.
2. Cluster `env` / `env_file`.
3. **Platform** — `HardwarePlatformPlugin.default_env(runtime_name, accelerator,
   runtime_family=…)`, targeted at platform × runtime × accelerator. Today
   DGX Spark (GB10) sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for
   the `vllm` and `sglang` families, which reduces allocator fragmentation on
   GB10's unified memory. Runtimes that manage their own memory (llama.cpp,
   TRT-LLM) are untargeted. Because this is a *tier* rather than a default
   written into the recipe, you can override it with any value — including an
   empty one (`-o env.PYTORCH_CUDA_ALLOC_CONF=`).

Below all of these sit the runtime's own `get_common_env()` / cluster env.

### Environment templates

Put templates directly in `env` when a value depends on effective recipe
configuration or the prepared launch. Sparkrun detects reserved tokens
automatically; values without them remain literal. Conditional `overrides[].env`
uses the same rules.

```yaml
defaults:
  tensor_parallel: 4
  port: 8000
env:
  OFFLOAD_MODE: "nvme"
  TP_SIZE: "{config.tensor_parallel}"
  SERVER_PORT: "{config.port}"
  NODE_RANK: "{launch.node_rank}"
  NNODES: "{launch.num_nodes}"
  MODEL_PATH: "{launch.model_path}"
  PACKED_DIR: "{launch.runtime_cache_dir}/engram/{launch.model_revision}"
```

Templates are string values. `{config.NAME}` reads a scalar from the effective
configuration, including CLI overrides. It does not look up the controller's
environment. `{launch.NAME}` accepts these fields:

| Field | Meaning |
|---|---|
| `model_path` | Prepared model directory or selected GGUF file, mapped into the workload's mounts. Local execution uses its host path. |
| `model_revision` | Known revision from the prepared model, including an imported manifest. Empty string for a resolved local model without a known revision. |
| `runtime_cache_dir` | This launch's persistent compilation-cache mount, also exposed to in-container hooks as `SPARKRUN_RUNTIME_CACHE_DIR`. Local execution uses the host directory. |
| `num_nodes` | Number of selected, distinct physical hosts. |
| `node_rank` | Zero-based position in that host order; a node ordinal, not a GPU/process rank. |
| `node_host` | Selected host name for this container. |
| `cluster_id` | Launch cluster identifier. |

For standard launches, each value is rendered once per node after asset preparation and before
replacement of an existing workload. The same values reach container creation,
image healthchecks, in-container hooks/mods, and the serving process. A hook does
not need to persist exports or write an environment file. Controller-side
`post_commands` do not inherit the workload's environment.

Only the two namespaces above are supported. There is no shell evaluation,
ambient environment lookup, recursive substitution, attribute/index access,
or format conversion. JSON, shell `$VAR` / `${VAR}` and unrelated braces stay
unchanged. Escape a reserved token as `{{launch.node_rank}}` to pass the literal
`{launch.node_rank}`. Missing fields,
non-scalar configuration, and unknown launch fields fail explicitly; referencing
`runtime_cache_dir` with caching disabled also fails.

A literal CLI override (`-e KEY=value` or `-o env.KEY=value`) replaces that key's
template, including with an empty value. CLI values are never interpolated.
Rendered values occupy the recipe env tier; existing runtime tuning and managed
communication precedence still applies. Exports and fingerprints retain source,
excluding resolved node paths. Export escapes reserved tokens in literal CLI
values so reloading preserves their meaning and identity. The earlier separate
`env_templates` proposal is not part of the recipe schema.

Model fields trigger read-only checks of the prepared cache on each target host.
A pinned commit needs no `refs/main`; a branch/tag must have its cached ref.
All nodes must contain the same selected commit and indexed weight files must
exist. There is no arbitrary snapshot fallback or download during resolution.
For local paths, the path must exist. A resolved local model without a known revision renders
`{launch.model_revision}` as an empty string, even if the recipe retains an HF pin. For example,
`engram/{launch.model_revision}` becomes `engram/`; recipes that require revision-specific caches must account
for this. A revision supplied by a validated manifest is preserved. Missing launch facts and failed model
resolution still raise errors, as do empty required paths such as `launch.model_path`.
A GGUF selector must identify one file or a complete shard set. These checks
establish path availability, not model correctness or weight-content hashes.

Dry runs perform no model probes and display `<unresolved:launch.model_path>`
and `<unresolved:launch.model_revision>` where applicable. Configuration, ranks,
and cache paths still render. Docker and local execution support path fields.
Normal transfer modes, including `--transfer-mode delegated`, are supported:
resolution uses the prepared cache on the selected hosts after distribution.
Execution strategies must explicitly own environment resolution; external-script
runtimes remain unsupported. `api.materialize()` requires a strategy-provided
resolver for templated recipe env. ColdSnap resolves templates during capture
and restores their captured values, with compatibility checks for changed inputs.
Its `runtime_cache_dir` is `/var/cache/coldsnap/runtime` inside the capsule;
restore does not probe the ordinary model or runtime cache. Referencing a host
name or cluster ID binds those values to the capture; moving them requires
recapture. ColdSnap currently rejects ordinary hooks and mods.
TRT-LLM MPI requires identical rendered values across nodes. Path templates require
structured `executor_config.volumes` instead of raw Docker mount flags; mounts
that hide the model or cache are rejected.

### Metadata

Informational fields for VRAM estimation, display, and search. Not passed to runtime.

```yaml
metadata:
  description: "Qwen3 8B — general purpose"
  maintainer: "you <you@example.com>"
  category: agent
  model_params: 8B           # or 8000000000
  model_dtype: bfloat16      # float32, float16, bfloat16, int8, fp8, int4, awq4, gptq, nvfp4, q4_k_m, q8_0, ...
  kv_dtype: fp8_e5m2         # KV cache dtype (default: bfloat16); also accepts nvfp4_ds_mla / fp8_ds_mla
  num_layers: 32
  num_kv_heads: 8
  head_dim: 128
  base_model: org/original-checkpoint  # optional HF architecture reference for prepared cores
  base_model_revision: COMMIT_SHA    # optional; independent of the served model_revision
  max_model_len: 32768               # estimation-only context length; not passed to the runtime
  model_vram: 16.5           # GB override — skips param-based calculation
  kv_vram_per_token: 0.0001  # GB/token override — skips architecture-based calculation
  quantization: awq          # Quantization method: awq, gptq, fp8, nvfp4, mxfp4, auto-round, bitsandbytes, compressed-tensors, none
  quant_bits: 4              # Quantization bit width (4, 8)
```

sparkrun auto-detects `model_params`, `model_dtype`, `num_layers`, `num_kv_heads`, `head_dim`, `quantization`, and
`quant_bits` from HuggingFace Hub config when not provided. Both `config.json` (`quantization_config` block) and
`hf_quant_config.json` (modelopt supplement, e.g. NVIDIA NVFP4 models) are checked. When `hf_quant_config.json`
contains `kv_cache_quant_algo`, it is used to set `kv_dtype` if not already specified. Metadata values always take
precedence over auto-detected values.

For prepared formats that omit a Transformers `config.json`, set
`metadata.base_model` to the original HF checkpoint. Its config supplies the
attention architecture and model context limit. `metadata.base_model_revision`
pins that lookup independently of the prepared core's `model_revision`.
Downloads, serving, and the public model name still use the top-level `model`.
`metadata.max_model_len` sizes KV demand when no serving `max_model_len` is set;
it does not change the prepared core's captured capacity.

The base reference supplies architecture only. Its checkpoint sizes and
quantization do not describe the prepared core's GPU residency. Provide
`metadata.model_vram` or `model_params` plus `model_dtype` when those values are
known. Otherwise weights remain unknown and the fit remains unverified.

The `kv_cache_dtype` is resolved in priority order: CLI override → `metadata.kv_dtype` → HuggingFace quant config →
`defaults.kv_cache_dtype` → `--kv-cache-dtype` parsed from the `command:` template (last resort, with a warning).
When the dtype is resolved from the command template, it is written back to `metadata.kv_dtype` so subsequent
estimates are stable. When no dtype is resolved at all, the estimator defaults to `bfloat16` for computation but
leaves `VRAMEstimate.kv_dtype` as `None` so the CLI can display `bfloat16 (default)` rather than silently reporting
a guessed value.

#### Explicit KV allocation

For vLLM, put a fixed per-GPU KV budget in runtime defaults:

```yaml
defaults:
  kv_cache_memory_bytes: 8G
```

`8G` means 8 GiB (binary); `8g` means 8 billion bytes (decimal). Raw positive
integer bytes are also accepted. CLI overrides take precedence. A custom command
must carry the flag itself, since a template is rendered verbatim: use
`--kv-cache-memory-bytes {kv_cache_memory_bytes}` (or a literal budget, or the
`--kv-cache-memory` alias). A template without the flag leaves the KV cache to
vLLM, whatever `defaults` says. Invalid explicit budgets fail planning rather
than silently using an estimate.

This budget is allocated **on every GPU**: it is not divided by TP or PP, nor
multiplied by request count. The reported per-GPU total is sharded weights plus
that allocation. Estimated context demand is shown separately, and
`gpu_memory_utilization` does not determine the KV allocation when explicit bytes
are supplied. Runtime validation still checks whether the context fits.

For hybrid linear/MLA models, the generic MLA estimator cannot size the whole
cache. Such models report unknown context capacity instead of treating every
layer as MLA. An explicit KV budget still gives a useful allocation estimate.
See [GPU allocation admission](docs/MULTIPLATFORM.md#gpu-allocation-admission)
for the distinction between memory fit and exclusive/shared placement.

#### Multi-head Latent Attention (DeepSeek)

MLA models cache one *compressed latent* per token per layer instead of a K and V entry per attention head, so the
generic `2 * num_layers * num_kv_heads * head_dim * bytes` sizing overestimates their KV cache by one to two orders of
magnitude. sparkrun detects MLA from the HuggingFace config (`qk_rope_head_dim`, plus `kv_lora_rank` on V2/V3 or
`head_dim` on V4) and sizes the latent cache instead.

MLA is one *KV cache strategy* among several; each one declares the `metadata` fields it reads, so the table below is
generated by the strategy rather than by the estimator. Auto-detected fields, all overridable in `metadata`:

| Field               | Meaning                                                                                  |
|---------------------|------------------------------------------------------------------------------------------|
| `kv_lora_rank`      | Compressed-latent width, **excluding** the RoPE tail. Its presence switches KV sizing to the MLA path. |
| `qk_rope_head_dim`  | RoPE tail cached alongside the latent.                                                    |
| `compress_ratios`   | DeepSeek V4 per-layer cache compression; layers at ratio ≤ 1 are sliding-window layers.   |
| `model_type`        | Selects the packed slot layout (e.g. `deepseek_v4`).                                      |
| `layer_types`       | Per-layer attention types; mixed linear/MLA cache sizing is reported as unknown.          |
| `index_head_dim`    | Sparse-attention indexer width. Not sized; its presence marks the estimate as a floor.     |

The two generations spell the latent differently, and sparkrun normalizes them: V2/V3 name `kv_lora_rank` and cache
the RoPE tail *in addition* to it (512 + 64 = 576 elements), while V4 has no `kv_lora_rank` and folds both into
`head_dim` (512 total, of which 64 is the tail). Auto-detection reports the **NoPE width** for both — 512 for V3, 448
for V4 — so the tail is added exactly once. Pin `kv_lora_rank` by hand only if you are giving the NoPE width.

Runtimes that pack the latent, its block scales and the RoPE tail into a fixed-width uint8 slot are named through
`kv_dtype` / `defaults.kv_cache_dtype`: `fp8_ds_mla` and `nvfp4_ds_mla` (656 bytes per token per layer; 584 on
DeepSeek V4). Naming one of these is on its own enough to select MLA sizing.

Two consequences worth knowing when reading an estimate:

- **The latent cache is replicated on every tensor-parallel rank** — it has no head dimension to shard — so raising
  `--tp` does not shrink it. Pipeline parallelism still splits it by layer.
- For sparse-attention models the estimate covers the **latent cache only**, so treat it as a floor. DeepSeek V4
  also keeps a sliding-window cache and V3.2 a sparse-indexer cache (roughly 132 bytes per token per layer); neither
  is sized. Whichever apply are named in a warning on the estimate.

Use `kv_vram_per_token` to override the whole calculation if a runtime's real footprint differs. Note it follows
the same sharding rule: on an MLA model the override is divided by pipeline parallelism only, not by `--tp`, so
the figure you supply is one rank's replicated latent cache rather than a cluster-wide total.

> **Pinning architecture metadata on an MLA model.** Pinning `num_layers`, `num_kv_heads` and `head_dim` *together
> with* `model_dtype` (or `model_vram`) suppresses the HuggingFace config fetch — all of them are needed; pinning the
> three architecture fields alone still leaves `model_dtype` missing, which keeps detection running. Once the fetch is
> suppressed, MLA can no longer be auto-detected and the estimate falls back to the generic formula: for DeepSeek-V3,
> 122 GB instead of 2.1 GB at 32k context. Pin `qk_rope_head_dim` (and `kv_lora_rank`, unless `head_dim` already holds
> the whole cached width) alongside them, or name an `*_ds_mla` layout in `kv_dtype`; any one of those signals is
> enough. Pinning `qk_rope_head_dim` on its own is accepted but warns, since it cannot distinguish a compressed-latent
> cache from an ordinary one.

#### Hybrid attention + recurrent (NemotronH, Qwen3-Next / Qwen3.5)

These models interleave a few full-attention layers with many Mamba2 or GatedDeltaNet layers. Only the attention
layers keep a per-token KV cache; a recurrent layer keeps a fixed state per *sequence*. The generic formula counts
every layer, which overestimates Nemotron-3-Super (8 attention layers of 88) about 11x. sparkrun reads the layer layout
from `hybrid_override_pattern`, `layers_block_type` or `layer_types` and sizes the attention layers plus one
sequence's recurrent state. A layout with no recurrent layer (sliding + full attention) is not treated as hybrid.

| Field                   | Meaning                                                                                       |
|-------------------------|-----------------------------------------------------------------------------------------------|
| `attention_layers`      | Layers keeping a per-token KV cache. Its presence switches KV sizing to the hybrid path.       |
| `recurrent_state_bytes` | Recurrent state per sequence, summed over the recurrent layers. Absent → the estimate is a floor. |

The state is counted at the config's `mamba_ssm_cache_dtype`, or float32 when the config names none, so a recipe
serving it in bfloat16 is overestimated by a few hundred MB at most. The maximum-context figure subtracts one
sequence's state from the KV budget before dividing by the per-token cost.

### Benchmark

```yaml
benchmark:
  category: performance       # optional; derived from the framework's primary
                              # category when omitted (perf for llama-benchy,
                              # tools for tool-eval-bench, ...).
  framework: llama-benchy     # default framework for the category
  timeout: 3600
  args: # or put args at top level (auto-swept)
    pp: [ 2048 ]
    tg: [ 32, 128 ]
    concurrency: [ 1, 2, 5 ]
```

Used by `sparkrun benchmark perf <recipe>`. CLI `-b KEY=VALUE` overrides
measurement arguments; `-o KEY=VALUE` changes serving recipe defaults.

**Category subcommands.** `sparkrun benchmark` accepts a category positional
that pins the kind of benchmark (and the default framework for it):

```
sparkrun benchmark performance <recipe>     # alias: sparkrun benchmark perf
sparkrun benchmark tools       <recipe>
sparkrun benchmark <recipe>                  # back-compat: == performance
sparkrun benchmark run <recipe>              # legacy entry; no category
```

Pinning a category and an incompatible `--framework` raises
`FrameworkCategoryMismatch`. New categories appear automatically once a
plugin registers them (`BenchmarkingPlugin.categories`).

**Resume / fresh.** Resumable runs (frameworks that implement
`build_task_list`) write progress state to
`~/.cache/sparkrun/benchmarks/<benchmark_id>/`. CLI flags:

```
--resume   # non-interactive: resume if compatible state exists, else fresh
--fresh    # delete prior state and start over (mutually exclusive with --resume)
```

When neither flag is set and stdin is a TTY, the CLI prompts. Non-TTY
defaults to resume. The library API (`sparkrun.api.benchmark`) exposes the
full `ResumeMode` enum (`AUTO`, `IF_EXISTS`, `FRESH`, `REQUIRED`) through
`BenchmarkOptions.resume`; use `decision_callback(BenchmarkDecision) -> bool`
for interactive choices with `AUTO`. The API defaults to `IF_EXISTS`. See
[progress and decisions](docs/BENCHMARK_API.md#progress-and-decisions).

**Measurement provenance.** Resumable checkpoints preserve the effective
credential-free recipe, serving overrides, hosts, runtime, and image evidence.
Resume validates those inputs against the running job. Completed results can
retry pending publication without relaunching or remeasuring. See
[effective measurement provenance](docs/BENCHMARK_API.md#effective-measurement-provenance)
for image pinning, legacy state, and native executor behavior.

**Spark Arena.** The bundled `arena` benchmark integration selects the
`@official/spark-arena-v2` profile and handles publication separately from the
measurement framework. With that integration enabled, category commands accept
`--arena`; `sparkrun arena benchmark` remains a companion entry point. Python
callers use `BenchmarkOptions(integrations={"arena": {}})`. See
[the integration guide](src/sparkrun/plugins/sparkarena/README.md).

### Version

| Field            | Type           | Default | Description                                                     |
|------------------|----------------|---------|-----------------------------------------------------------------|
| `recipe_version` | `"2"` \| `"1"` | `"2"`   | v1 = legacy eugr format (deprecated). See Runtime Resolution     |
| `min_sparkrun_version` | string | unset | Minimum Sparkrun core version required to run this recipe, e.g. `"0.4.0"`. |

```yaml
min_sparkrun_version: "0.4.0"
```

This optional field accepts a Python package version (PEP 440), not a range such
as `>=0.4.0`. An absent or `null` value imposes no minimum. Sparkrun compares it
with the installed **core package** version, independent of application branding
or the displayed update-channel suffix. Numeric version ordering applies;
`0.10.0` is newer than `0.9.0`, and `0.4.0rc1` is older than `0.4.0`.

An insufficient or unverifiable installed version stops planning/launch before
transport or workload preparation, and reports the requirement, installed
version, and an upgrade command (`sparkrun setup update` for standard installs).
Supplied plans are checked again at execution/materialization. Recipes can still
be loaded, inspected, and exported; `recipe validate` reports incompatibility as
an error. The field survives includes, exports, and saved recipe state.

Enforcement requires a Sparkrun release that recognizes this field (introduced
in 0.4.0); older releases cannot retroactively enforce it.

---

## Config Chain

Resolution order (highest priority first):

```
CLI overrides  →  matched overrides:  →  recipe defaults  →  platform defaults  →  runtime defaults
```

```bash
sparkrun run my-recipe -o max_model_len=8192 --port 9000
```

1. CLI: `{port: 9000, max_model_len: 8192}`
2. Recipe defaults: `{port: 8000, tensor_parallel: 2, gpu_memory_utilization: 0.9}`
3. Result: `{port: 9000, max_model_len: 8192, tensor_parallel: 2, gpu_memory_utilization: 0.9}`

`{model}` is always injected from the top-level `model` field. Substitution is iterative (handles nested references like
`base_url: "http://localhost:{port}"`).

---

## Including Another Recipe (`include:`)

A recipe can be a small change to another one. It names one base and states only what differs:

```yaml
# qwen3.8-27b-dflash.yaml
include: qwen3.8-27b-mtp              # a recipe file in the same directory
defaults:
  speculative_config: {method: dflash, model: some-org/draft, num_speculative_tokens: 7}
```

`include:` takes one reference: either a sibling file (`base` or `base.yaml`, with no path separators) or a fully
qualified registry recipe (`"@official/qwen3.8-27b"`). A base may itself use `include:`. Chains are capped at 8 levels
and cycles are an error. `recipe validate` suggests flattening chains more than one level deep.

Merge rules, outer over base:

| Kind                         | Rule                                                                            |
|------------------------------|---------------------------------------------------------------------------------|
| mappings (`metadata`, …)     | merged key by key                                                               |
| values inside `defaults`/`env` | **replaced whole**: `speculative_config: {…}` replaces the base's mapping     |
| scalars and lists            | replaced (`mods`, `pre_exec`, `command`, …)                                     |
| `overrides:`                 | appended (base entries first, then the outer recipe's)                          |
| explicit `null`              | deletes the inherited key                                                       |

- **Trust** is the least-trusted recipe in the chain. A local recipe including a third-party registry recipe gets that
  registry's trust, so its hooks still prompt.
- **Mods inherited from a registry base** resolve in that registry (they are rewritten to `@registry/<mod>`).
- **Changing `model:`** preserves the base's `metadata` under the same key-by-key merge rules. This keeps declared
  weight and KV-cache dtypes for model variants using the same runtime setup. Review inherited parameter counts,
  architecture fields, model URLs and other model-specific estimates when switching models: override changed values,
  set individual fields to `null` to remove them, or use `metadata: null` to clear the whole block and allow detection.
- **Names are strict.** Sibling and registry names start alphanumeric and contain no `..` or absolute parts, and the
  resolved file (after symlinks) must stay in its directory or registry.
- **URL-fetched recipes** may only include `@registry/…` recipes.
- `sparkrun export recipe` emits the **flattened** recipe. `--keep-include` emits the file as written.
- v1 recipes cannot take part.

---

## Conditional Overrides (`overrides:`)

One recipe can carry tuning for several layouts or hardware combinations:

```yaml
defaults:
  max_num_seqs: 8
  gpu_memory_utilization: 0.90
overrides:
  - when: {nodes: 1}
    defaults: {max_num_seqs: 1, max_model_len: 65536}
  - when: {arch: sm_120}                       # RTX PRO 6000 / 5090
    defaults: {gpu_memory_utilization: 0.95}
  - when: {nodes: {gt: 1}, capability: "rdma:roce-v2"}
    defaults: {max_num_batched_tokens: 2048}
  - when: {config: {speculator: none}}
    defaults: {max_num_seqs: 32}
```

**Use overrides for what is specific to this model on a given combination.** Facts about the hardware itself, such as
`CUTE_DSL_ARCH`, allocator settings or fabric env, come from the platform tier and should not be restated per recipe.

**`when:`**. Keys AND together. A value is a scalar (equality), a list (any of), or a mapping of operators
(`eq`, `ne`, `in`, `not_in`, `gt`, `gte`, `lt`, `lte`).

| Selector                                       | Reads                                                              |
|------------------------------------------------|--------------------------------------------------------------------|
| `tp`, `pp`, `dp`, `ep`, `cp`                   | resolved parallelism (recipe + CLI)                                |
| `nodes`, `gpus_per_node`                       | hosts the launch spans; GPUs per host                              |
| `runtime`, `runtime_family`                    | e.g. `vllm-distributed`, `vllm`                                    |
| `config: {key: …}`                             | the config **before** any override applies (recipe + CLI `-o`)    |
| `platform`, `vendor`, `accelerator`            | e.g. `dgx-spark`, `nvidia`, `gb10`                                 |
| `arch`                                         | `sm_121` (GB10), `sm_120` (RTX PRO 6000). `sm_120a` also accepted  |
| `capability`                                   | accelerator tags (`unified-memory`, `rdma:roce-v2`, …)             |
| `memory_gb`                                    | per-accelerator memory (GiB; unified-memory parts: host RAM)       |

Hardware selectors are evaluated per accelerator: `accelerator` and `arch` must hold for the same device. A launch
always runs on hosts that agree on every hardware `when:`. On a mixed cluster (say GB10s and RTX PRO boxes),
sparkrun splits the hosts into groups that agree, lets the scheduler pick where rank 0 would go, and places the launch
within that host's group with that group's overrides. If that group has no room it tries the others, and the run output
says which group was used. A `layout:` that pins hosts across a hardware split is refused. A selector or operator this
sparkrun does not know makes the entry **not match**, and `recipe validate` warns about it.

**Layers**: `defaults`, `env`, `container`. Matching entries apply in list order and later wins. CLI `-o`, `-e` and
`--image` always win. An override cannot set `port`, `served_model_name` or parallelism keys, because those identify
the workload or are read by `when:`.

`sparkrun run` (including `--dry-run`) prints which entries matched and why the others did not. Workload identity is
unaffected by what matched: `stop` / `logs` / `--ensure` find the deployment without re-evaluating anything.

**Realizing a recipe for your hardware.** `sparkrun export recipe <recipe> --realize` takes the same host and override
options as `run` (`--hosts` / `--cluster`, `--tp`, `-o`, …). It probes the hosts and places the workload exactly as `run`
would, launches nothing, and writes a plain recipe with the matching entries and your CLI values baked into `defaults` /
`env` / `container` and the `overrides:` block removed. Launching the result on the same hardware renders the same serve
command. It is how you turn an `@lil/<Entry>` into an ordinary v2 recipe. Details:

- `metadata.realized_for` records what it was realized against (platform, accelerator, node count, no host names).
- A default that only fed a `when: {config: …}` predicate (lil's `speculator`) is dropped, since nothing reads it once
  the overrides are gone. Pass it with `-o` to keep it.
- Platform defaults (DGX Spark's `CUTE_DSL_ARCH`, its `gpu_memory_utilization` fallback) are **not** written in. The
  platform applies them at launch, and writing them into the recipe would restate hardware facts.

**Pinning.** A realized recipe is pinned by default:

- **Container:** `container:` (and each `containers:` entry) becomes `repo@sha256:…`. The image goes through the
  recipe's builder first, so an eugr `:latest` sentinel pins the GHCR nightly the launch would actually pull. A recipe
  that relied on the platform's default image gets it written in, pinned.
- **Model:** `model_revision` becomes a commit.
- **Provenance:** `metadata.pinned` records when, how, and the references it replaced.

| Mode            | Container digest from                                | Model commit from                                   |
|-----------------|------------------------------------------------------|-----------------------------------------------------|
| default         | the registry (what the tag names now; no pull)       | the Hugging Face Hub                                |
| `--offline`     | the placed hosts (what is resident; all must agree)  | the hosts' caches (else this machine's, if a host lacks it) |
| `--no-pin`      | not pinned                                           | not pinned                                          |

`--offline` never leaves the cluster. It handles images sparkrun distributed by `docker save | docker load`: those
carry no registry digest on the hosts, so the digest is taken from a copy with the same image id (typically this
machine's). A recipe that builds its image locally (eugr `--use-wheels`) cannot be pinned, and says so: use
`--no-pin`. A separate draft model in `speculative_config.model` is reported, not pinned. Registry access is anonymous
or uses inline credentials in `~/.docker/config.json`; credential helpers are not run (use `--offline` for a private
image the hosts already have).

---

## Command Templates

When `command` is set, sparkrun renders `{key}` placeholders from the config chain. When omitted, the runtime builds the
command from structured `defaults`.

```yaml
command: |
  vllm serve \
      {model} \
      --port {port} \
      -tp {tensor_parallel} \
      --gpu-memory-utilization {gpu_memory_utilization}
```

- Unresolved placeholders are left as-is
- Trailing spaces after backslash continuations (`\ \n`) are auto-fixed
- The runtime may auto-append flags (e.g. `--served-model-name`) if the template omits them

### Literal braces (JSON-valued flags)

**Write literal braces plainly. No escaping.** A `{...}` span containing another brace can't be a placeholder, so JSON
passes through untouched — and a placeholder nested inside it still resolves:

```yaml
command: |
  vllm serve {model} \
      --speculative-config '{"method":"mtp","num_speculative_tokens":{num_speculative_tokens}}' \
      --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"]}'
```

This applies to `defaults` values as well as to the command template.

> **Deprecated: doubled braces.** v1 (eugr) recipes escape a literal brace by doubling it (`'{{"a":1}}'`). sparkrun
> still honors that — a doubled brace collapses to one, so a v1 command pasted into a v2 recipe works rather than
> shipping `{{...}}` to the runtime — but `sparkrun recipe validate` reports it (`deprecated-brace-escape`) and it
> **will not be supported in v3**.
> Do not write new recipes this way. The convention is detected from `{{` and then applies to the whole template, so a
> template mixing both spellings collapses the `}}` that merely closes a nested plain-JSON object.

Lifecycle hooks (`pre_exec` / `post_exec` / `post_commands`) render `{key}` and pass plain JSON through identically,
but never collapse `{{` — a hook body is shell, where a doubled brace may be meant literally.

**When to use templates:** full control over flags, ordering, runtime-specific features not in the flag map. **When to
omit:** standard configs where the runtime's `generate_command()` is sufficient.

---

## Runtime Resolution

When `runtime` is empty or `"vllm"`:

| Condition                                                             | Resolved Runtime   |
|-----------------------------------------------------------------------|--------------------|
| `distributed_executor_backend: ray` in defaults or command            | `vllm-ray`         |
| Bare `vllm` or empty                                                  | `vllm-distributed` |
| Command starts with `sglang serve` / `python -m sglang.launch_server` | `sglang`           |
| Command starts with `llama-server`                                    | `llama-cpp`        |
| Command starts with `trtllm-serve` / `mpirun...trtllm`                | `trtllm`           |

Builder inference is a **separate** step and does not pick a runtime: `recipe_version: "1"`, `build_args`, or a
`ghcr.io/spark-arena/dgx-vllm-eugr-nightly*` `container:` set `builder: eugr` when `builder:` is not declared, and the
runtime still resolves from the table above. (The `eugr-vllm` *runtime* is reached only by naming it explicitly, and is
itself deprecated — use `runtime: vllm-ray` with `builder: eugr`.)

`mods` is **not** a builder signal. It was, while mods existed only to patch an eugr build; it is part of the v2 spec
now and works with any builder or none. `sparkrun recipe validate` reports an inferred builder (`implicit-builder`)
only when it was inferred from a **third-party** image — for a first-party `ghcr.io/spark-arena/` image sparkrun owns
both the image and the rule, so keeping them in step is its job, not the recipe author's.

Explicit `runtime` always wins. Command-hint detection only fires when `runtime` is omitted.

### Available Runtimes

| Runtime            | Clustering                                          | Strategy                                       |
|--------------------|-----------------------------------------------------|------------------------------------------------|
| `vllm-distributed` | Native (`--nnodes`, `--node-rank`, `--master-addr`) | Each node runs `vllm serve`                    |
| `vllm-ray`         | Ray head/worker                                     | Ray cluster, exec serve on head                |
| `sglang`           | Native (`--dist-init-addr`, `--node-rank`)          | Each node runs `sglang.launch_server`          |
| `llama-cpp`        | RPC (experimental)                                  | Workers run `rpc-server`, head uses `--rpc`    |
| `trtllm`           | MPI (`mpirun` + rsh wrapper)                        | `sleep infinity` containers + `mpirun` on head |
| `eugr-vllm`        | Ray (inherits vllm-ray)                             | eugr container builds + Ray cluster            |
| `atlas`            | Native (`--rank`, `--world-size`, `--master-addr`)  | Atlas Spark (azeezish/atlas-gb10) — pure-Rust LLM inference; each rank runs `atlas serve`, rank 0 only HTTP |
| `modular-max`      | None — single-node only                             | Modular MAX (`max serve`); tensor parallelism uses local GPUs via `--devices` (never multi-node) |
| `tensorfold`       | Solo; native TP with upstream `--tp/--rank/--master` | TensorFold Zig/CUDA server (OpenAI Chat/Responses/Messages). One upstream runtime: `tensor_parallel` sets the world, followers start **before** rank 0, and the engine refuses worlds a model does not support. See [docs/TENSORFOLD.md](docs/TENSORFOLD.md). |

TensorFold does not use the generic `Common Defaults Keys` column mapping below
for TP: `max_num_seqs` maps to the engine's `--parallel` (request concurrency,
**not** tensor parallelism), `max_model_len` maps to `--context`, and
`served_model_name` maps to `--name`.  Multi-node TP is selected by
`tensor_parallel`, and the runtime emits the upstream `--tp/--rank/--master`
flags; no per-model family key exists.

### Common Defaults Keys

| Key                      | vLLM                       | SGLang                  | llama.cpp            | TRT-LLM               | Atlas                 | Description                       |
|--------------------------|----------------------------|-------------------------|----------------------|-----------------------|-----------------------|-----------------------------------|
| `port`                   | `--port`                   | `--port`                | `--port`             | `--port`              | `--port`              | Serve port                        |
| `host`                   | `--host`                   | `--host`                | `--host`             | `--host`              | `--host`              | Bind address                      |
| `tensor_parallel`        | `-tp`                      | `--tp-size`             | `--split-mode row`   | `--tp_size`           | `--tp-size`           | TP degree (= node count on Spark) |
| `pipeline_parallel`      | `-pp`                      | `--pp-size`             | `--split-mode layer` | `--pp_size`           | —                     | PP degree                         |
| `ep_size`                | —                          | `--ep-size`             | —                    | —                     | `--ep-size`           | Expert-parallel degree            |
| `gpu_memory_utilization` | `--gpu-memory-utilization` | `--mem-fraction-static` | —                    | —                     | `--gpu-memory-utilization` | GPU memory fraction          |
| `max_model_len`          | `--max-model-len`          | `--context-length`      | `--ctx-size`         | `--max_seq_len`       | `--max-seq-len`       | Max sequence length               |
| `served_model_name`      | `--served-model-name`      | `--served-model-name`   | `--alias`            | —                     | `--model-name`        | Model name in API                 |
| `dtype`                  | `--dtype`                  | `--dtype`               | —                    | —                     | (auto)                | Model dtype                       |
| `quantization`           | `--quantization`           | `--quantization`        | —                    | —                     | (auto)                | Quantization method               |
| `trust_remote_code`      | `--trust-remote-code`      | `--trust-remote-code`   | —                    | `--trust_remote_code` | (no-op)               | Allow remote code                 |
| `kv_cache_dtype`         | `--kv-cache-dtype`         | `--kv-cache-dtype`      | —                    | via extra config      | `--kv-cache-dtype`    | KV cache dtype                    |

Any key can appear in `defaults` — there is no fixed schema. Runtime-specific keys (e.g. `tool_call_parser`, `ctx_size`,
`n_gpu_layers`, `reasoning_parser`) are passed through to command template substitution.

#### Structured values and booleans

Without a `command:` template, values are rendered like this:

- **Mappings and lists**, and strings that already hold a JSON object or array, are passed as one shell-quoted
  compact JSON argument, so this renders `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`:
  ```yaml
  defaults:
    speculative_config: {method: mtp, num_speculative_tokens: 3}
  ```
  Other JSON-valued flags work the same way: `compilation_config`, `attention_config`, `hf_overrides`,
  `limit_mm_per_prompt`, `default_chat_template_kwargs`, `model_loader_extra_config`, `engram_config`.

  To change one field from the CLI, use a dotted key. The other fields are kept, nested fields work, and a JSON-string
  value is refined the same way:
  ```bash
  sparkrun run my-recipe -o speculative_config.method=dflash -o speculative_config.draft_load_config.load_format=auto
  ```
  The value must already be a mapping, whether from the recipe, a matched `overrides:` layer, or an earlier
  `-o key={...}`. Otherwise the option is refused, so give the whole value as JSON instead. A changed
  `speculative_config.model` is the drafter that gets distributed. `env.KEY` is not a path: it sets container env.
- **Plain values** are passed as written. A `$HOME/...` path still expands on the host.
- **Booleans** emit the bare flag when true. For vLLM flags that are on by default (`enable_prefix_caching`,
  `enable_chunked_prefill`, `async_scheduling`, `enable_flashinfer_autotune`, `scheduler_reserve_full_isl`), `false`
  emits `--no-<flag>`. Other booleans are simply omitted when false.

#### B12X vLLM flags

The vLLM flag map also covers the B12X fork's serving surface (as shipped in
`ghcr.io/spark-arena/dgx-vllm-eugr-nightly-b12x`), each emitted only when set:

- **Kernel backends:** `linear_backend`, `moe_backend`, `gdn_prefill_backend`, `gdn_decode_kernel`,
  `kda_prefill_backend`, `mamba_backend`
- **Prefill scheduling:** `prefill_policy`, `prefill_compute_share`, `prefill_compute_half_life`,
  `prefill_schedule_interval`, `max_parallel_prefills`, `decode_refill_target`, `scheduler_reserve_full_isl`
- **Cache and memory:** `recurrent_checkpoint_policy`, `prefix_cache_retention_interval`, `engram_config`,
  `mamba_cache_mode`, `kv_cache_memory_bytes`
- **Other:** `dcp_comm_backend`, `jit_monitor_mode`

A stock vLLM image rejects the fork-only ones, so name them only on a B12X image.

#### Keys the runtime doesn't recognise

A recipe with no `command:` template has its serve command built by iterating the runtime's flag map, so a `defaults`
key that map doesn't list reaches nothing — it is **dropped**, and the engine uses its own default instead. The same
is true of a `-o key=value` override. Nothing about the resulting deployment looks wrong, which is how an `@atlas`
recipe's `lm_head_dtype: bf16` correctness pin served weeks of traffic at NVFP4 ([#276]).

sparkrun now reports these at launch (including under `--dry-run`):

```
Recipe 'my-recipe' sets defaults the 'atlas' runtime does not understand, so they are dropped from the serve
command and the engine will use its own default instead: lm_head_dytpe. ...
Override(s) -o max_num_seqz have no effect: the 'atlas' runtime does not understand it, ...
```

A key is *not* reported when it is referenced as a `{placeholder}` in the recipe's `command:` template or in another
default's value — that is the documented pass-through above, and it doubles as the workaround if your sparkrun build
predates an engine flag you need:

```yaml
command: spark serve {model} --port {port} --brand-new-flag {brand_new_knob}
defaults:
  brand_new_knob: 7
```

It is a warning rather than an error on purpose: recipes come from registries that version independently of sparkrun,
so a key this build doesn't know is routinely a *newer* recipe rather than a broken one. Runtimes that haven't
declared their key set (`eugr-vllm`) report nothing at all.

[#276]: https://github.com/spark-arena/sparkrun/issues/276

#### Atlas booleans come in two shapes

Atlas spells boolean options two ways and they are not interchangeable:

- **presence-only** (`enable_prefix_caching`, `disable_thinking`, `video_allow_ffmpeg`, …) — the bare flag when
  truthy, nothing when falsy.
- **value-taking** (`disable_tool_grammar`, `ssm_tail_midchunk`, `gdn_fused_norm`, `prefill_varlen_batch`,
  `ssm_batched_recurrent`, `exact_verify`, `content_loop_watchdog`, `high_speed_swap_graph`) — parsed as
  `Option<bool>`, so *absent* defers to MODEL.toml / the engine default while an explicit `false` **overrides** it.
  Writing `ssm_tail_midchunk: false` emits `--ssm-tail-midchunk false`, not nothing.

Write them as ordinary YAML booleans either way; sparkrun renders the lowercase `true`/`false` Atlas's parser
requires.

#### Atlas high-speed swap

Atlas's block-level KV streaming (`--high-speed-swap`) is enabled with the boolean `high_speed_swap` key, but it
also needs tuning keys to be usable — Atlas requires `--high-speed-swap-dir` whenever the toggle is set. These keys
map to the corresponding `--high-speed-swap-*` flags:

```yaml
defaults:
  high_speed_swap: true
  high_speed_swap_dir: /mnt/nvme/atlas-hss      # required; must differ from the --swap-space-gb mount
  high_speed_swap_gb: 64                          # total NVMe budget (GiB)
  high_speed_swap_resident_blocks: 512           # HBM scratch slots
  high_speed_swap_rank: 32                        # predictor low-rank dim
  high_speed_swap_qd: 8                           # io_uring submission queue depth
  high_speed_swap_cache_blocks_per_seq: 64       # per-sequence HBM cache cap
```

---

## Runtime Cache

Persists compilation and autotune output — torch.compile / Inductor graphs, Triton cubins,
FlashInfer JIT modules, the TRT-LLM autotuner — on the target hosts so a relaunch skips minutes of
recompilation. Containers are `--rm`, so without this it is all discarded on exit.

**On by default.** A host directory is mounted at `/cache/runtime` (sibling of
`/cache/huggingface`) and the relevant env vars are pointed into it, at the lowest env tier — a
recipe's own `env:` always wins.

```yaml
runtime_cache: false          # shorthand: turn it off for this recipe

runtime_cache:                # ...or set individual knobs
  enabled: true
  dir: /mnt/fast/rc           # host-side root (default: ~/.cache/sparkrun/runtime-cache)
  key_by_model: true          # separate tree per model (default: on)
  key_by_image: false         # separate tree per container image (default: off)
  prune:
    enabled: true
    max_age_days: 30
```

Layered: **recipe `runtime_cache:` → CLI `--runtime-cache` / `--no-runtime-cache` → cluster
`runtime_cache:` → `SparkrunConfig` `runtime_cache:` → runtime defaults → baseline.**
`SPARKRUN_NO_RUNTIME_CACHE=1` is a kill switch that beats every layer.

**About `key_by_image`.** It defaults off because the caches that dominate are content-addressed
internally and are correct — and much more useful — in a tree shared across image versions. Turn it
on for a runtime whose cache does not validate what wrote it. `trtllm` already does this for itself
(its autotuner records the TRT-LLM version and GPU but checks neither on load), so TRT-LLM recipes
need no `runtime_cache:` block to be safe.

Trees are aged by a last-used marker that every launch re-stamps, so a cache you use daily never
ages out. Sweep manually with `sparkrun setup prune-runtime-cache --cluster <name> --dry-run`.

---

## Executor Config

Controls how the workload is launched. Layered:
**CLI flags → recipe `executor` / `executor_config` → cluster `executor` / `executor_config` → executor adjustments → runtime executor-config defaults → `SparkrunConfig` → per-executor defaults → dataclass field defaults.**

### Selecting an executor

The `executor:` field picks which executor backend handles the launch. See
[`docs/EXECUTORS.md`](docs/EXECUTORS.md) for the full reference.

```yaml
executor: docker      # default. Docker-driven (production path).
# executor: local     # experimental. Native subprocess. No container.
# executor: k8s       # experimental draft. kubectl run-driven.
```

Recipes that omit `executor:` fall back to whatever `SparkrunConfig.default_executor` is, then to `docker`.

### Docker executor fields (default)

```yaml
executor_config:
  auto_remove: false
  restart_policy: unless-stopped
  shm_size: 20gb
```

| Key              | Type   | Default     | Docker flag    | Description                                                                                                         |
|------------------|--------|-------------|----------------|---------------------------------------------------------------------------------------------------------------------|
| `auto_remove`    | bool   | `true`      | `--rm`         | Remove container on exit                                                                                            |
| `restart_policy` | string | `null`      | `--restart`    | `always`, `unless-stopped`, `on-failure:N`. **Mutually exclusive with `auto_remove`** — forces `auto_remove: false` |
| `privileged`     | bool   | `true`      | `--privileged` | Privileged mode                                                                                                     |
| `gpus`           | string | `"all"`     | (see below)    | GPU device spec (`all`, `device=0,1`)                                                                               |
| `gpu_access_mode`| string | platform    | `--device` / `--gpus` | How the GPU request is spelled: `cdi` → `--device nvidia.com/gpu=<id>`, `gpus` → `--gpus <gpus>`. Defaults per hardware platform (DGX Spark/GB10 → `gpus`, everything else → `cdi`) |
| `ipc`            | string | `"shareable"` | `--ipc`      | IPC namespace. `host` exposes the workload's `/dev/shm` semaphores to systemd-logind's `RemoveIPC` reaper, and needs `--trust` for an untrusted recipe — see [EXECUTORS.md](docs/EXECUTORS.md#ipc-namespace-ipc-and-shm_size) |
| `shm_size`       | string | `"32gb"`    | `--shm-size`   | Shared memory size. Ignored by Docker when `ipc: host`                                                               |
| `network`        | string | `"host"`    | `--network`    | Network mode                                                                                                        |
| `entrypoint`     | string | `null`      | `--entrypoint` | Override the image `ENTRYPOINT`. `null` leaves it untouched; `""` clears it so sparkrun's serve command runs directly |
| `user`           | string | `null`      | `--user`       | UID:GID or `$SHELL_USER` (auto: `$(id -u):$(id -g)` + mount passwd/group)                                           |
| `security_opt`   | list   | `null`      | `--security-opt` | Repeated. Defaults to `[no-new-privileges]` in rootless mode.                                                     |
| `cap_add`        | list   | `null`      | `--cap-add`    | Repeated.                                                                                                           |
| `ulimit`         | list   | `null`      | `--ulimit`     | Repeated. Rootless adds `memlock=-1:-1`, `stack=67108864`.                                                           |
| `devices`        | list   | `null`      | `--device`     | Repeated. Rootless adds `/dev/infiniband`.                                                                          |
| `memory_limit`   | string | `null`      | `--memory`     | Container memory cap.                                                                                               |
| `labels`         | list   | `null`      | `--label`      | Repeated.                                                                                                           |

Use `entrypoint: ""` for images that ship an ENTRYPOINT which consumes sparkrun's generated `bash -c <serve command>` tail:

```yaml
executor_config:
  entrypoint: ""
```

Or, for a one-off run without editing the recipe:

```bash
sparkrun run <recipe> -o entrypoint=''
```

**Which images need this.** sparkrun always appends its launcher as CMD *arguments*, so what an ENTRYPOINT does with
them decides whether the workload starts at all — and the two idioms look identical to `docker image inspect`:

| ENTRYPOINT | Behaviour | Needs `entrypoint: ""` |
|---|---|---|
| absent | the appended CMD *is* the argv | no |
| `["/opt/nvidia/nvidia_entrypoint.sh"]` (and most NGC-derived images) | passthrough wrapper — does setup, then `exec "$@"` | **no** — clearing it *skips that setup* |
| `["vllm","serve"]` | consuming — parses sparkrun's `bash -c …` as its own flags | **yes** |

A consuming ENTRYPOINT fails in a way that points nowhere near the cause: the container's program rejects some flag it
mis-parsed out of sparkrun's launcher, and the serve log dies with the container. sparkrun therefore probes the image
during distribution (before the model sync) and refuses the launch with the fix above; see
[docs/EXECUTORS.md](docs/EXECUTORS.md#entrypoint-preflight). Set `SPARKRUN_NO_IMAGE_PROBE=1` to skip the probe.

### LocalExecutor fields (experimental, `executor: local`)

`LocalExecutor` runs the runtime's serve command as a native subprocess on the
target host — there is no Docker container in the loop. **Limitations**: no
image, no volumes, no Ray strategy, GPU visibility only honors `gpus: all` or
`gpus: device=0,2`.

```yaml
executor: local
executor_config:
  working_dir: /opt/myproject
  log_dir: /var/log/sparkrun
  pid_dir: /var/run/sparkrun
  env_file: /etc/sparkrun.env
  command_prefix: nice -n 10
  gpus: "device=0,2"            # → CUDA_VISIBLE_DEVICES=0,2
```

| Key              | Default                                        | Description                                                                       |
|------------------|------------------------------------------------|-----------------------------------------------------------------------------------|
| `working_dir`    | `null`                                         | `cd <working_dir>` before launch.                                                 |
| `log_dir`        | `$HOME/.cache/sparkrun/local/logs`             | Per-container `<log_dir>/<container_name>.log`.                                   |
| `log_file`       | `null`                                         | Overrides `<log_dir>/...` entirely.                                               |
| `pid_dir`        | `$HOME/.cache/sparkrun/local/pids`             | Per-container `<pid_dir>/<container_name>.pid`.                                   |
| `pid_file`       | `null`                                         | Overrides `<pid_dir>/...` entirely.                                               |
| `env_file`       | `null`                                         | Sourced via `set -a; . <env_file>; set +a` before launch.                         |
| `command_prefix` | `null`                                         | Prepended verbatim (e.g. `nice -n 10 ionice -c2`).                                |

### K8sExecutor fields (experimental draft, `executor: k8s`)

`K8sExecutor` launches workloads as Kubernetes Pods via `kubectl run`. **Limitations**:
`kubectl run` (not full manifests) so init containers / sidecars / volume claims
are unreachable; Docker-specific options (`privileged`, `shm_size`, `ipc`,
`network`) are silently dropped; no Ray cluster strategy.

```yaml
executor: k8s
executor_config:
  k8s_namespace: ml-prod
  k8s_context: prod-east
  k8s_node_selector: nodepool=dgx-spark
  k8s_image_pull_policy: IfNotPresent
  kubeconfig: /etc/k8s/admin.conf
  memory_limit: 128Gi
```

| Key                      | Default | Description                                                                                          |
|--------------------------|---------|------------------------------------------------------------------------------------------------------|
| `k8s_namespace`          | `null`  | `kubectl -n <ns>`.                                                                                   |
| `k8s_context`            | `null`  | `kubectl --context <ctx>`.                                                                           |
| `k8s_node_selector`      | `null`  | `key=value[,key=value]`. Emitted as `--overrides` JSON.                                              |
| `k8s_image_pull_policy`  | `null`  | `--image-pull-policy`.                                                                               |
| `kubeconfig`             | `null`  | `--kubeconfig`.                                                                                      |
| `entrypoint`             | `null`  | When set, emits `kubectl run --command`. `""` uses `bash -c <serve command>` to bypass image ENTRYPOINT wrappers. |

**CLI override:** `sparkrun run --no-rm --restart always my-recipe`

All runtimes automatically inherit executor settings — no per-runtime changes
needed.

---

## Lifecycle Hooks

### Execution Order

```
1. builder.prepare_image()          — build/pull container image
2. Distribution                     — sync container image + model to hosts
3. Container launch                 — docker run
4. pre_exec                         — inside ALL containers, before serve
5. Serve command                    — exec inside container (solo) or direct entrypoint (native cluster)
6. [wait for healthy]               — port check + HTTP /v1/models (only when post hooks defined)
7. post_exec                        — inside HEAD container only
8. post_commands                    — on CONTROL MACHINE
9. [stop_after_post]                — optional auto-stop
```

### Trust model

`pre_exec`, `post_exec`, and `post_commands` execute shell commands derived
from the recipe. A recipe is **trusted** (hooks run without prompting) when
any of these hold:

- the user passed `--trust` on the CLI;
- the recipe was loaded from a **local path** (no `source_registry`) and was
  not fetched from a URL;
- the recipe came from a registry whose `trusted` flag is true in the user's
  local `registries.yaml`. Every registry shipped as a built-in default is
  first-party and ships trusted; a registry added with
  `sparkrun registry add <url>` is untrusted until the user opts in with
  `--trust` or `sparkrun registry trust <name>`.

Recipes fetched from a **URL** — including `@spark-arena/<uuid>` shortcuts —
are never auto-trusted, regardless of the above.

Otherwise the user is prompted before each hook surface runs. Trust also gates
`executor` selection and the `executor_config` privilege keys; see
[`docs/SECURITY.md`](docs/SECURITY.md) for the full model.

### pre_exec

Runs inside **every container** before the serve command. Sequential, fail-fast.

```yaml
pre_exec:
  # Shell command: docker exec <container> bash -c '<cmd>'
  - "pip install flash-attn --no-build-isolation"
  - "sed -i 's/old/new/' /workspace/config.json"

  # File injection: docker cp from control machine into container
  - copy: /local/path/to/mods
    dest: /workspace/mods          # default: /workspace/mods/<basename>

  # File injection from a remote host (delegated)
  - copy: /path/on/remote/host
    dest: /workspace/patches
    source_host: 10.0.0.5          # rsync from source_host → target, then docker cp

  # Shell command with its own time limit (seconds)
  - command: "python3 /workspace/fetch_tables.py"
    timeout: 7200
```

`{key}` placeholders in string commands are resolved from the config chain.

#### Hook timeouts

Every hook command (`pre_exec`, `post_exec`, `post_commands`) runs with a wall-clock limit.
The default is one hour, set by `hooks.timeout_s` in `~/.config/sparkrun/config.yaml`:

```yaml
hooks:
  timeout_s: 3600
```

A command that needs longer can set its own limit by using the mapping form
`{command: ..., timeout: <seconds>}`, which works in all three hook lists. A plain string
is the same as `{command: ...}`. A timeout must be a positive number, or `0` for no
timeout at all:

```yaml
post_commands:
  - command: "./scripts/watch_and_report.sh {base_url}"
    timeout: 0        # runs until it exits; sparkrun waits for it
```

`0` only works on an individual entry. `hooks.timeout_s` has no unbounded setting (`0`
or a negative value falls back to the default), because a default applies to every hook,
and a hung hook would hold the launch, or a systemd unit's start, forever. An
unbounded entry gets no watchdog, so Ctrl-C on the control machine stops sparkrun
waiting but does not stop a `pre_exec` / `post_exec` command inside the container.

When the limit is reached, sparkrun terminates the hook's whole process tree inside the
container (TERM, then KILL after a grace period of up to 10s) and fails the launch with
`pre_exec[N] timed out after …`. `post_commands` get the same treatment on the control
machine. A hook that finishes in time keeps anything it deliberately started in the
background.

A malformed entry, such as an unknown key (`timeout_s:`), a non-numeric timeout, or a
`copy` entry outside `pre_exec`, is an `invalid-hook-entry` error in
`sparkrun recipe validate`, and the launch refuses it before any hook runs.

### post_exec

Runs inside the **head container only**, after the server passes health checks (`/v1/models` returns 200). Sequential,
fail-fast.

```yaml
post_exec:
  - "curl -s http://localhost:{port}/v1/models | python3 -m json.tool"
  - "echo 'Server ready: {model}'"
  - command: "python3 /workspace/warm_cache.py"
    timeout: 1800
```

### post_commands

Runs on the **control machine** (where sparkrun runs) in a shell, in its own process group. Sequential, fail-fast.
Entries take the same `{command, timeout}` form as `pre_exec`.

```yaml
post_commands:
  - "curl -s http://{head_ip}:{port}/v1/models"
  - "python3 scripts/warmup.py --url {base_url}"
```

### stop_after_post

Stop the workload after post hooks complete. Useful for batch/one-shot workflows:

```yaml
post_commands:
  - "python3 benchmark.py --url {base_url} --output results.json"
stop_after_post: true
```

### Hook Template Variables

| Variable            | Available In                             | Source                                |
|---------------------|------------------------------------------|---------------------------------------|
| All `defaults` keys | `pre_exec`, `post_exec`, `post_commands` | Config chain                          |
| `{model}`           | All                                      | Recipe field                          |
| `{head_host}`       | `post_exec`, `post_commands`             | Detected at runtime                   |
| `{head_ip}`         | `post_exec`, `post_commands`             | Detected at runtime                   |
| `{port}`            | All                                      | Config chain                          |
| `{cluster_id}`      | `post_exec`, `post_commands`             | Generated                             |
| `{container_name}`  | `post_exec`, `post_commands`             | Generated                             |
| `{cache_dir}`       | `post_exec`, `post_commands`             | Resolved                              |
| `{base_url}`        | `post_exec`, `post_commands`             | Derived: `http://{head_ip}:{port}/v1` |

### Hook Environment Variables

Shell hooks and mod `run.sh` scripts receive the following exported variables.
They are scoped to each hook invocation and its child processes. These names
override conflicting inherited values during that invocation; other environment
variables retain their existing values. Unknown or inapplicable values are
empty strings, and boolean flags use `0`/`1`.

| Variable | Meaning |
|---|---|
| `SPARKRUN_HOOK` | `pre_exec`, `post_exec`, or `post_commands`. |
| `SPARKRUN_CLUSTER_ID` | Launch/workload identifier. |
| `SPARKRUN_RECIPE_NAME` | Qualified recipe name, or its bare name. |
| `SPARKRUN_RUNTIME` | Resolved runtime identifier. |
| `SPARKRUN_MODEL` | Effective model identifier. |
| `SPARKRUN_MODEL_REVISION` | Model revision, when specified. |
| `SPARKRUN_NUM_NODES` | Number of participating hosts in the full launch. |
| `SPARKRUN_NODE_RANK` | Zero-based index of this host in the final launch order. Empty in `post_commands`. |
| `SPARKRUN_NODE_HOST` | This workload's target host/SSH alias. Empty in `post_commands`. |
| `SPARKRUN_NODE_ROLE` | `solo`, `head`, `worker`, or `control`. |
| `SPARKRUN_IS_HEAD` | `1` for the head workload, including solo; `0` otherwise. |
| `SPARKRUN_HEAD_HOST` | First host in the final launch order. |
| `SPARKRUN_CONTAINER_NAME` | Target container name. Empty in `post_commands`. |
| `SPARKRUN_PORT` | Effective API serving port when known, not the distributed rendezvous port. |
| `SPARKRUN_HEAD_IP` | API address determined for post hooks. Empty in `pre_exec`. |
| `SPARKRUN_BASE_URL` | Same API base URL as `{base_url}` in post hooks. Empty in `pre_exec`. |
| `SPARKRUN_RUNTIME_CACHE_ENABLED` | `1` when the persistent compilation-cache mount is configured; otherwise `0`. Does not certify writability. |
| `SPARKRUN_RUNTIME_CACHE_DIR` | Compilation-cache root inside the workload, currently `/cache/runtime`. Empty in `post_commands` or when disabled. |
| `SPARKRUN_RUNTIME_CACHE_HOST_DIR` | Exact host directory backing that cache mount; head host's directory in `post_commands`. Empty when disabled. |
| `SPARKRUN_RUNTIME_CACHE_HOST` | Host owning that backing directory; head host in `post_commands`. Empty when disabled. |

**Node rank is a host index, not a GPU/process rank.** It follows the final
selected host order after scheduling. A host with multiple GPUs still has one
node rank; hybrid DP/TP runtimes can use a different replica-local rank for
serving. `post_exec` receives rank `0` and the full launch's node count.
`post_commands` has role `control` and no node rank, even when the control
machine is also the head host.

For example, run a setup action only on the second node:

```yaml
pre_exec:
  - |
    if [ "$SPARKRUN_NODE_RANK" = "1" ]; then
      /workspace/setup-second-node.sh
    fi
```

Mods inherit the same environment automatically. A worker-only mod can begin
with `if [ "$SPARKRUN_IS_HEAD" = "1" ]; then exit 0; fi`. Skips must exit
successfully: a standalone `test ... && action` may return a failing status
when its condition is false, which stops the launch.

The runtime cache variables identify the **same persistent compilation cache
used by this model launch**. Inside a hook or mod, use
`"$SPARKRUN_RUNTIME_CACHE_DIR/mods/my-mod"` for your own artifacts after checking
that `SPARKRUN_RUNTIME_CACHE_ENABLED` is `1`. The resolved host leaf respects
custom directories and model/image keying; it may intentionally be reused
across launches. This exposes existing storage and does not synchronize caches
between nodes.

Container hooks also inherit the actual compiler-specific environment,
including `VLLM_CACHE_ROOT`, `SGLANG_CACHE_DIR`, `SGLANG_JIT_CACHE_DIR`,
`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, and `XDG_CACHE_HOME` where supplied.
Recipe/CLI overrides of these variables remain effective, even when they point
outside the shared root. The host path is metadata inside a container. In
`post_commands`, use `SPARKRUN_RUNTIME_CACHE_HOST` when accessing its backing
directory remotely; it is not necessarily a directory on the control machine.
These paths are distinct from the Hugging Face `{cache_dir}` and the existing
`SPARKRUN_CACHE_DIR` configuration setting.

Ordinary `{key}` template substitutions still work. Shell references such as
`$SPARKRUN_NODE_RANK` and `${SPARKRUN_NODE_RANK:-unknown}` are evaluated inside
the hook. YAML `copy`/`dest` entries retain their existing template behavior;
they do not expand shell environment variables. Mods are still copied to every
target before their scripts decide whether to act.

An `export` in a hook does not persist into later hook entries or the serving
process. The metadata above is supplied afresh for each invocation. Container
hooks currently use Docker; this feature does not add hook/mod support to
other executors.

---

## Builders

Builders prepare the container image **before** distribution. Most recipes don't need one — sparkrun pulls images
automatically.

| Builder       | Description                                                       |
|---------------|-------------------------------------------------------------------|
| `docker-pull` | Default fallback. Relies on distribution phase for pulling        |
| `eugr`        | Builds eugr-style containers with `build_args` and `mods` patches |

```yaml
builder: eugr
builder_config:
  repo_url: https://github.com/eugr/spark-vllm-docker.git
  branch: main
  rebuild: true   # force a fresh image (see below)
```

`builder_config` is passed directly to the builder plugin's `prepare_image()`. Most contents are
builder-specific, with one standard cross-builder key:

- **`rebuild`** (bool) — request the freshest possible image. It is a no-op for `docker-pull` (the
  distribution phase already handles pulling). For `eugr` it forces a from-scratch rebuild of
  locally-built images (bypassing the build cache) and a fresh `docker pull` of pullable registry
  images. It behaves identically across `local`, `push`, and `delegated` transfer modes.

The `rebuild` key can also be set per-invocation with `sparkrun run --rebuild <recipe>`
(or `--no-rebuild` to force it off); the CLI flag overrides the recipe's `builder_config.rebuild`.

#### eugr is pull-first

Mirroring upstream `build-and-copy.sh`, the eugr builder **pulls a prebuilt image by default and only
builds from wheels when `build_args` request it**. A build is requested when `build_args` contains
`--use-wheels` **or any custom build flag** (`--rebuild-vllm`, `--rebuild-flashinfer`, `--vllm-ref`,
`--exp-mxfp4`, `--force-download`, `--apply-vllm-pr`, …) — exactly the flags that set the script's
`CUSTOM_BUILD_REQUESTED`. `build_args` that are empty or contain only the deprecated `--tf5` no-op do
**not** trigger a build.

**Pull path (default):**

- The eugr nightly `:latest` sentinels — `ghcr.io/spark-arena/dgx-vllm-eugr-nightly(-tf5):latest` and the
  Docker Hub `eugr/spark-vllm:latest` (short or `docker.io/`-qualified) — resolve to sparkrun's
  authoritative `ghcr.io/spark-arena/dgx-vllm-eugr-nightly:latest` and are pulled.
- Any other non-pullable eugr image (e.g. a v1 `container: vllm-node`) is reused if already present,
  otherwise substituted with our nightly and pulled — eugr no longer builds it implicitly.
- `--rebuild` force-pulls a fresh copy.
- `--exp-b12x` (alias `--experimental-b12x`) selects the b12x preset. Like upstream — where it swaps
  the vLLM fork/ref and Torch family and points `PREBUILT_RUNNER_IMAGE` at `eugr/spark-vllm-b12x`
  *without* setting `CUSTOM_BUILD_REQUESTED` — it does not trigger a build on its own: the sentinel
  resolves to `ghcr.io/spark-arena/dgx-vllm-eugr-nightly-b12x:latest` and is pulled. Naming a b12x
  prebuilt image (ours, or `eugr/spark-vllm-b12x:latest`) selects the variant the same way.

**Build path (`--use-wheels` or a custom build flag):**

- The nightly sentinels build locally as `sparkrun-eugr-vllm` (or `sparkrun-eugr-vllm-b12x` when
  `--exp-b12x` is present, mirroring upstream's `vllm-node-b12x` default tag, so a b12x source build
  can't overwrite the standard nightly); other images build under their own name.
- `build_args` are forwarded verbatim to `build-and-copy.sh` (so `--use-wheels`, `--vllm-ref`,
  `--exp-b12x`, etc. take effect). The build cache is honored for the standard `--use-wheels` build;
  `--rebuild` forces a from-scratch rebuild.
- Flag incompatibilities are the script's to enforce — e.g. `--exp-b12x --use-wheels` is rejected
  upstream (b12x vLLM wheels aren't published) and surfaces as a build failure rather than being
  second-guessed here.

Set `defaults.builders.eugr.use_sentinel_image: false` in `~/.config/sparkrun/config.yaml` to opt out of
pull-first entirely: images are used verbatim and a missing one is built via `build-and-copy.sh`.

### eugr Builder (v1 Compatibility, Legacy)

A v1 recipe (or any vLLM recipe carrying `build_args`) gets `builder: eugr` inferred when `builder:` is not declared;
the runtime resolves independently, per Runtime Resolution above:

```yaml
recipe_version: "1"
model: Qwen/Qwen3.5-0.8B
runtime: vllm
container: vllm-node-tf5

build_args:
  - "--tf5"

mods:
  - mods/fix-qwen3.5-chat-template

defaults:
  port: 52001
  tensor_parallel: 1
  gpu_memory_utilization: 0.175
```

The eugr builder clones the repo, runs docker build with build_args, appends mods to pre-exec lifecycle hooks, and
returns the built image name.

---

## GGUF Recipes (llama.cpp)

```yaml
model: Qwen/Qwen3-1.7B-GGUF:Q8_0
runtime: llama-cpp
max_nodes: 1
container: scitrera/dgx-spark-llama-cpp:b8076-cu131

defaults:
  port: 8000
  host: 0.0.0.0
  n_gpu_layers: 99
  ctx_size: 8192

command: |
  llama-server \
      -hf {model} \
      --host {host} --port {port} \
      --n-gpu-layers {n_gpu_layers} \
      --ctx-size {ctx_size} \
      --flash-attn on --jinja --no-webui
```

- Colon syntax (`repo:quant`) downloads only matching quant files
- `max_model_len` is auto-mapped to `ctx_size` for cross-runtime CLI compatibility
- `tensor_parallel` → `--split-mode row`, `pipeline_parallel` → `--split-mode layer` (mutually exclusive)
- Pre-synced GGUF: `-hf` auto-rewritten to `-m` with container cache path

### Vision GGUF models (multimodal projector)

Vision GGUF models ship a companion **multimodal projector** (`mmproj-*.gguf`) alongside the quantized weights. sparkrun
downloads it automatically (no extra config) and resolves its container path. There is no need to hardcode a snapshot
path.

```yaml
model: unsloth/Qwen3-VL-8B-Instruct-GGUF:Q4_K_M
runtime: llama-cpp
max_nodes: 1
container: ghcr.io/spark-arena/dgx-llama-cpp:latest

# Optional projector selector (swept into runtime_config). Defaults to `auto`,
# which prefers F16 → BF16 → F32 → F8. Pin a precision with e.g. `F32`, give a
# filename, or set `false` to disable auto-injection.
mmproj: auto

defaults:
  port: 8001
  host: 0.0.0.0
  alias: qwen3-vl-8b
  n_gpu_layers: 99
  ctx_size: 8192
  flash_attn: on            # valued in modern llama.cpp (on/off/auto)
  jinja: true
  top_p: 0.8
  top_k: 20
  temperature: 0.7          # → --temp
  min_p: 0.0
  presence_penalty: 1.5
  webui: false              # inverted → --no-webui
  mmap: false               # inverted → --no-mmap
```

- The example above is **command-less**: with the projector and sampling options in `defaults`, sparkrun builds the full
  `llama-server` command and auto-injects `--mmproj <resolved path>`.
- To place the projector explicitly in a `command:` template, use `{mmproj}` (e.g. `--mmproj {mmproj}`); auto-injection
  is skipped whenever the rendered command already contains `--mmproj`.
- `flash_attn` accepts `on`/`off`/`auto` (booleans map to `on`/`off`); `webui`/`mmap` are inverted toggles that emit
  `--no-webui`/`--no-mmap` only when set false.
- **GB10 default:** on DGX Spark (GB10), llama.cpp defaults to `mmap: false` (i.e. `--no-mmap`) because memory-mapped
  GGUF loading performs poorly on its unified memory. This platform default applies only when the recipe is silent on
  `mmap`; set `mmap: true` in `defaults` to opt back in.

---

## Recipe Discovery

Search order:

1. **`@registry/recipe-name`** — scoped lookup in specific registry
2. **URL** — HTTP/HTTPS fetched and cached
3. **File path** — exact or with `.yaml`/`.yml` extension
4. **CWD scan** — `.yaml`/`.yml` files that are valid recipes (must have `model`, `container`, resolvable `runtime`)
5. **Registry search** — flat + recursive lookup, applied **independently per registry**

Each enabled registry is searched on its own terms: a flat `<recipe-dir>/<name>.yaml` wins within that
registry, and only if that registry has no flat match is its recipe dir scanned recursively. A flat hit in
one registry never suppresses the recursive scan of another — so a recipe that lives only in a
subdirectory stays reachable even when a different registry has a flat file with the same stem.

Because the scan is recursive, a bare stem is not always unique *within* one registry —
`a/foo.yaml` and `b/foo.yaml` are two different recipes. Any name matching more than one recipe raises an
error rather than guessing, listing path-qualified names you can use verbatim:

```
Recipe 'foo' is ambiguous — 2 matches in registry 'official' (@official/a/foo, @official/b/foo).
Use the full name to specify.
```

`@registry/name` disambiguates across registries, and `@registry/subdir/name` disambiguates within one
(the scope is split on the first `/`, so everything after it is a path under the registry's recipe dir).
When stdin is a TTY the CLI offers these as a numbered prompt instead of erroring.

---

## Complete Example

```yaml
recipe_version: "2"
model: Qwen/Qwen3-8B
runtime: vllm
container: scitrera/dgx-spark-vllm:latest
min_nodes: 1
max_nodes: 4

metadata:
  description: "Qwen3 8B — general purpose"
  maintainer: you
  model_dtype: bfloat16

defaults:
  port: 8000
  host: 0.0.0.0
  tensor_parallel: 2
  gpu_memory_utilization: 0.9
  max_model_len: 32768
  served_model_name: qwen3-8b
  trust_remote_code: true
  enable_prefix_caching: true

env:
  NCCL_CUMEM_ENABLE: "0"

executor_config:
  restart_policy: unless-stopped

pre_exec:
  - "pip install flash-attn==2.7.3 --no-build-isolation"

command: |
  vllm serve \
      {model} \
      --served-model-name {served_model_name} \
      --port {port} --host {host} \
      -tp {tensor_parallel} \
      --gpu-memory-utilization {gpu_memory_utilization} \
      --max-model-len {max_model_len} \
      --trust-remote-code \
      --enable-prefix-caching

post_commands:
  - "curl -s http://{head_ip}:{port}/v1/models | python3 -m json.tool"
```
