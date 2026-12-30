# Infernix Runtime

The `infernix` runtime launches `infernix-serve` containers for both upstream Infernix and compatible forks (such as [GameAsset-Infer](https://github.com/studie-tech/GameAsset-Infer)).

## Capabilities

- **Serving APIs**: OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), Anthropic Messages (`/v1/messages`), `/health`, and Prometheus `/metrics`.
- **Parallelism**: Infernix runs one GPU per process. Use solo mode (`data_parallel: 1`) for single-host serving, or `data_parallel: N` (`--dp N`) to launch `N` independent replicas across hosts (no collective rendezvous needed; place behind `sparkrun proxy` or an HTTP router). Multi-GPU `tensor_parallel` / `pipeline_parallel` / `expert_parallel` / `context_parallel > 1` are rejected at validation time.
- **Container images**: On DGX Spark (GB10 `sm_121a`), `sparkrun` defaults to `ghcr.io/studie-tech/gameasset-infer:latest`. Set `container:` explicitly in your recipe to use an upstream Infernix build or another tag/architecture.
- **Feature flag**: Gated by `runtime.infernix` (enabled by default).

## Model & Companion Artifact Resolution

`infernix-serve` takes a positional `<model.infernix>` file path plus optional `--ngram-volume` and `--draft-model` files.

- **Direct file paths**: If `model:` points directly to a `.infernix` file (e.g. `/models/model.infernix`), `infernix-serve` is invoked directly with no wrapper.
- **Hugging Face repos**: If `model:` is a Hugging Face repo ID (e.g. `eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix`), `sparkrun` stages the snapshot into the mounted HF cache and resolves the `.infernix` file at launch:
  - When `model_file:` is omitted, the largest `.infernix` file in the snapshot is selected automatically; set `model_file:` to pin a specific artifact.
  - `--model-id` defaults to the recipe's model name when `served_model_name` / `model_id` is unset so readiness probes, proxies, and benchmarks match the served model ID.
  - A sibling `*.infernix.ngram` file is picked up automatically unless `ngram_volume: false` (or an explicit path is set).
  - If `draft_model:` is a Hugging Face repo ID (e.g. a DFlash2 drafter), `prepare()` pre-syncs it alongside the primary model and resolves its `.infernix` file into `--draft-model`.

## Example Recipe (Solo, Hugging Face Repo + DFlash2)

```yaml
recipe_version: "2"
model: eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix
runtime: infernix
container: ghcr.io/studie-tech/gameasset-infer:latest
defaults:
  port: 8000
  max_model_len: 262144
  kv_capacity: 1572864
  kv_dtype: fp8
  max_concurrency: 10
  prefill_chunk: 4096
  host_context_mib: 16384
  expert_a4_activations: true
  fast_path:
    - screened-lm-head
    - hc-i8-residual
    - qsa-blk8-pool
    - fp16-gdn-state
  spec: dflash2
  draft_model: eugene-kamenev/Qwen4-35B-A3B-Dflash2-IncoAI-Infernix
  draft_tokens: auto
  ngram_residency: ram
  ngram_draft_tokens: 63
  ngram_min_match: 8
```

## Example Recipe (Multi-Node Replicas)

Set `data_parallel` (or pass `--dp 2`) to launch one independent `infernix-serve` replica per host:

```yaml
recipe_version: "2"
model: eugene-kamenev/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix
runtime: infernix
container: ghcr.io/studie-tech/gameasset-infer:latest
defaults:
  port: 8000
  data_parallel: 2
  max_model_len: 262144
  kv_dtype: fp8
  expert_a4_activations: true
```
