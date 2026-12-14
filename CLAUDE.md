# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**sparkrun** is a CLI tool for launching, managing, and stopping Docker-based LLM inference workloads on NVIDIA DGX
Spark systems. It orchestrates containers over SSH — no Slurm or Kubernetes required. The control machine doesn't need
to be a cluster member; it coordinates DGX Sparks remotely.

Each DGX Spark has one GPU with 128 GB unified memory, so tensor parallelism maps directly to node count (`--tp 2` = 2
hosts).

## Common Commands

```bash
# Install in development mode (editable)
uv sync

# Run full test suite
.venv/bin/python -m pytest tests/ -v

# Run a single test file
.venv/bin/python -m pytest tests/test_recipe.py -v

# Run a specific test
.venv/bin/python -m pytest tests/test_cli.py::test_run_command_basic -v

# Run with coverage
.venv/bin/python -m pytest tests/ --cov=sparkrun --cov-report=term-missing

# Lint (ruff, line-length 140, target py312)
ruff check src/ tests/
ruff format src/ tests/

# Run the CLI directly during development
.venv/bin/sparkrun --help
.venv/bin/sparkrun run --dry-run qwen3-1.7b-vllm

# Sync versions across packages (pyproject.toml + the three assistant plugins)
python scripts/update-versions.py
python scripts/update-versions.py --check   # CI-friendly verify
```

Versions are tracked in `versions.yaml` at the repo root and synced to all package files via
`scripts/update-versions.py`.

## Architecture

### Source Layout

```
src/sparkrun/
├── cli/                # Click CLI package (see CLI Architecture below)
├── core/               # Core data models, bootstrap, and business logic (see below)
├── runtimes/           # Runtime plugins (see below)
├── orchestration/      # SSH, Docker, InfiniBand, executors, collectives (see below)
├── transports/         # Cluster connectivity seam — how hosts are reached/prepared (ssh default + thunder)
├── platforms/          # HardwarePlatformPlugin registry (DGX Spark + generic NVIDIA today)
├── models/             # HuggingFace model download, distribution, and VRAM estimation
├── containers/         # Container image distribution (docker save/load over SSH)
├── tuning/             # Triton fused MoE kernel tuning for SGLang and vLLM
├── builders/           # Image + environment builder plugins (docker-pull, eugr, uv-venv)
├── diagnostics/        # Host and run diagnostic collection (NDJSON output)
├── plugins/            # In-tree cross-cutting integrations (see docs/PLUGINS.md)
├── proxy/              # Pluggable inference gateways and shared process supervision
├── benchmarking/       # Benchmark framework plugins and result export (llama-benchy)
├── utils/              # Shared helpers (coerce_value, suppress_noisy_loggers, etc.)
└── scripts/            # Embedded bash scripts (IB detection, container launch, etc.)
```

### Core Data Models (`core/`)

Core domain logic extracted from the top-level package. All imports use `sparkrun.core.*` (e.g.,
`from sparkrun.core.config import SparkrunConfig`).

| Module                  | Purpose                                                                              |
|-------------------------|--------------------------------------------------------------------------------------|
| `bootstrap.py`          | SAF plugin initialization, runtime / benchmarking / builder / executor discovery     |
| `config.py`             | `SparkrunConfig` — reads `~/.config/sparkrun/config.yaml`, cache dir resolution      |
| `registry.py`           | `RegistryManager` — git-based recipe registry system (see Registry System below)     |
| `recipe.py`             | `Recipe` loading, validation, v1→v2 migration, config chain via SAF Variables         |
| `cluster_manager.py`    | `ClusterManager` — named cluster CRUD (YAML files in `~/.config/sparkrun/clusters/`) |
| `hosts.py`              | Host resolution priority chain (CLI → file → cluster → default)                      |
| `pending_ops.py`        | PID-based lock files for in-progress operations                                      |
| `benchmark_profiles.py` | Benchmark profile discovery, resolution, and rendering across registries             |
| `hardware.py`           | `AcceleratorSpec` / `HostHardware` / `default_dgx_spark_hardware()`                  |
| `hardware_probe.py`     | `probe_host` / `probe_hosts` — combined accelerator + InfiniBand SSH probe           |
| `fingerprint.py`        | Thin shim — accelerator-only parsing on top of the combined probe                    |
| `backend_select.py`     | `select_backends(HostHardware) -> BackendBundle`, `NoMatchingBackendError`           |
| `placement.py`          | `compute_placement()` — rank → (host, local-GPU) honoring `RecipeLayout`             |
| `layout.py`             | `RecipeLayout` / `Placement` dataclasses parsed from recipe `layout:` block          |
| `images.py`             | `ImagePlan` / `resolve_image_plan()` — per-machine `containers:` resolution           |
| `image_preparation.py`  | `prepare_images()` / `stage_prepared_images()` — builder + image plan as one step     |
| `recipe_items.py`       | `register_recipe_item()` — plugin-owned top-level recipe keys                        |
| `execution.py`          | `RecipeExecutionStrategy`, `PreparationStep` DAG, `LaunchAssetPolicy`                |
| `launcher.py`           | `launch_inference()`, `resolve_per_host_backends()`, `resolve_recipe_trust()`        |
| `validation.py`         | `RecipeIssue`, `validate_recipe()`, `validate_for_launch()` (see Recipe Validation)  |
| `tooling.py`            | Pinned third-party tooling installed onto hosts (`UV_VERSION` / `UV_INSTALL_URL`)    |

**Third-party tooling is version-pinned centrally** (`core/tooling.py`). sparkrun fetches `uv` from the internet and
runs it on *cluster hosts* from two places — the model ensure scripts (when a host has no HuggingFace client) and the
`uv-venv` builder — and both used the **unversioned** `https://astral.sh/uv/install.sh`, i.e. whatever Astral published
that morning, fanned out across every node with no record of what landed. It is a *pin, not a floor* (a host that
already has any `uv` keeps it; this governs only what sparkrun **installs**) and deliberately **not user-configurable**
— a supply-chain pin is not a preference. Version-only for now; `UV_INSTALL_SHA256` is the marked slot for a digest.
When neither acquisition route works the scripts **fail with guidance** naming a way out (install a client, switch to a
control-machine `transfer_mode`, or pre-place the weights) rather than the old bare "failed to install uv" — on an
air-gapped host that is a fact about the host, not a defect in the recipe. `tests/test_tooling_pin.py` asserts the
unversioned URL appears in no rendered script, which is where the whole value of centralizing it lives.

### CLI Architecture (`cli/`)

The CLI was split from a single `cli.py` into a package for maintainability. The `__init__.py` defines the top-level
`main` Click group, registers all subcommands, and provides top-level aliases (`list`, `show`, `search`, `status`).

| Module            | Purpose                                                                                                                                                                                                                                                           |
|-------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `__init__.py`     | `main` Click group, command registration, top-level aliases                                                                                                                                                                                                       |
| `_common.py`      | Shared infrastructure: logging setup, Click parameter types (`RECIPE_NAME`, `REGISTRY_NAME`, `RUNTIME_NAME`, `CLUSTER_NAME`, `PROFILE_NAME`), decorators (`host_options`, `dry_run_option`), and reusable helpers (host resolution, recipe loading, VRAM display) |
| `_run.py`         | `run` command — launch inference workloads                                                                                                                                                                                                                        |
| `_stop_logs.py`   | `stop` and `logs` commands — stop workloads and stream container logs                                                                                                                                                                                             |
| `_setup.py`       | `setup` command group — shell completion, SSH mesh, model/container sync, permissions, cache, networking, GPU clock throttling                                                                                                                                                          |
| `_cluster.py`     | `cluster` command group — create/list/show/delete/update saved cluster definitions, cluster status                                                                                                                                                                |
| `_recipe.py`      | `recipe` command group — list/show/search recipes across registries                                                                                                                                                                                               |
| `_registry.py`    | `registry` command group — add/remove/enable/disable/update registries, list/show benchmark profiles                                                                                                                                                              |
| `_benchmark.py`   | `benchmark` command group — run benchmark profiles against inference workloads                                                                                                                                                                                    |
| `_tune.py`        | `tune` command group — run Triton fused MoE kernel tuning (SGLang and vLLM)                                                                                                                                                                                       |
| `_wizard.py`      | `setup wizard` command — guided cluster setup                                                                                                                                                                                                                     |
| `_export.py`      | `export` group; `export systemd` renders `api.systemd_export` → `orchestration/systemd_service.py` (the `proxy systemd` layering). The unit runs `run --cluster <slug>-systemd`, so export bakes the source cluster's whole definition and candidate hosts, never a placement (decide once); a job target keeps the job's hosts; `env_file` is control-side, so env is resolved at export. The baked recipe is a *local* (auto-trusted) file on the head, so an untrusted recipe's hooks / isolation overrides need `--trust` at export; `--pin` pins against **every** candidate host (`api._pin.PinScope`), never a placement |
| `_check.py`       | `setup check` command — non-destructive readiness probe of a cluster's hosts against the wizard's setup steps (ordered `SETUP_CHECKS` registry; seed of a future per-platform step system with paired check/apply stages)                                          |
| `_proxy.py`       | `proxy` command group — thin renderer over `api.proxy` (see Inference Gateway below)                                                                                                                                                                              |
| `_proxy_systemd.py` | `proxy systemd` group: install/status/uninstall the proxy's systemd unit (see Inference Gateway below)                                                                                                                                                               |
| `_monitor_tui.py` | Textual TUI for `cluster monitor` (detail panel with node meters, selectable workloads, in-panel log streaming, and dump modal)                                                                                                                                   |
| `_monitor_logs.py`| Pure log-view models, Line API `LogView`, `LogPane`, `WorkloadList` and `DumpLogScreen` for monitor TUI                                                                                                                                                           |
| `_monitor_colorize.py` | Log colorizers: `LogColorizer` base class with one child per runtime, a shared rule vocabulary (levels, severities, phases, status codes, numbers and rates, ids, ranks), the runtime-name map with content-sniffing fallback, and `unclaimed_ranges` for the dim baseline. No `rich` and no `textual` import                                                                                        |
| `ext.py`          | Plugin CLI-command extension point — `register_cli_command(cmd, parent=…)` + `PluggableGroup` (see below)                                                                                                                                                          |

**Plugin CLI commands** (`cli/ext.py`): external plugins add Click commands via
`register_cli_command(command, parent=(...))` (`parent=()` → top-level;
`parent=("cluster","import")` → nested). The top-level `main` is a
`PluggableGroup`: on first command resolution it runs `ensure_cli_extensions`
(→ `init_sparkrun`, which imports plugins so they register, → attach), so plugin
commands appear in `--help` and dispatch like built-ins even though the command
tree is built at import time (before plugins load). Attachment is idempotent and
never clobbers a built-in; command↔plugin mapping is intentionally free-form
(not tied to the transport/executor abstractions). Per-command gating is the
command's own concern.

### Plugin System (SAF)

sparkrun uses [scitrera-app-framework](https://github.com/scitrera/python-app-framework) (SAF) for plugin discovery and
lifecycle. Six extension points are registered:

| Extension point        | Constant       | Module scanned                       | Base class              |
|------------------------|----------------|--------------------------------------|-------------------------|
| `sparkrun.runtime`     | `EXT_RUNTIME`  | `sparkrun.runtimes`                  | `RuntimePlugin`         |
| `sparkrun.builder`     | `EXT_BUILDER`  | `sparkrun.builders`                  | `BuilderPlugin`         |
| `sparkrun.benchmarking`| `EXT_BENCHMARKING` | `sparkrun.benchmarking`          | `BenchmarkingPlugin`    |
| `sparkrun.executor`    | `EXT_EXECUTOR` | `sparkrun.orchestration.executors`   | `Executor`              |
| `sparkrun.scheduler`   | (scheduler)    | `sparkrun.schedulers`                | `Scheduler`             |
| `sparkrun.transport`   | `EXT_TRANSPORT`| `sparkrun.transports`                | `Transport`             |

Application startup uses `sparkrun.application.initialize()` (API) or `run_cli()`
(CLI). Both select an application profile before initialization. See
`docs/APPLICATION_PROFILES.md` and the supported import map in
`docs/DISTRIBUTION_API_MIGRATION.md`. Installed plugin packages use only
`[project.entry-points."sparkrun.plugins"]`; the names above are SAF extension
IDs, not per-kind Python package entry-point groups.

Core bootstrap flow: `core.bootstrap.init_sparkrun()` → SAF `init_framework_desktop()` →
`find_types_in_modules(...)` over each scanned module above → `register_plugin()` for each discovered plugin (schedulers
and transports skip base classes with a blank `scheduler_name` / `transport_name`). Finally
`load_external_plugins(v)` loads any out-of-tree plugins (see External Plugins below).

The `EXT_PLATFORM` constant is defined in `platforms/base.py` for future SAF
entry-point discovery; today `platforms/__init__.py` keeps an ordered
in-process registry that callers iterate via `resolve_platform()`. Platforms
stay in-process (not SAF-scanned) because their resolution is **order-sensitive**
(most-specific `matches()` first) — transports, which select by exact name, moved
onto SAF; platforms did not.

**Platform default tiers.** A platform publishes hardware-conditional defaults
through six hooks, each folded in at a different layer so anything the user
wrote always wins:

| Hook                                   | Scope                        | Folded in by                                              |
|----------------------------------------|------------------------------|-----------------------------------------------------------|
| `default_image(runtime)`               | container image              | `RuntimePlugin.default_image_for()`, per host via `images.resolve_runtime_image_plan` |
| `default_runtime_flags(runtime, accel)`| recipe `defaults` (serve flags) | `launcher.resolve_platform_runtime_flags` (keys absent from the config chain only) |
| `default_env(runtime, accel, family=)` | container env                | `launcher.resolve_platform_env_by_host` (per host); below cluster/recipe env in `compose_launch_env` |
| `default_executor_config(executor)`    | `ExecutorConfig`             | `executor.resolve_executor(host_hardware=…)`, layer 9, one executor per host |
| `default_max_gpu_memory_utilization`   | usable-memory cap            | `core.limits`                                              |
| `default_compute_capability(accel)`    | compute capability / `arch`  | `platforms.resolve_compute_capability`                     |

Each is resolved over the hardware the launch was **placed on**, through
`platforms.accelerator_defaults` (which merges the defaults of every assigned
device and raises on a conflict an explicit setting does not resolve). Image,
env and executor are per host; serve flags are one command, so
`resolve_platform_runtime_flags` requires every host to agree and raises
otherwise ("set it explicitly or change placement").
`default_env` receives the runtime *family* (`get_family()`, e.g. `"vllm"` for
vllm-ray / vllm-distributed / eugr-vllm) alongside the exact name, so a platform
can target a family without enumerating variants; exact name wins over family.
Today DGX Spark uses this for `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
and `CUTE_DSL_ARCH=sm_121a` on vllm/sglang and `gpu_access_mode: gpus` (classic `--gpus` rather than CDI,
whose `/etc/cdi/nvidia.yaml` goes stale across driver upgrades). Through
`default_runtime_flags` it also gives vLLM / SGLang `gpu_memory_utilization: 0.8`
when the recipe sets none: the engines' own defaults (0.92 in the B12X image) are
discrete-card numbers. It is a `setdefault`, never a clamp. A recipe value, even
one too high for GB10, is served as written, because recipe content is not
rewritten for the hardware. Don't confuse it with `default_max_gpu_memory_utilization`
(0.90), which is the scheduling and fit budget, not a serve flag.

**Container env is composed once** (`core/launch_env.compose_launch_env`), lowest
tier first: comm env → runtime-cache env → the runtime's common env → its
solo/cluster env → platform `default_env` → cluster env + recipe env → rendered
env templates → `get_extra_env()` (HF vars, last). Solo, cluster and
`api.materialize` all go through it, so a materialized unit's env equals what the
executor receives (`tests/test_launch_env.py`). The platform tier is lowest among
tiers a *user* writes, not below the runtime's own env; no keys overlap today.

**Compute capability is declared, not probed.** It is fixed per accelerator
model, so the platform recognizing the model is the authority (GB10 → `12.1`;
`nvidia-generic` keeps a table keyed by model-slug prefix). That keeps `arch`
known for assumed hardware, `--dry-run` and pre-placement. It is the reverse of
memory: a declaration **outranks** inventory, because a probed value that
disagrees means misdetection. The probe (`nvidia-smi --query-gpu=compute_cap`, a
*separate* query so drivers without the field keep name/memory detection)
fills in for undeclared models and feeds `compute_capability_warnings`, which
every `validate_host` reports. It is not in `compute_fingerprint_hash`, which
would otherwise re-key every host. **Hardware facts belong in these tiers, not in
recipes:** a recipe that restates `CUTE_DSL_ARCH` or an arch-specific env var is
a sign the platform is missing it.

**Memory is the opposite: measured, and the platform constant is the
fallback.** GB10's `nvidia-smi` reports `memory.total` as `[N/A]`, so every
GB10 used to resolve to `DGX_SPARK_MEMORY_GB` (121) — a 64 GB variant was
scheduled, fit-checked and matched by `memory_gb` overrides as a 128 GB part.
The probes now emit `HOST_MEM_TOTAL_KIB`, and `fingerprint._fill_unified_memory`
takes it as the capacity of a platform-declared `unified-memory` device that
reported none — only when it is the host's **sole** accelerator, since a shared
pool cannot be attributed to one of several. A 128 GB Spark measures 119.7 GiB
(not 121); the constant now applies only to assumed hardware or a probe without
`/proc/meminfo`. Detected GB10 host fingerprints changed once as a result
(`memory_gb` is in `compute_fingerprint_hash`; nothing compares them).

### In-Tree Plugins (`plugins/` + `core/in_tree_plugins.py`)

`sparkrun.plugins` is the **mate of the out-of-tree plugin system**: same
registration path (`registration.load_and_register_plugin` — SAF subclass
scan, then the `register(v)` hook), different source. A first-party integration
therefore has no capability an external one lacks.

It is for **cross-cutting integrations only** — things that span several
extension points and are only coherent as one removable unit: an integration
contributing a backend implementation, a hidden CLI command and the wire
protocol that backend calls back through, none of which is "a runtime" or "an
executor" on its own. Packages that map cleanly onto one extension point
(`runtimes`, `transports`, `executors`, `schedulers`, `builders`,
`benchmarking`) stay where they are with their own `find_types_in_modules` scan
in `core/bootstrap.py`.

**Whether a plugin loads is decided before its import**, so turning one off
costs nothing at all: no import, no commands, no registrations. One policy
covers bundled, directory, managed and installed plugins
(`core/plugin_policy.py:plugin_state`), first hit wins: `plugins.enabled.<id>`
in `config.yaml` (what `plugins enable` / `disable` write) → the legacy `integrations:`
mapping → the application profile's selected / required integrations → a
legacy whole-plugin feature flag (`LEGACY_PLUGIN_FLAGS`, or the plugin's
known-plugin entry when it declares no manifest) → the default
(on for in-tree and directory plugins, off for installed packages). Directory
and managed plugins additionally need `core.external_plugins`.

Loading and capability are separate. A plugin's capability flags (e.g.
`gateway.litellm`) come from its `SPARKRUN_PLUGIN_MANIFEST`, which
`plugin_manifest.read_declarations` reads as a literal **without importing the
module**; an enabled capability cannot load a disabled plugin.
`plugin_policy.KNOWN_PLUGINS` is the one table of first-party plugins
(normalized id → module, title, legacy flag, `bundled`, `requires_profile_api`);
`BUNDLED_PLUGIN_NAMES`, `IN_TREE_PLUGIN_FEATURES` and `LEGACY_PLUGIN_FLAGS`
derive from it. A module under `sparkrun.plugins` without an entry is skipped
loudly, since the silent version would put the symptom far from its cause.
Namespace membership is not ownership: only bundled plugins at their shipped
location load at the in-tree declaration tier (`in_tree_declaration_tier`); a
separately installed package in `sparkrun.plugins.<name>` (SparkRoute, ColdSnap)
is third-party code. A declared `application_profile_api` must equal the host's
and is checked for every source in `registration.load_and_register_plugin`; no
code names a plugin to decide this.

One consequence worth knowing: `PluggableGroup` attaches plugin commands once
per process, so the gate is effectively read once per CLI invocation (the test
suite resets `_cli_ext_loaded`).

**What a cross-cutting plugin gets.** `sparkrun.plugins` is the single documented
import surface for plugin authors (one sorted `__all__`, guarded by
`tests/test_plugin_import_surface.py`); every other module path is internal even
where it still imports. The two cross-cutting entry points are
`register_recipe_item` (own a top-level recipe key, optionally with an execution
strategy and preparation steps) and `register_cli_command`. Together with `Transport.open_host_session`,
`api.materialize` and `SparkrunConfig.plugin_settings`, those are the seams that
let an integration participate in a launch without forking it. See
`docs/PLUGINS.md` for the author-facing version, and the Plugin-Owned Recipe
Items / Recipe Execution Strategies / Launch Materialization sections below for
the rationale.

### Plugin Inventory (`core/plugin_inventory.py`)

`list_plugins()` is the console-free source behind `sparkrun plugins list`
(`setup plugins list` is a hidden alias)
— the inventory peer of the two loaders: they decide what to *load*, it reports
what exists. Scope is **plugin modules**, exactly the set
`in_tree_plugins` / `external_plugins` govern; a runtime or executor shipped in
core has no version distinct from sparkrun's and is already enumerated by
`list-runtimes` / `list-executors`.

Both halves enumerate through the loaders' own helpers
(`iter_in_tree_plugin_names`, `iter_plugin_module_names`) rather than a second
`iter_modules` call, for the reason `resolve_builder` and `_has_eugr_signal`
learned the hard way: a catalog that disagrees with the thing it describes is
read as an answer, and is worse than no catalog.

**Nothing here imports a plugin.** Enumeration is directory-level; a version is
read only off a module some loader already imported. So a gated-off plugin is
enumerated (you cannot decide whether to enable a gate without seeing what it
governs) while staying unimported — reported `unknown`, not resolved by
importing something the user switched off. The CLI shows disabled plugins only
with `--all` (and says how many it hid); `list_plugins()` itself never filters. Note this also means external
plugins are enumerated even when `core.external_plugins` is off; that flag
exists to avoid *importing* untrusted code, and reading directory entries for a
command the user explicitly typed costs nothing it protects.

Version resolution is `module.__version__` → (out-of-tree only) the installed
distribution providing that top-level module → `None`, meaning **unknown** and
rendered as such. Three rules are load-bearing:

- **The distribution fallback is out-of-tree only.** Every in-tree plugin's
  package maps to the `sparkrun` distribution, so applying it there reports
  sparkrun's version as the plugin's — wrong exactly where it matters, since
  `oci_relay` is vendored from its own repo at its own version. The honest
  answer is "the plugin did not say", the same `exists=None` / `CX7Persistence.UNKNOWN`
  rule.
- **`sys.modules` is not the record.** `load_plugin_module` — the one point
  both loaders pass through — records what it loaded, because an external
  plugin's top-level name may be importable for unrelated reasons and
  attributing a stranger's `__version__` to it is a wrong answer, not a missing
  one.
- **`enabled` and `loaded` stay separate**, and the difference is the whole
  diagnostic value: gate on but not loaded means the import raised. Collapsing
  them to on/off hides the case someone runs the command to find.

Visibility is `HIDE_ADVANCED_OPTIONS` (`SPARKRUN_ADVANCED`), the
`throttle-gpu-clock` / `uninstall` precedent — visibility only, since someone
debugging a plugin that will not load needs the command either way. Author-facing
contract: `docs/PLUGINS.md`.

**Layering trap.** `init_sparkrun` runs on the console-free `sparkrun.api` path,
and plugin scanning imports *every* submodule of a plugin package. So the CLI
registry lives in `core/cli_registry.py` (Click-free; `cli/ext.py` re-exports it
and owns attachment), and a plugin registers a **loader** that *builds* its
command with `import click` inside the function. Registering lazily is not
enough on its own. `test_api_sctx_threading.py::test_sctx_layer_does_not_import_click`
guards this.

**One registration rule.** Every in-process registry (recipe items and formats,
gateways, CLI commands, feature flags, default registries, run handlers,
benchmark integrations, workload lifecycles, platforms, KV strategies, daemon
ops) goes through `core.registration.claim_registration`: an equal
re-registration is a no-op and anything else, including the same owner revising
its definition, raises `PluginConflictError`, which is recorded at the raise site
and makes `require_integrations` refuse launches that need the plugin. Contested
plugin identities are skipped (and recorded) by every loader rather than failing
bootstrap; `plugin_policy.PluginSource` is the one spelling of a plugin's source.

### External Plugins (`core/external_plugins.py`)

Out-of-tree plugins (private executors, transports, runtimes, …) load from
directories listed under `plugins.paths` in `config.yaml`
(`SparkrunConfig.external_plugin_paths`). `load_external_plugins(v)`, called at
the end of `init_sparkrun`, prepends each dir to `sys.path`, imports every
top-level module/package in it, scans each for the six SAF plugin base types and
`register_plugin`s them, then calls an optional module-level `register(v)` hook —
the escape hatch for the still-in-process registries (`platforms`,
`collectives`), which register via `register_platform()` rather than SAF subclass
discovery. Loading is trusted by definition (the config + dirs are user-owned);
a broken plugin logs and is skipped, never breaking startup.

**Gated off by default** behind the `core.external_plugins` feature flag (off on
every channel). When the flag resolves off, the config-driven path returns
immediately **without reading `plugins.paths`** (let alone importing anything) —
the gate uses the same context-free `feature_gate_enabled` resolution as the
executor/transport gates, so no init cycle. Enable via `sparkrun setup features
enable core.external_plugins`. The flag gates only the auto-load (`paths=None`)
path; an explicit `paths=` argument (programmatic / a plugin's own tests)
bypasses it.

Test isolation uses a separate hard kill-switch, `SPARKRUN_NO_EXTERNAL_PLUGINS`
(set by `conftest.isolate_stateful`): the feature flag alone is insufficient
because pytest reads the developer's **real** `~/.config/sparkrun` (the SAF
stateful root isn't "ready" under pytest), so a developer who enabled the flag
would otherwise load their real plugins mid-suite. The kill-switch short-circuits
the auto-load path before the flag is even consulted.

### Runtime Architecture

All runtimes extend `RuntimePlugin` (in `runtimes/base.py`), which itself extends SAF's `Plugin` class. The base class
provides solo-mode orchestration; runtimes override `run()`/`stop()`/`follow_logs()` for multi-node support.

| Runtime              | File                           | Entry Point              | Clustering         | Strategy                                                                                    |
|----------------------|--------------------------------|--------------------------|--------------------|---------------------------------------------------------------------------------------------|
| **vllm-ray**         | `runtimes/vllm_ray.py`         | `VllmRayRuntime`         | Ray head/worker    | `"ray"` — starts Ray cluster, exec serve on head                                            |
| **vllm-distributed** | `runtimes/vllm_distributed.py` | `VllmDistributedRuntime` | Native distributed | `"native"` — each node runs serve independently (no Ray)                                    |
| **sglang**           | `runtimes/sglang.py`           | `SglangRuntime`          | Native distributed | `"native"` — each node runs serve with `--node-rank`                                        |
| **llama-cpp**        | `runtimes/llama_cpp.py`        | `LlamaCppRuntime`        | Experimental RPC   | `"native/rpc"` — workers run `rpc-server`, head connects via `--rpc`                        |
| **trtllm**           | `runtimes/trtllm.py`           | `TrtllmRuntime`          | MPI (native)       | `"native"` — sleep infinity containers + mpirun on head                                     |
| **eugr-vllm**        | `runtimes/eugr_vllm_ray.py`    | `EugrVllmRayRuntime`     | Ray (inherited)    | Extends VllmRayRuntime with eugr container builds and mods (v1 recipe support) (deprecated) |

Runtimes must implement `generate_command()` and `resolve_container()`. The `cluster_strategy()` return value determines
which orchestration path the base class uses.

**Node-command template** (`RuntimePlugin._make_node_command_args`): native
multi-node runtimes (`vllm-distributed`, `sglang`, `trtllm`) emit rank-specific
argv via this template rather than ad-hoc per-runtime construction. Subclasses
override the hook methods (`_node_rank_args`, `_master_args`, etc.) and inherit
the assembly.

**Data parallelism is not one thing** (`runtimes/sglang.py:_SglangTopology`).
sparkrun's `world_size = tp*pp*dp` says dp *replicates*, but each engine
spells that differently and some refuse it in the shape sparkrun asks for.
SGLang asserts both of these **before binding a port**, so getting it wrong
is an abort, not a degradation:

```python
assert (tp_size * pp_size) % nnodes == 0
assert not (dp_size > 1 and nnodes != 1 and not enable_dp_attention)
```

Which means `--nnodes`/`--node-rank` cannot be injected unconditionally, and
whether `--dp-size` is legal is a property of the **launch**, not of the
recipe — so it is emitted by the caller (`_append_dp_size`), never from the
flag map. Four regimes, and the boundary between them is `dp > 1 and not
dp_attention` (`_SglangTopology.independent_replicas`):

| Regime | World | Flags |
|---|---|---|
| `dp == 1` | one, spanning the cluster | `--nnodes N --node-rank r --dist-init-addr head` |
| DP attention | one, spanning the cluster | the above **plus** `--dp-size` |
| `dp > 1`, `tp*pp > 1` | one **per replica** | `--nnodes tp*pp`, intra-replica rank, rendezvous at *that replica's* head |
| `dp > 1`, `tp*pp == 1` | none | nothing — a standalone server |
| solo (`num_nodes == 1`), `dp > 1` | one | `--dp-size dp` (replicas share the launch) |

Three consequences that are each silently wrong if missed:

- **DP attention is not a multiplier.** There `dp` partitions the tensor world
  (`dp == tp`), so the job costs `tp*pp` GPUs, not `tp*pp*dp` — hence
  `SglangRuntime.world_size`. Without it a 2-node `tp 16 / dp 16` DeepSeek
  layout is scheduled at 256 ranks.
- **`_dp_attention_enabled` reads the `command:` template too.** A literal
  `--enable-dp-attention` is invisible to the config chain, and misreading a
  working MoE recipe as "independent replicas" would strip the rendezvous
  flags that make it work.
- **The global `node_rank` goes into `_make_node_command_args` paired with
  `replica_size=world_nodes`** — that pairing is what selects the world
  (`_resolve_master_addr` floor-divides them). Passing the intra-world rank
  collapses every replica onto `hosts[0]`; passing `replica_size=1` points
  each node at itself ("1/N clients joined").

**Independent replicas are N endpoints, not one.** `validate_recipe` warns
and points at `sglang_router` / `sparkrun proxy`; proxy discovery still
registers only the head (`proxy/discovery.py`), so the other replicas are
live but unrouted. See issue #284.

**Rendezvous gate** (`RuntimePlugin.native_rendezvous_port`): the native
cluster path starts the head, waits for its port, then starts the workers —
the wait exists so a worker cannot race the head's distributed store, and
`None` says this launch has no store. `None` deliberately does **not** mean
"wait on the serve port instead": a serve port opens only after weight load
and graph capture, which this gate's budget (60×2s) does not cover, and
endpoint readiness already has its own budgeted watcher
(`launcher.wait_for_endpoint_ready`). Reusing it here would time out a
healthy launch.

**Appended flags go through `RuntimePlugin.append_args`**, which strips a dangling
line continuation first (otherwise bash reads `\ --nnodes` as one argument).
Presence checks use `command_has_flag` (whole token, either `--flag value` or
`--flag=value`); `reconcile_flag_in_command(override=True)` handles both
spellings and substitutes with a function, never a regex replacement string.

**Core does not name runtimes.** Runtime-specific launch behavior is a hook on
`RuntimePlugin`: `presynced_gguf_overrides` (llama.cpp mmproj),
`supports_per_node_env` (trtllm refuses per-node env templates) and
`replica_service_domains` (vLLM service domains in `api.materialize`).

**Engine settings are the runtime's to read** (`RuntimePlugin.engine_setting`,
`declared_gpu_utilization`, `scheduler_gpu_fraction`, `declared_kv_cache_memory_bytes`).
A recipe consumes them through `Recipe.runtime_plugin()` rather than reading
`defaults` itself, because what the engine receives depends on the runtime: a
`command:` template is rendered verbatim with nothing appended, so there the
template's flag (literal, or placeholder resolved through the chain) is the value,
and a template without the flag leaves the engine's default whatever `-o` says.
Reading `defaults` first would under-claim exactly when a template hardcodes a
high fraction. `scheduler_gpu_fraction()` is the scheduler's `util_fraction` (default
`1.0`, exclusive; below 0.8 the occupancy schedulers share the GPU and reserve
fraction × capacity, #335); a runtime opts in with `gpu_utilization_key` and its
serve flag map. No placement puts two ranks of one request on a GPU, shared or
not: they form one NCCL world, which refuses two ranks on a device. The packers
skip a GPU once it holds one of the request's ranks (and do not report it as a
rejection: it is in use, not blocked); an explicit layout that repeats a GPU is
refused as `same_request`. Packing replicas onto one GPU would be a configuration
knob, not a runtime flag, if it is ever wanted. Literal flags in templates are read only through
`utils/command_flags.command_flag_value` (whole token, last occurrence wins as
in argparse).

**Executor resolution** (`RuntimePlugin._resolve_executor`): runtimes do not
construct executors directly. The base helper delegates to
`orchestration.executor:resolve_executor()` — a single layered chain (CLI →
recipe → `runtime.default_executor()` → per-executor adjustments →
`SparkrunConfig` → per-executor defaults → dataclass field defaults). The
previously-hardcoded `_KNOWN_EXECUTORS` set has been retired; selector
validation queries SAF via `get_extensions(EXT_EXECUTOR)`.

**Reaching into a running workload goes through its executor.** Recipe hooks
(`pre_exec` / `post_exec`), runtime fix-ups (vLLM-Ray's exclusion file) and the
failed-start serve-log dump build their command with `executor.for_host(host)`:
`exec_cmd(..., user="root")` for running something (docker `--user`; `local` runs
natively in the workload's prelude, k8s via `kubectl exec`) and `read_logs_cmd`
for reading the serve log. Before this, all three hard-coded `docker exec`, so a
`local` workload's hooks tried to enter a container that does not exist. Callers
pass the launch's bound executor (`runtime.executor`, only when it is a real
`Executor`; `launcher._bound_executor`); without one they keep the historical
docker command. Hook *copy* entries (and mods, which become them) are `docker cp`,
so `run_pre_exec` refuses them up front on a non-docker host rather than failing
halfway through the hooks. `exec_cmd` ships its command base64-piped into `bash`;
the hook deadline script was checked to behave identically that way (process-group
kill, TERM-ignorer, transparent exit, surviving daemon, stdin at EOF), and
`tests/_hook_scripts.hook_payload` unwraps it for assertions. Known gap for `local`: a native hook gets
the executor prelude and the hook env, not the launch env, and container paths in
the hook env (`SPARKRUN_RUNTIME_CACHE_DIR`) are not mapped to host paths (use
`SPARKRUN_RUNTIME_CACHE_HOST_DIR`); `run_cmd`'s `_hostify_env` is the precedent
for fixing it. Not workloads, so
deliberately still docker: the RDMA suite's and kernel tuning's own tooling
containers. The real-Docker hook test is opt-in:
`SPARKRUN_TEST_HOOK_IMAGE=<local bash image>` (it takes the `host_docker` fixture).

**Per-launch state stays off the plugin.** Runtimes are SAF singletons shared
by every operation in the process (the desktop sidecar, the daemon's `proxy
load`). `launch_inference` binds the executor on a shallow copy of the runtime
(`LaunchResult.runtime`), and per-host platform env is the keyword-only
`run(platform_env_by_host=)` argument, flowing into `_run_solo(platform_env=)` and
`ClusterContext.build(platform_env_by_host=)`. Writing either onto the plugin
raced between concurrent launches and left stale values for a launch that skipped
`run()`.

**Unmapped-key reporting** (`RuntimePlugin.known_config_keys` +
`launcher.py:report_unmapped_config_keys`): a structured runtime builds its
serve command by iterating a flag map, so a `defaults:` key — or a
`-o key=value` — the map doesn't list is **dropped**: no error, no warning,
nothing in the rendered command, and the engine quietly uses its own default.
That is how an `@atlas` recipe's `lm_head_dtype: bf16` correctness pin served
weeks of traffic at NVFP4 (#276), and the same gap as `--disable-tool-grammar`
in #221.

A runtime declares the keys it understands — its flag map **plus what it
consumes outside it** (`prepare()`, parallelism, builder, executor); a key
handled elsewhere reported as dropped is noise that trains people to ignore
the report. `BASE_CONSUMED_CONFIG_KEYS` (`runtimes/base.py`) covers what the
shared layers read for every runtime. `None` — the base default — means "not
declared" and disables the check, which is what `eugr-vllm` returns: it
inherits vLLM's map but routes v1 `defaults` through eugr's `build_args` /
`mods`, so the inherited answer would be wrong.

Three things are deliberately *not* reported, and each was load-bearing in
getting the false-positive rate to zero across all 292 cached registry
recipes: keys referenced as a `{placeholder}` in `command:` **or in another
default's value** (`render_template` iterates, so one default may exist only
to feed another), `_`-prefixed keys sparkrun injects mid-launch, and keys
routed by prefix (`-o env.KEY=VALUE`). A dotted override path
(`-o speculative_config.method=…`, `core/dotted_overrides.py`) is *not*
exempt: it is judged by its root. It is folded into that root only where the
config chain is built (`build_config_chain`, `_effective_default`), never at
`-o` parse time, because matched `overrides:` layers land in `defaults` later
and a merge taken earlier would replace them. A root with no mapping value
is refused at parse time; every dotted key used to be exempt, so
`-o speculative_config.method=x` was silently dropped. It warns rather than raises
because registries version independently of sparkrun — an unknown key is
routinely a *newer* recipe, and hard-failing would strand a user between two
published artifacts. It runs from `launch_inference` after the platform
default tier (so a platform contributing an unmapped flag is caught too) and
before anything starts, so `--dry-run` reports it.

The atlas flag map is now exhaustive against Atlas's own machine-readable
`vendor/serve-options.v1.json`, which also distinguishes the two boolean
shapes: presence-only (`_ATLAS_BOOL_FLAGS`, bare flag) versus `Option<bool>`
(`_ATLAS_VALUE_BOOL_FLAGS`, explicit lowercase `true`/`false`, where *absent*
defers to MODEL.toml but `false` overrides it — so dropping the flag for a
falsy value hands the decision back to the engine).

**Flag values are rendered, not `str()`-ed** (`runtimes/base.py:render_flag_value`).
Flag parts are joined into a `bash -c` command, so a mapping default
(`speculative_config: {...}`) used to arrive as a Python repr split into
several words, and a JSON *string* lost its double quotes to bash. Mappings,
lists and JSON-shaped strings now become one shell-quoted compact JSON
argument. Everything else keeps plain `str()`, unquoted, because values
relying on host-side expansion (`$HOME/...`) exist. Measured against the 47
command-less registry recipes, exactly one rendering changed (an Atlas
`default_chat_template_kwargs` JSON string, previously mangled). `negatable_keys`
renders `false` as `--no-<flag>`, but **only** for flags the engine defaults on
(`VLLM_NEGATABLE_BOOL_FLAGS`). Omitting them silently served with the feature
enabled. Default-off flags stay omitted, so an image predating the `--no-` spelling
never sees one.

**Trust gating** (`launcher.py:resolve_recipe_trust`): each launch resolves a
single trust verdict, **in `api.run`** (with its sctx), and threads it through
`launch_inference(recipe_trusted=)` to `LaunchResult.recipe_trusted`, which
`complete_post_launch` / `api.post_launch` reuse — so `pre_exec` (and `mods`,
which become pre_exec entries mid-launch) and `post_exec` / `post_commands`
cannot disagree. Local recipes and default-registry recipes are auto-trusted.
`api.run` *refuses* untrusted hooks (`TrustRejected`) before preparation; a
dry run is not refused, it logs what would need authorizing. The CLI (`run`,
`proxy load`, `benchmark` via its `recipe_trust` decision) asks first through
`cli/_common.py:authorize_recipe_hooks` over `api.untrusted_hooks`: y/N on a
TTY, refusal naming `--trust` otherwise. A direct `launch_inference` caller
without a verdict is confirmed in phase 1 — **before `before_start` can evict**
the deployment being replaced; a refusal after eviction leaves neither running.
See `docs/SECURITY.md`.

**Backend bundle**: `RuntimePlugin.run()` accepts a keyword-only
`backends: dict[str, BackendBundle] | None` resolved by
`launcher.resolve_per_host_backends()`. Runtimes route per-host env emission
through `_cluster_ops.resolve_comm_env(ctx, comm_env, backends)`. When
`backends` is `None`, `resolve_comm_env` falls back to the legacy NCCL
generator (byte-identical for NVIDIA hosts).

**IB is detected once per launch.** `api.plan`'s combined probe already holds
every placed host's IB facts, so `launch_inference` derives the comm env from
those observations and threads it through transfer-mode resolution and
distribution to `run()`. Two details keep that true. Backends are resolved
**before** that comm env is built: a comm env built without them falls back to
the NCCL generator, and once "pre-detected" nothing later applies the backends,
so a non-NVIDIA host would get NCCL settings. And when distribution returns no
comm env (a solo launch on the control machine, or a delegating runtime that
skips it), the observed one is handed on instead of letting the runtime probe
again. A placed host whose plan probe failed still makes the launch re-detect
every host; that is wasteful, not wrong.

### Environment Builders (`builders/uv_venv.py`)

A builder's canonical hook is `prepare()`, and it does not have to prepare an
*image*. `uv-venv` is the first **environment** builder: it provisions a
`uv`-created Python venv on each target host and writes a shell `env_file` that
activates it, returning the image ref untouched. It pairs with `executor: local`
(native, no container) — the answer to hosts where nested `docker run` doesn't
work (Thunder's proot/fastvfs sandbox).

The builder→executor coupling is a **core seam, not a special case**:
`BuilderPlugin.default_env_file(recipe)` contributes `{"env_file": …}` as one
layer of `resolve_executor`'s chain (`orchestration/executor.py:_builder_exec_dict`).
It sits below the recipe layer (an explicit `executor_config.env_file` wins) but
*above* cluster/runtime/config, because an environment builder's env_file is
essential to running the workload at all — a cluster's generic one must not
silently suppress it and leave the serve command under the wrong interpreter.

Four properties are load-bearing and easy to break:

- **Idempotency is content-addressed.** `dep_hash()` covers python,
  torch_backend, inline requirements *and the contents* of any
  `requirements_file`/`pyproject` — which are read control-side and embedded in
  the provisioning script, never transferred. With no `venv_path`, the venv
  lives at `$HOME/.cache/sparkrun/uv-venv/<dep-hash>`, so recipes with identical
  deps share one venv and editing a requirements file re-provisions.
- **The marker guards the venv, not the env_file.** `cuda_home` deliberately
  stays *out* of `dep_hash` (it doesn't change the installed packages, and
  including it would rebuild a multi-GB venv to edit one `export`), so the
  env_file is rewritten on every run while the expensive half stays behind the
  marker. Guarding the whole script on the marker — as the original did — made
  adding `cuda_home` to a recipe whose venv already existed a *silent no-op*.
- **Quoting is split deliberately, and what can't be quoted is validated.**
  `venv_path`/`env_file`/`cuda_home` are emitted double-quoted so bash expands
  `$HOME` *on the host*, which rules out `shlex`-quoting them — so they are
  validated against a strict charset instead (`$HOME`/`~` prefix + `[A-Za-z0-9_./+-]`).
  This is not optional: `builder_config` is recipe content, recipes come from
  registries, and unlike `executor_config` it has **no trust gate**. Requirements
  and python are `shlex`-quoted; a requirement may not begin with `-`, because
  `--index-url=…` survives `shlex.quote` untouched and would reach `uv` as a
  flag that repoints the package index.
- **Heredoc delimiters are content-derived.** Staged requirement files are
  written through a quoted heredoc whose delimiter is seeded from a hash of the
  content (and extended on collision). A fixed delimiter is an injection
  vector — a requirements file containing that line closes the heredoc early
  and everything after it executes as shell.

`prepare()` fans out with `run_remote_scripts_parallel(..., allow_local=True,
session_guard=True)`. The guard is not optional for this payload: a first-time
vllm+torch install is minutes of network per host, and without it a Ctrl-C on
the control node leaves `uv pip install` running on every host with nothing left
to observe or stop it (issue #240).

**Gating** is `builder.uv_venv` — off on `stable`, on for `beta`/`alpha` via
`channel_defaults`. Unlike an image builder it mutates the host (creating venvs,
installing packages), so stable requires an explicit opt-in.
`BuilderPlugin.required_feature_flag` + the `is_multi_extension` self-gate is
the same mechanism `Executor`/`Transport`/`TelemetryProvider` use.

Two consequences of gating a *builder* specifically:

- `get_builder` must distinguish **disabled** from **unknown**, or a stable user
  running an alpha recipe is told their recipe is wrong when their channel is.
  A gated builder is hidden from `get_extensions`, so the distinction is
  recorded at discovery in `bootstrap._BUILDER_GATES` (the one point where both
  are visible) and raises `BuilderUnavailableError`.
- The launcher's builder phase **must not skip it**. Phase 2 warns-and-continues
  for an *unknown* builder only; `BuilderUnavailableError` is re-raised, and the
  `try` now wraps `get_builder` alone — a `ValueError` out of `prepare()` is a
  build failure, and reporting it as "builder not found, skipping" launched the
  workload without the environment it asked for.

**Aliases**: `builder_aliases` lets one builder answer to several spellings
(`venv` → `uv-venv`). `list_builders()` returns canonical names only — an alias
is another spelling of one builder, and listing it would imply a second exists
and put a phantom name in every "Available: […]".

### Orchestration Layer (`orchestration/`)

All remote operations use **SSH stdin piping** — scripts are generated as Python strings and piped to `ssh <host> bash -s`. No files are ever copied to remote hosts.

- **`ssh.py`** — `RemoteResult` dataclass, `build_ssh_cmd()`, `run_remote_script()`, `run_remote_scripts_parallel()`, `run_rsync_parallel()`, `stream_remote_logs()`
- **`sudo.py`** — `run_with_sudo_fallback()` — tries non-interactive sudo in parallel, then falls back to password-based sudo for failures
- **`docker.py`** — Pure command-string generators (`docker_run_cmd`, `docker_exec_cmd`, etc.), cluster ID generation
- **`distribution.py`** — High-level resource distribution: IB detection, container image and model syncing to target hosts (orchestrates `models/`, `containers/`, and IB detection)
- **`infiniband.py`** — IB detection script generation, NCCL env var computation, IB IP mapping for fast transfers
- **`networking.py`** — ConnectX-7 NIC detection, IP assignment planning, CX7 configuration script generation, host key distribution
- **`primitives.py`** — Higher-level composition: `build_ssh_kwargs()`, `build_volumes()`, `merge_env()`, `detect_infiniband()`, `run_script_on_host()`, `cleanup_containers()`
- **`job_metadata.py`** — Persistent job metadata (cluster_id → recipe mapping) stored in `~/.cache/sparkrun/jobs/` (see Job Metadata Lifecycle below)
- **`executor.py`** — Public facade. Re-exports `Executor`, `ExecutorConfig`, `EXT_EXECUTOR`. `resolve_executor()` is the single sanctioned executor entry point; `query_status_for_cluster()` is the single status source (see Status Discovery below).
- **`executors/`** — Executor plugin package. `_base.py` (ABC + dataclass), `docker.py` (default), `local.py` (experimental, no container), `k8s.py` (experimental draft, `kubectl run`-driven). Discovered via SAF. Each declares a `status_scope` (default `"host"`).
- **`collectives/`** — `CollectiveBackend` ABC + implementations: `nccl.py` (default; wraps `infiniband.py`), `rccl.py` (AMD scaffold), `hccl.py` (Intel Gaudi scaffold). `get_backend(vendor)` is the lookup.
- **`hooks.py`** — `pre_exec` / `post_exec` / `post_commands` runners. Trust gating via `_confirm_hook_execution(trust=...)`.

**Management-interface detection** (`scripts/_mgmt_iface.sh`): every host probe
needs to know which NIC is the *management* interface — it becomes
`DETECTED_SOCKET_IFNAME` and from there `GLOO_SOCKET_IFNAME` /
`TP_SOCKET_IFNAME` / `MN_IF_NAME`, the head of `NCCL_SOCKET_IFNAME`, and
`NODE_IP`. Seven probes each answered it with `ip route get 8.8.8.8 || echo
"eth0"`, which on an air-gapped Spark (no default route, by design in `push`
mode) emitted an interface that does not exist on the hardware and killed the
launch at gloo init (issue #275).

They now share one helper, and it **prints nothing when no rule resolves**.
Empty is the load-bearing part: `generate_nccl_env` already falls back to
`DETECTED_NET_LIST` (the fabric adapters, which exist), whereas a guessed name
is unrecoverable. Every candidate is checked against sysfs first, so a pin
naming an absent device warns and falls through rather than being passed along.

The chain, first hit wins: operator pin (`SPARKRUN_MGMT_IFACE`) → **peer
coverage** → the `SSH_CONNECTION` arrival interface if it is a physical NIC →
the default route → the arrival interface even if virtual → first physical NIC
that is up with a global IPv4, wired before wireless. The management network is
the one the hosts reach *each other* on, so that is measured first; where the
default route points answers a different question. With the default route
first, a host whose wired NIC reached its peers but had no gateway, and whose
WiFi held the only default route, rendezvoused over the WiFi. The default route
is now only a fallback, which also makes an offline cluster resolve exactly like
a connected one.

Peer coverage needs the cluster's hosts, injected as `SPARKRUN_MGMT_PEERS` by
`scripts.inject_mgmt_vars` (the one way to pass both inputs; every generator
takes `mgmt_interface=` and `peers=`). The helper skips its own addresses, so
the full host list is passed. Each interface carrying a route to a peer is
ranked lexicographically: peers on its own subnet → peers via a specific route
→ peers only via its default route → physical over virtual (a VPN wins only by
reaching peers no NIC reaches, as when hosts are listed by Tailscale address) →
wired over wireless → is the SSH arrival interface (below wired: on local
dispatch `SSH_CONNECTION` is the operator's own login, which must not pull the
cluster onto WiFi) → not a CX7 port → how many peers the kernel routes through
it. Reach is read from routes alone (`ip -4 route show table all
to match <peer>`, one call per peer, no packets, works offline). **Not `ip route
get … oif`**: given an interface without a route it assumes on-link and answers
anyway, so every interface "reaches" every peer. `table all` is what finds
Tailscale's table-52 routes. Without peers (solo, single host, the control-side
readiness/benchmark lookups) the chain starts at the SSH arrival interface, which
is the address the control machine can reach.

**The address is chosen too, not just the interface** (`sparkrun_mgmt_ip`):
the source address of the most direct route to a peer through it → the SSH
arrival address if on it → its first address. One NIC can hold a DHCP address
and a static cluster address, and "first" used to be what `NODE_IP` and the
native head address got. Multipath (ECMP) routes need care: a header line
without a device, then `nexthop` lines that inherit its default-ness and source.

**The choice is reported, not just made.** `sparkrun_mgmt_report` emits
`DETECTED_MGMT_IFACE` / `_IP` / `_RULE` (`pinned`, `peers`, `ssh`,
`default-route`, `ssh-virtual`, `scan`) / `_KIND` (`wired`, `wireless`,
`virtual`, `fabric`) from `ib_detect.sh` and the combined probe, on every exit
path including hosts without IB. `orchestration/mgmt_iface.py` is the one
reader (`from_probe`, `management_findings`, `PIN_GUIDANCE`), so the three
surfaces word it identically: the launch log (`ib_detection_from_observations`,
a warning per finding), `cluster inspect` (a Management Network table; it passes
`log_findings=False` so findings are not printed twice) and `setup check` (the
check-only `mgmt_interface` step). Findings are a wireless choice and, on a
multi-host cluster, a fallback rule (nothing routed to the peers, usually a host
address that does not resolve on that host). A new built-in setup step needs
its `setup.steps.<key>` feature flag, an entry in `_BUILTIN_KEYS` and a place in
each platform's `SetupPlan`s, or it is silently never selected (unknown flags
fail closed).

The pin used to reach only `ib_detect.sh`, `cx7_detect.sh` and the combined
probe: `ip_detect.sh` (`detect_host_ip`, the native head address) and
`ray_head.sh` / `ray_worker.sh` (`NODE_IP`) re-detected without it, so a pinned
cluster could still advertise the head on the interface the pin excluded.

Two details are easy to break. The `<sysfs>/<if>/device` test is what
separates real NICs from `docker0` / `br-*` / `veth*` / `tailscale0` (several
hold a global IPv4 and sort *ahead* of the mgmt NIC), and `device/infiniband`
is what stops the scan claiming a CX7 port as "management" — pinning the
fabric is a deliberate act (`pin_comm_env_to_ib`), never a fallback. (Peer
coverage may still choose a CX7 port, but only by reaching peers nothing else
reaches, as when a cluster is listed by fabric addresses; so does the SSH
arrival rule when the control machine connects over the fabric. That is why
`detect_cx7_for_hosts` passes no peers: `cx7_detect.sh` drops its management
interface from the CX7 list, and there it means "the link not to touch".) The helper is also
written **brace-free, including its comments**: `ray_head.sh` /
`ray_worker.sh` / the combined probe run it through `str.format()`, so one
brace raises `KeyError` inside a Ray launch. That rules out arrays too, whose
expansion needs braces. `tests/test_mgmt_iface.py` runs the helper under real
bash against a fixture sysfs tree and routing table, and guards both.

**GID-index selection** (`scripts/_gid_index.sh`, shared by `ib_detect.sh` and
the combined probe) is the same rule applied to `NCCL_IB_GID_INDEX`: `show_gids`'
IPv4 RoCE v2 row (the stock DGX OS path, unchanged) → the first sysfs RoCE v2
entry whose GID is IPv4-mapped (`…:ffff:…`) → **`-1`**, NCCL's own dynamic
selection (2.21+). The old fallback took the first RoCE v2 entry of any kind,
which on ConnectX is index 1, the link-local `fe80::` GID. NCCL bootstrapped and
then failed QP setup with `ibv_modify_qp: 22` (#327). The old last resort was
a hardcoded `3`. A cluster `env: {NCCL_IB_GID_INDEX: …}` still overrides any of
these, because cluster env layers above the detected NCCL env.

Scripts compose via a `# sparkrun:include <file>` directive resolved in
`scripts/read_script` (`load_script_resource` is the *raw* loader and does not
expand it); `scripts.inject_shell_vars` passes config into a script piped to
`bash -s`, which takes no arguments. An included helper must not default a
var `inject_shell_vars` sets — it is included partway down and would clobber
the injected value. `ClusterDefinition.mgmt_interface` is the persistent
override, threaded through `detect_ib_for_hosts` / `distribute_from_config` /
solo `_run_solo`.

**Address-persistence attribution** (`scripts/_net_persist.sh`): "will this CX7
address survive a reboot?" was answered by testing for
`/etc/netplan/40-cx7.yaml`, which actually answers "did *sparkrun* write it?".
Those are different questions, and `setup check` reported every host
configured another way as a defect — pointing at a `sparkrun setup cx7` that
then correctly did nothing, because `plan_cluster_cx7` already reads the live
IPs and returns `"already configured"`. On Ubuntu 24.04 / DGX OS 7 the false
positive is the *common* case: netplan renders through NetworkManager, and
`nmcli con add` writes its own `90-NM-<uuid>.yaml`.

The helper attributes the live address to whatever owns it, first hit wins:
`netplan status --format=json` (an interface netplan owns carries an `id`;
this is netplan's *merged* view, so any filename counts) → the active
NetworkManager profile (`autoconnect` + `ipv4.method` + a matching
`ipv4.addresses`) → `networkctl`'s `Network File:` → `/etc/network/interfaces`.
Every probe is read-only and works unprivileged — deliberately, since `netplan
get` does not (the files are mode 600) and detection runs as the SSH user.

`CX7Persistence` is tri-state and that is the load-bearing part: **`UNKNOWN`
(no probe available) must never render as "won't survive reboot"** — the rule
`TerminationInfo.exists=None` follows. A failing `nmcli` counts as *unprobed*
rather than as "NM says no", so a half-interrogated host degrades to `UNKNOWN`
rather than to `EPHEMERAL`. `EPHEMERAL` is only claimed when a probe actually
answered and nothing owned the address. `CX7HostDetection.netplan_exists`
survives, but now means only "sparkrun's own file is present", which is what
the *uninstall* path needs.

Two consequences beyond the check. `plan_cluster_cx7` / `plan_ring_cx7` warn
(never refuse) when they would reconfigure a device a non-netplan source
persists — writing `CX7_NETPLAN_FILE` there leaves two owners, and which wins
is a property of the host's renderer. And `cx7_unconfigure.sh` reports
`FOREIGN:` for interfaces it cannot release instead of printing `SKIPPED` and
letting `setup uninstall` claim a teardown it did not perform; `_teardown_cx7`
renders those as `[WARN]`. `CX7_NETPLAN_FILE` is the one Python spelling of
the path, drift-guarded against the two bash scripts by a test (they include
brace-using helpers, so they cannot take it as a `.format()` placeholder).

**CX7 apply order** (`networking.apply_cx7_plan`, issue #311): the control
node's own host is configured **last**. Its `netplan apply` can briefly drop
the management routes, and every SSH attempt in that window fails in 0.0s
with "Network is unreachable", which reads like the remote hosts being down.
After a local apply the function waits (bounded, `utils.net.wait_for_routes`)
for routes to the plan's other hosts, because both callers SSH again
immediately (verification, the wizard's host-key distribution). A remote
attempt that still hits ssh's rc-255 no-route error is retried once. Neither
`setup cx7` nor the wizard saves the cluster `topology` after a partial apply.

Both commands render one implementation, `api/setup/_cx7.py` (`plan_cx7` →
`Cx7Plan`, `apply_cx7`, `save_cx7_topology`). It decides the topology (saved
when asked → explicit → `choose_topology` callback or neighbor discovery for a
ring-eligible auto run → switch), the interface filter (explicit → `--port` →
the cluster's saved `fabric_interfaces`) and the #311 save rule; the CLI keeps
prompts and sudo credentials, and progress arrives through `on_event` kinds.
`setup ssh --diagnose` has the same split (`api.setup.diagnose_ssh` returns
verdicts; the CLI writes the remediation). Both are daemon wire exclusions.

**Session guard** (`ssh.py:wrap_with_session_guard` + `scripts/session_guard.sh`):
remote payloads run via `ssh <host> bash -s`, i.e. **without a PTY**, so on
disconnect sshd's session process exits without signalling its child (the
SIGHUP-on-disconnect path is PTY-only) and the payload is merely reparented —
a killed `sparkrun` would leave `hf download` / `docker pull` / rsync fan-outs
running on the cluster, invisible from the control node and stacking across
retries (issue #240). The guard backgrounds the payload in its own process
group (`set -m` outside, `set +m` *inside*, so a payload that backgrounds its
own jobs stays in one killable group) and polls its own PPID; on reparent it
TERMs then KILLs the group. Transparent otherwise — stdout, stderr and rc pass
through.

It is **opt-in** per call site via `session_guard=True` on `run_remote_script`,
`run_remote_scripts_parallel` and `run_remote_script_streaming` (mirroring the
`allow_local` precedent), and is on for the long, expensive payloads only:
`_distribute_from_head` (both steps), `sync_resource_to_hosts` (model + image
parallel sync), and the eugr container build. Short status probes stay
unguarded — an orphaned `docker ps` is harmless. Never applied on the
local-dispatch path (no session to lose) or under `--dry-run`. Kill switch:
`SPARKRUN_NO_SESSION_GUARD=1`.

The control-node half is `cli/_common.py:install_termination_handlers`, called
from the `main` group callback: SIGTERM/SIGHUP raise `KeyboardInterrupt`, so
`subprocess.run`'s existing kill-on-exception cleanup drops the SSH client (and
every `KeyboardInterrupt` state-preservation path already in the codebase runs).
`SIGKILL` remains unreachable — it leaves the ssh client alive, the session
healthy, and the guard correctly dormant.

### Launch Timing (`core/timing.py`)

Launch-stage timings are collected as a **span timeline**, not a
`{stage: seconds}` mapping: phases nest (phase 5 → runtime steps), fan-out
spans repeat their name (one per host / distribution entry) so names are not
keys, and consumers want the tree — a flattened summary is derivable from it,
not the reverse.

Almost no new call sites were needed, because the elapsed times were already
being computed and thrown away. `LaunchProgress.phase()` / `step()` timed
every bracket only to log `done (%.1fs)`; they now also record spans when a
`Timeline` is attached. `PHASE_SLUGS` gives the phases stable span names
(`launch.distribute`) deliberately *not* derived from `PHASE_LABELS` —
rewording a display string must not rename a metric already in published
artifacts. Step spans slugify the runtime's label and keep the raw label in
`attrs`.

| Piece | Role |
|-------|------|
| `Timeline.begin/end` | explicit brackets, for begin/end that aren't lexically paired |
| `Timeline.span` / `timing.timed` | context managers; `timed` tolerates `timeline=None` |
| `LaunchResult.timeline` / `RunResult.timeline` | the live collector, not a snapshot |
| `SparkrunContext.timing` | caller-owned timeline, widening the window past one launch |
| `format_launch_timings` | the `run` timing tree (on by default; `--no-timings`) |
| `launcher.ReadinessWatcher` | the readiness poll, run alongside `run`'s log stream |

`None` means "not collecting" everywhere and is byte-identical to the
behaviour before the module existed — the convention `progress` and
`backends` already use.

Five things are load-bearing:

- **Closing a span closes its open children, carrying its status.** Runtimes
  call `step()` and never `step_done()`, so the phase boundary is what ends
  the last step; and if the phase failed, the step that was running is *where*
  it failed — reporting it `ok` points the reader at the wrong stage.
- **Phases parent to an explicit root**, not to the timeline's open-span
  stack. A phase skipped while the previous one is still open would otherwise
  nest inside its predecessor — invisible at the call site, wrong in every
  consumer.
- **`skipped` is not a zero-duration success.** "Distribution found the image
  already resident" and "distribution never ran" are different data points in
  a benchmark artifact.
- **`export()` reports unclosed spans as `open` without closing them.** A
  launch that raised is when the breakdown is worth most, and the open spans
  are exactly the path to the failure. But `LaunchResult` is never built on
  that path, so **a caller that wants the timeline on failure must own it** —
  set `sctx.timing` (what `run` / `--collect-diagnostics` do) rather than
  letting `launch_inference` create one internally.
- **Clocks are never mixed in a derived figure.** A measured span is on the
  control node's `time.monotonic()` (`CLOCK_CONTROL`), which is what makes
  durations subtractable. Spans recovered from a remote engine's own log
  timestamps (`remote_clock(host)`) are a *different* clock, and with NTP
  skew "container start → weights loaded" across the two comes out negative.
  Two things enforce the rule rather than leaving it to discipline:
  `Timeline.add_span` — the only way in for a foreign clock — **rejects
  `CLOCK_CONTROL`** (a control-clock span must be *measured*, never asserted,
  or a parsed duration lands in the set that gets summed), and
  `Timeline.total` filters by clock and defaults to the control one. A
  foreign span's `t_start` is a placement estimate derived through our
  origin, so it keeps its unconverted `wall_start`; `export()` adds a
  `clocks` key **only** when mixed, so a consumer that never sees it is
  reading a single-clock timeline and may sum freely, and
  `format_launch_timings` annotates foreign rows `[remote:h1]` so the tree
  does not read as one arithmetic whole. The rank-local startup observation
  (`orchestration/startup.py`) is what produces foreign-clock spans today:
  `serve.startup_port_open` / `_http_ready` / `_ttft`, on `host:<head>`.
- **A sibling is not always a term.** Those three are elapsed from *one*
  origin — the container's `State.StartedAt` — so they overlap, which the
  clock discriminator alone does not say (they share a clock with each
  other). `composition="non_additive"` + `timing_semantics` is the second
  marker, and it is what stops a consumer summing a 46s startup into 68s. It
  is also why the `sparkrun run` recap renders them as their **own block**
  (`format_startup_readiness`) rather than as rows in the tree, whose
  siblings otherwise read as a stage breakdown — and why the tree then
  `omit=`s them (`STARTUP_SPAN_NAMES`). A row in that tree reads as a *term*
  in its total, so a non-additive one shows the same figure twice and breaks
  the only property the tree has. Omission is **display-only and the
  caller's** (not a rule keyed off `composition`): the spans stay in
  `export()` for diagnostics and benchmark metadata, and dropping a
  non-additive span whose figures appear nowhere else would be the opposite
  mistake.
- **The startup spans are deduped per timeline, not per result.** They were
  once skipped whenever `LaunchResult.startup_observation` was already set —
  which is true both for a repeated wait *and* for a strategy-supplied
  receipt, so ColdSnap's `rank0-acceptance-v1` measurement reached the live
  log line and the benchmark artifact but never the timeline. `timeline.find`
  is the idempotency check that distinguishes them.

**Time to first inference** is `serve.port_open` + `serve.health_ok`, recorded
by `wait_for_serve_ready`. Note which stage is the long pole: sglang and vLLM
V1 start their HTTP server **after** engine init, weight load *and*
CUDA-graph capture have all finished, so `serve.port_open` absorbs nearly the
whole startup and `serve.health_ok` is seconds. The original budgets assumed
the opposite (port `120×2s`, health `120×5s`) and a 30B NVFP4 spec-decode
model on 2 Sparks — 775s to bind, 570s of it capturing target-verify graphs —
was reported as an endpoint that never came up.

Two things follow, and both are in `DEFAULT_PORT_READY_TIMEOUT_S`'s docstring:

- **Budgets are wall-clock, not retry counts.** A retry count is a poor proxy
  for time because every attempt also pays a probe: `120 × 2s` bought 240s of
  *sleeping* but ran 321s, and the "%ds elapsed" progress line understated it
  by the same third. `wait_for_port` / `wait_for_healthy` take `timeout_s`
  (superseding `max_retries`, which stays for the callers that predate it);
  `math.inf` polls until cancelled. Overridable via `readiness.port_timeout_s`
  / `readiness.health_timeout_s`, where `0` means unbounded.
- **A generous budget is safe, because the budget is not what detects
  failure.** `wait_for_port` re-checks container liveness on every attempt and
  `wait_for_healthy` gives up after `max_consecutive_refused`, so a workload
  that actually died is caught within one interval either way. The budget's
  only job is to bound a *hang* — which is why the background watcher on `run`
  uses `math.inf` (it is cancelled by the log stream ending, so a fixed budget
  there could only ever expire early and mislabel a slow engine).

`benchmark` used to reimplement that two-stage wait inline
with its own retry budgets, which would have made the figure incomparable
between `run` and `benchmark`; both now go through
`launcher.wait_for_endpoint_ready` (the field-based form — the `--ensure`
already-running path has no `LaunchResult` but still has to wait). That
unification also fixed a live bug: the wait reconstructed the head container
name as `<id>_node_0`, but Ray runtimes head `<id>_head`, and `wait_for_port`
reads "that container isn't running" as proof the workload died — so every
Ray launch reached via `proxy load` or a post-hook recipe aborted one retry
interval in. It now asks `runtime.get_head_container_name()`, which also
routes through the resolved executor.

**On `run`, that wait is concurrent with the log stream** (`ReadinessWatcher`).
`sparkrun run` attaches to the container logs immediately after launching, so
the two obvious placements are both wrong: waiting *before* attaching blanks
the screen for the most informative minutes of the launch, and not waiting at
all is what the original `--timings` did — `wait_for_serve_ready` was reachable
only from `post_launch_lifecycle`, so for any recipe **without** post hooks the
tree reported distribution and container start while weight load and graph
capture scrolled past unrecorded. The watcher polls on a background thread and
reports through an `on_ready` callback; the CLI skips it when the recipe *has*
post hooks (that path already waited synchronously and would double-record
`serve.*`).

Four properties are load-bearing:

- **The live half is one line, the tree is not.** The callback fires on the
  watcher thread while `docker logs -f` writes to the same terminal, so it
  emits a single short line in one write. The multi-line table is printed by
  the CLI's finalize step, after the stream has stopped — which is also the
  fix for the original cosmetic bug, where the tree was printed and then
  immediately buried under `--tail 100` plus a live stream.
- **Cancelled is not failed.** `wait_for_port` / `wait_for_healthy` report
  cancellation and genuine failure with the same `False`, so
  `wait_for_endpoint_ready` checks the event before closing the span and
  returns `reason="cancelled"` with the span left **open** — rendered "did not
  finish" rather than an `error` claiming the endpoint never came up. Ctrl-C
  must not write a verdict about the cluster into a benchmark artifact.
- **A worker-thread span states its parent.** `parent=None` means "inherit
  from the open-span stack", which is a sequential-control-flow convenience
  and the wrong default off-thread: `Timeline.end` closes everything open
  *above* its target, so a main-thread `end()` would close the watcher's span
  too, stamp it with the main thread's status, and turn the watcher's own
  `end()` into a silent no-op — defeating the open-span property above *and*
  the ok/error verdict. `timing.ROOT` is the sentinel that lets a worker say
  "root" rather than depend on the stack happening to be empty. The same
  function nests under phase 6 when `post_launch_lifecycle` is the caller,
  which is why the parent is the caller's to state rather than a constant.
- **Cancellation reaches into the sleep.** Both waiters take a
  `cancel: threading.Event` and wait *on it* between polls
  (`health._interruptible_sleep`). At the readiness defaults the health stage
  sleeps 5s at a time up to 120 times, so a plain `time.sleep` would leave a
  cancelled watch polling over SSH for minutes after its caller exited — the
  same orphaned-work failure the session guard exists to prevent.
- **`serve.serving` closes the accounting.** A root-level sibling of `run`
  and the two readiness stages, opened when the endpoint answers and closed
  when the watch stops. Without it the tree stopped accounting at readiness
  while the total kept running — a launch watched for two hours rendered
  ~775s of rows under a 7695s total. It is **measured** (endpoint answered →
  we stopped watching), not the arithmetic gap between the rows and the
  total: a derived row would be invisible to `export()`, so the diagnostics
  record and the tree would disagree, and it would put an unmeasured number
  in the tree that `Timeline.add_span`'s refusal of `CLOCK_CONTROL` exists to
  keep out. The post-hook path opens its own (it waited synchronously and has
  no watcher), so both follow paths account the same.
- **The watch is observational.** It runs on every launch now, so it never
  touches the exit code: a model that outlasts the poll budget would otherwise
  start failing everything scripted around `sparkrun run`. It warns instead,
  and stays silent for `cancelled`.

**Timings are on by default.** `--no-timings` (hidden) suppresses the *tables
only* — the readiness watch and its "endpoint ready" line still run, because
"the endpoint is up now" is worth having while logs scroll whether or not you
want a breakdown afterwards. `--collect-diagnostics` keeps the timeline for its
own record regardless.

The finalize step prints **two** blocks, and the startup one does not need the
timeline: it reads `LaunchResult.startup_observation` (set by the watcher *or*
by the post-hook path's synchronous wait, which is why it is read off the
result and not off the local `readiness`, which is `None` on that path). It is
a deliberate repeat of the live line — that line is written the instant the
endpoint answers, which on a long launch is thousands of log lines above where
the reader ends up, and it is the one number nothing else in the recap carries.
`startup_readiness_durations` is the shared projection so the two renderings
cannot print different figures for the same launch.

**Sinks**: `run` (tree, on by default), `--collect-diagnostics` (`run_timeline`
NDJSON record — additive to that collector's own phases, which bracket a
strictly wider window including host diagnostics and `api.run`'s planning),
and `BenchmarkResult.generate_metadata()` under `metadata["timing"]` as
`serve_ready` + the full `launch` span list. That mapping is the Spark Arena
submission, so the existing `start`/`end`/`duration` keys are untouched. A
**resumed** run emits neither: its launch numbers came from a launch it did
not perform, and reporting them beside freshly-measured throughput
misattributes a stale launch — the same confusion `measured_at` exists to
prevent for the benchmark numbers themselves (issue #267).

### Launch Placement (`api.plan` → `api.run`)

A launch **decides once**. The launch path is split at the point where it stops
deciding and starts acting:

| Function | Does | Returns |
|----------|------|---------|
| `api.plan(options)` | resolve recipe/cluster/runtime, `prepare_transport`, one `api.status` sweep, **one** `api.schedule`, compose intent/token/cluster_id | `RunPlan` |
| `api.run(options, plan=…)` | `launch_inference` (evicting superseded deployments just before containers start), build result | `RunResult` |

**Eviction timing is load-bearing.** `_evict_superseded_deployments` tears down
a *serving* workload, so it runs from `launch_inference`'s `before_start` hook
— fired at phase 5, after image distribution, model download and tuning sync
have all succeeded — not at the top of `api.run`. Those steps take minutes and
are routinely interrupted; evicting up front meant a `sparkrun run` killed with
Ctrl-C during distribution left the cluster with *neither* the old deployment
nor the new one. `api.run` passes `before_start=None` under `--dry-run` (the
launcher guards too, so a dry run stays read-only regardless). The experimental
k8s path returns before `launch_inference` and so evicts explicitly, without
that guarantee.

`run(options)` with no plan plans internally, so the split is invisible to
callers that render nothing. It exists for the ones that don't: **anything that
shows the target hosts before launching must plan, render, then
`run(options, plan=plan)`.**

The alternative — schedule yourself, then pass the winners as `options.hosts` —
is what the CLI and the benchmark flow used to do, and it is a trap: `RunOptions.hosts`
is the *candidate* set, so narrowing it makes the display pass authoritative over
placement and leaves `run` unable to reach any host the display pass discarded.
That is how a `tp 2` launch on a 4-host `occupancy-sparse` cluster with 2 idle
hosts died with *"cluster has insufficient free capacity for 2 node(s)"*: the CLI
trimmed with the greedy default (it never forwarded the resolved scheduler), then
`api.run` re-placed with `occupancy-sparse` over only the busy pair it had been
handed.

`RunPlan` therefore keeps **both** host sets. They are not interchangeable:

- `candidate_hosts` — what placement could choose from. Feeds
  `derive_placement_token_from_hosts` (the deterministic/greedy cluster_id) and
  `_evict_superseded_deployments`, so that `stop` / `status` — which only know
  the cluster's full host list — derive the same cluster_id the launch used.
- `host_list` — what it chose. What actually runs.

`sparkrun run` previously scheduled three times (trim, a statusless
display-placement for the per-host VRAM fit table, then the launch) across two
SSH occupancy sweeps. Both are now one. The fit table renders `plan.placement`,
which is why it can no longer show every target as `[OK]` above the capacity
error that rejected them. Regression tests: `tests/test_api_plan.py`,
`tests/test_cli_run_single_placement.py`.

`api/_hosts.py:resolve_effective_hosts()` remains the single placement authority
underneath; `plan` is its one caller on the launch path.

**Hardware checks are decided in `plan` too** (`core/hardware_assessment.py`):
per-host evidence lines, platform `validate_host` warnings, the assumed-hardware
warning, runtime `requires_capability` refusals, and a cross-host **driver
mismatch** warning (only between hosts *detected* this operation — inventory is
history). All are pure functions of the probe + placement, yet they used to run
in launch phase 1, printing evidence *after* the fit table it backs and leaving
`api.plan` callers blind to them. `plan` now raises on an incompatibility (before
`[1/6]`) and carries the rest as `RunPlan.hardware_assessment`; a renderer that
shows it sets `hardware_reported=True` (`dataclasses.replace`) so the launcher —
which still re-runs the checks, since they are cheap and the refusal must hold
for every caller — logs only hosts a strategy observed beyond the plan. Left
`False` (benchmark, plugins), the launch logs as before. One deferral: under a
`require-metadata` application profile with unprobed targets, `resolve_hardware`
raises; `plan` leaves the assessment `None` and the launch refuses at its old
point, *after* the trust gate (`test_recipe_source_handoffs` pins that order).

**The `run` summary reads where → whether it fits.** `Placement:` line, then one
hosts table (`cli_formatters.format_host_table`, from `hardware_assessment.hosts`
— structured `hardware_evidence` per host), then `Memory per GPU`
(`format_memory_plan`), which is sized to the smallest host *above* it. Two
rules keep it short: **each number appears once** (per-host fit rows only when
hosts differ or one fails), and **only exceptions are marked** — no marker means
probed this run; `*` inventory, `~` assumed/platform estimate, `!` differs from
head, each with one legend line. Assumed hosts are therefore *data*
(`HardwareAssessment.assumed`), not a warning sentence per host; the launcher
turns them back into sentences for callers that only log. `-v` restores the
long-form evidence lines and RDMA interface names. `display_vram_estimate` is now
the standalone (`recipe vram`) view only.

The KV-space token figure is bounded by the model's own limit
(`vram.derive_model_max_len`, mirroring vLLM: the smallest length key, scaled by
a RoPE `factor` except for `su`/`longrope`/`llama3`, YaRN from its original
length). Display only; it never sizes anything, so it is **not** a detection
trigger — it reaches later estimates in a run solely through the
`metadata.model_max_len` write-back.

`UNVERIFIED` fit verdicts name their cause (`HostFitDetail.unverified_reasons`,
`VRAMEstimate.memory_estimate_gaps`) instead of "partial estimate or unverified
hardware/capacity", which sent people to re-check hardware that had been probed.
Unknown capacity no longer marks the *estimate* incomplete in `check_fit`.

**Which scheduler is in effect** is reported by
`core/scheduler.py:describe_effective_scheduler()` — the display peer of
`resolve_scheduler_selector` (that returns the *selector*, `None` when nothing
named one; this resolves it to the scheduler that would run, plus a `defaulted`
flag). Used by `cluster show`, `cluster inspect`, and the `run` banner so none
can disagree with the launch. A cluster predating the `scheduler` field stores
`None` and silently resolves to greedy; `cluster show` previously printed
nothing at all in that case, leaving no way to tell a greedy cluster from an
occupancy-aware one without launching something.

### `--ensure` ("is this workload already up?")

`--ensure` matches on the launch **intent** (see below) via
`api.find_running_intent(intent_id, hosts) -> IntentMatch | None`, never on a
cluster_id. A cluster_id encodes *placement* as well as intent, so the old
`derive_cluster_id(recipe, host_list)` lookup could only match a job the greedy
scheduler had put on exactly the host set being asked about — under an
`occupancy-*` scheduler (random placement token) it matched nothing, ever, and
`--ensure` launched a duplicate on every invocation.

- `core/cluster_status.py:workload_matches_intent()` is the shared predicate.
  Placement subtracts its own intent's workloads from the occupancy snapshot
  (`exclude_intent_id`) while `--ensure` looks for exactly those; the two must
  agree or `--ensure` would decline to launch something placement had already
  decided to replace.
- Pass the cluster's **full** host list, not a placement subset — a deployment
  that landed elsewhere still counts as running.
- A failed status probe means "not running" and the launch proceeds. Refusing
  to launch because we couldn't tell is the worse failure.
- The CLI queries before planning (skip → no scheduling at all); `api.run`
  honors `RunOptions.ensure` after planning and returns a `RunResult` with
  `already_running=True`, `launch_result=None`, describing the *pre-existing*
  deployment. Both go through `find_running_intent`.

### Per-Machine Container Images (`core/images.py`)

A recipe normally names one `container:` and every node runs it. A recipe
serving **pre-optimized, machine-tuned** builds instead declares `containers:`,
binding an image to a **hostname**:

```yaml
container: nvcr.io/nvidia/vllm:25.09      # fallback for unlisted machines
containers:
  - {host: spark-01, image: myorg/vllm-spark:node-01}
  - {host: spark-02, image: myorg/vllm-spark:node-02}
```

Keyed by hostname, not rank or node index: the image is a property of the
*machine*, so a rank-indexed map would be silently wrong the moment the
scheduler ordered hosts differently — and "silently wrong image" is the entire
failure mode this has to avoid. It is deliberately **not** spelled inside
`layout:`, whose `placements` every scheduler honors verbatim; putting the
image there would pin placement as a side effect of naming an image, wrong when
the tuned images exist on every machine and a `--tp 2` launch should still be
free to pick the two idlest. A recipe wanting both declares `layout:` as well.

`ImagePlan` keeps **two** maps because they answer different questions:

| Field | What it is | Consumers |
|-------|------------|-----------|
| `declared` | sorted `(host, image)` as the recipe wrote it | `generate_intent_id`, `derive_recipe_fingerprint` |
| `images_by_node` | image per node, aligned with the resolved host list | container launch, distribution derivation |

Hashing the *resolved* map would make the intent placement-dependent, so
`stop` / `logs` / `--ensure` would stop matching a workload the moment the
scheduler picked a different host subset. Both digests append their part only
when a `containers:` block exists, so every recipe predating the feature hashes
byte-identically (the same rule the fingerprint's `layout=` part could not
follow, which is why `containers=` sits outside the unconditional attr loop).

Because a wrong image on a tuned machine fails confusingly rather than loudly,
resolution is strict and every guard fires **before any side effect** — before
the builder runs, the image is pulled, or the model is synced:

- A `host:` not in the cluster raises; a duplicate `host:` raises; a selected
  host with neither an entry nor a `container:` fallback raises.
- A host falling back to `container:` is logged **by name at default
  verbosity** — on a machine-tuned cluster that is a material difference.
- **The runtime must opt in** (`RuntimePlugin.supports_heterogeneous_images`),
  fail-closed. Anything with a wire protocol between ranks breaks as a hang or
  a cryptic deserialization error rather than a clean failure: Ray needs one
  build across head and workers, MPI ranks must share an ABI. `sglang`,
  `vllm-distributed` and `llama-cpp` opt in. Note `vllm-ray` is a *sibling* of
  `vllm-distributed` (both are `VllmMixin` + `RuntimePlugin`), not a subclass,
  so it does not inherit the opt-in.
- **No image-transforming builder.** `prepare()` is single-valued so it cannot
  serve N images, and calling it once per image is not an option when a build
  is minutes long. `BuilderPlugin.transforms_image` separates those from
  *environment* builders (`uv-venv`) and `docker-pull`, which return the ref
  untouched and compose fine. Precedent: `Executor.needs_image`.
- `--image` clears the block entirely (`core/resolve.py`, logged). Anything
  subtler — override the fallback but keep the machine-specific images — would
  leave most nodes on the image the user just replaced.

Distribution is **derived** from the launch plan (`derive_container_entries`)
rather than declared beside it, so "what to ship" and "what to run" cannot
disagree. A hand-written `distribution_config.containers` still wins, which is
what `DistributionResourceConfig.explicit` exists to detect — the whole-config
`externally_provided` flag is too coarse, since a recipe customizing only
`models` still receives an auto-generated container entry. Two consequences in
`orchestration/distribution.py`:

- `_distribute_image_plan` fans out **across** images concurrently (each
  per-image call already fans out over its own targets under
  `resolve_parallel_cap`). A single image is dispatched inline so the
  overwhelmingly common case keeps its exact previous call shape and log order.
- `delegated` is redirected to per-node `pull` when the launch is
  heterogeneous: its head-pull-then-`docker save | ssh docker load` fan-out
  would make the head pull images it does not run and copy a machine-tuned
  image onto the wrong machine.

The ENTRYPOINT preflight probes once per **distinct** image, on a host that
actually runs it. The old single probe was correct only because distribution
had established every host carried the same one.

Job metadata records `effective_container_images` **alongside** — never instead
of — the scalar `effective_container_image` (the head's), because proxy
discovery, `logs` and the desktop sidecar all read the scalar. All three
`save_job_metadata` call sites must forward it: each rewrites the file
wholesale, so an omission is an erasure.

### Offline launches (`core/offline.py`)

`run` / `benchmark` / `proxy load --offline` (and a cluster's `offline: true`, set with
`cluster create --offline` / `cluster update --offline|--online`) launch from what already exists.
**Offline means no internet egress; copies inside the cluster of copies that already exist are
allowed** (a control-machine image `save | load`ed to a worker, a head-cached model rsynced).
Precedence is `--offline/--online` > cluster > online (`resolve_offline`, which also reports the
deciding layer for the `Offline:` banner line). It is decided once in `api.plan` (`RunPlan.offline`)
and is **not** workload identity: it changes where bytes come from, never what runs, so it stays out
of the intent id and the fingerprint.

Two layers, deliberately separate:

- **The preflight** (`launcher._offline_preflight` → `find_offline_gaps`) runs at the end of phase 1,
  **before the builder and before eviction**, and raises one `OfflineUnavailableError` listing every
  image/model gap per host. It resolves what would run without running anything (the image plan
  through the builder's side-effect-free `pull_ref`) and checks each against the hosts **and this
  transfer mode's copy sources** (`copy_sources`, which mirrors `orchestration.distribution`: control
  machine for `local`/`push`; head for `delegated`, plus the control machine only when the mode was
  inferred; nothing for `pull`; a heterogeneous delegated launch is a per-node pull). `--rebuild` is
  refused. Skipped under `--dry-run` (no SSH). It reads the same inputs phase 3 uses: the targets'
  cache (`effective_cache_dir`, probed on the head; the raw `cache_dir` is usually `None`, which
  resolves to the *control* machine's cache and made every model look missing from a remote control
  node) and the `skip_model` / `skip_fan_out` decision computed once for both.
- **The guarantee** is at the leaves: distribution threads `offline` down to every step that could
  fetch (control-machine `docker pull` / HF download, `image_sync.sh`, the model ensure scripts), and
  each refuses instead. The preflight exists so the answer comes first and complete, not one transfer
  failure at a time; the leaves are why a preflight bug still cannot cause egress.

`BuildOptions` shares the field through `api._models.TargetOptions` (with the `-o`
executor-key split), and `build` mirrors `run`: offline preflight, forced builder
offline, offline distribution. Recipe loading by name goes through
`core.resolve.load_recipe(offline=)`; the CLI `_load_recipe` is only its interactive
wrapper (prompts, chooser, exit codes), so lookup rules belong in core.

An unpinned tag runs whatever is resident, and the job records the resident image's registry digest
as `effective_container_digest` (via `containers/digest.py:resolve_host_digest`, best effort), so
it is known afterwards what actually ran.

The process-wide half is CLI-only (`cli/_common.py:_enter_offline_mode`): Hub metadata off (the
`--no-auto-detect` switch), telemetry off (outranking a forced-on setting), and for `benchmark`
`HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` for the benchmark application, which is **not** held to
the preflight: it fails loudly if it needs the network. Recipe loading is offline too: URL recipes
come from the cache without attempting a fetch, registries are never refreshed on a miss, and a
plugin recipe format loads with `offline=True`. API callers set `RunOptions.offline`; the launch
path honors it, but Hub metadata and telemetry are process-wide switches the API does not flip for
them (a long-lived process may run online launches beside an offline one).

Builders: eugr never pulls or builds offline (a local build is used only when its image is already
present); `uv-venv` provisions with `UV_OFFLINE=1`, so `uv venv` / `uv pip install` use only uv's
local cache and local files, and never installs `uv` itself (a host without it fails with guidance).
An up-to-date venv needs no network either way. Both receive the flag as `builder_context={"offline":
True}`.

Not offline-capable yet: bootstrapping registries on a fresh control machine.

### Transfer mode `pull`

The fourth transfer mode. The other three route bytes through *somewhere* — the
control machine (`local` / `push`) or the head (`delegated`); `pull` routes them
through nobody: every node fetches from origin itself, concurrently. Faster than
a serialized head-pull-and-fan-out when per-node egress is good, and the only
correct strategy for heterogeneous images. Opt-in, because it costs N× egress
and needs registry / HF credentials reachable on every node.

- **A shared model cache overrides it.** With `prefs.skip_fan_out` the workers
  already mount the head's copy, and N nodes downloading into one NFS path
  concurrently is waste at best and a corrupted snapshot at worst.
- **`--rebuild` must reach the side that actually pulls**, which here is every
  node — `sync_image_to_hosts(force_pull=…)`. Its presence check is
  metadata-only, so an image re-pushed under the same tag is otherwise never
  refreshed.
- An *inferred* mode (auto → delegated) still falls back to a control-machine
  push for the hosts that failed; an explicitly-named `pull` is honored
  literally, the rule `delegated` already follows.

`models/distribute.py:_build_model_ensure_script` is shared by the head and
per-node paths — a second copy would be free to drift on GGUF handling or token
injection, and the drift would only surface on gated or quant-selected models.

### Plugin-Owned Recipe Items (`core/recipe_items.py`)

`register_recipe_item(key, handler, owner=…)` lets a cross-cutting plugin claim
a **top-level recipe key** exclusively, without `Recipe` learning its schema and
without hiding the settings in `metadata` (untyped, unvalidated, invisible to
the fingerprint). The core owns lifecycle only; the handler owns
`parse` / `validate` / `export`. Re-registering an equal handler is a no-op;
anything else raises `PluginConflictError`, so nothing can silently reinterpret
an existing recipe surface.

Four properties are load-bearing:

- **Owned keys are excluded from the `runtime_config` sweep.** Unknown
  top-level keys are otherwise absorbed into `runtime_config`, which feeds the
  serve command — so without the exclusion a plugin's settings reach the engine
  as flags.
- **Items round-trip at the same top level** through `__getstate__`, registry
  caching and `to_yaml_dict`. A plugin key is recipe content; re-exporting it
  elsewhere would break the next load.
- **A raw item survives its plugin being unavailable.** `_plugin_item_raw`
  preserves it verbatim, so disabling a plugin never silently rewrites recipes.
- **Items participate in `derive_recipe_fingerprint`** via the handler's
  canonical export, appended only when present.

Note the deliberate contrast with `capabilities:` / `unsupported_capabilities:`,
which are core keys parsed as real attributes *specifically* to stay **out** of
the fingerprint: describing what a deployment can do must not change what it is.
A plugin item is the opposite — it changes how the workload is produced.

`SparkrunConfig.plugin_settings(name)` reads `plugins.<name>` for site-local
operational policy that does not belong in a portable recipe. `plugins.paths`
stays reserved for external plugin discovery. This is the *only* sanctioned
home for per-plugin config — a bespoke top-level block plus a property on
`SparkrunConfig` would put plugin-specific knowledge back in core.

### Recipe Execution Strategies (`core/execution.py`)

An integration that changes *how* a workload is brought up — not which image or
which model, but the act of starting it — would otherwise have to fork
`launch_inference` and lose distribution, placement, preflight and job
metadata. `RecipeExecutionStrategy` is the seam: a plugin's recipe item may opt
its recipes into **one** strategy, which supplies preparation steps and replaces
`runtime.run()` at the end. Everything else in the launcher still runs.

| Hook | Runs | Returns |
|------|------|---------|
| `preparation_steps(ctx)` | in `api.run`, before `launch_inference` | `PreparationStep`s |
| `finalize_preparation(ctx, receipts)` | after those steps | `PreparedExecution` |
| `prepare_activation(ctx)` | phase 5, assets resident, **before** eviction | opaque receipt |
| `activate(ctx, receipt)` | in place of `runtime.run()` | `ActivationResult` |

Six rules:

- **Recipe-local.** A strategy is reachable only through a top-level key its
  plugin owns, so *installing* a plugin never changes what `sparkrun run` does
  for a recipe that omits the key.
- **One strategy, or an error.** Two things claiming to launch the workload
  have no correct arbitration, so this is not a precedence rule.
- **The replacement barrier stays core-owned.** The launcher completes plugin
  preparation, normal image/model preparation *and* `prepare_activation` before
  firing `before_start`. A strategy never decides when the deployment it
  replaces is torn down — and by that point everything slow and interruptible
  is behind it, the same reason eviction moved into that hook (see Launch
  Placement above).
- **Preparation is a named DAG with compensation.** Globally unique step names,
  explicit `requires`, completed steps cleaned up in reverse on failure. Naming
  beats positional ordering because two plugins contributing steps share no
  list to order themselves within.
- **`LaunchAssetPolicy` declines, it does not replace.** A strategy opts out of
  builder / model / image distribution / entrypoint probe / tuning sync / page
  cache and may supply `images_by_node`; whatever it does not decline still
  runs, so it inherits the pipeline rather than reimplementing it.
- **`RunOptions.strategy_options` is not workload identity.** Per-invocation
  choices stay out of the fingerprint and intent id — the same rule that keeps
  serve flags out of `generate_intent_id`.

A strategy or command that starts workload processes **outside** `api.run`
never reaches the `before_start` barrier; it calls
`api.replace_intent_deployments(plan)` itself, immediately before its processes
start (strict by default, own `workload_id` included). A temporary workload that
must not share the real deployment's id gets one from `api.fresh_workload_id(plan)`.

The activation path writes job metadata itself and must write **all** of it
(cluster, ssh_user, fingerprint, owner): `save_job_metadata` rewrites the file
wholesale, so an omission is an erasure whose symptom — a teardown that
authenticates as the wrong user and reports success — looks nothing like its
cause. The experimental k8s path returns before `launch_inference`, so it has
neither the asset pipeline nor the barrier; a strategy there is **refused**
rather than silently ignored. So are recipe hooks and mods
(`plugins/k8s/run.py:_refuse_recipe_hooks`, all four `RECIPE_HOOK_KINDS`),
for two different reasons the error states separately. `pre_exec` and mods are
applied inside `launch_inference`, which this path never reaches (a modded recipe
used to serve an unpatched engine with no warning). `post_exec` and
`post_commands` need no container (`post_commands` run on the control machine)
but run *after readiness*, rendered with `{base_url}` / `{head_ip}` from it, and
the JobSet path has no reachable endpoint (`supports_host_endpoint = False`, the
same gap that makes the readiness wait and benchmarks refuse k8s). Lifting that
needs an endpoint contract (a Service plus a `readinessProbe`), which would
unlock all of those at once, not a hook special case. The refusal precedes
`before_start` (eviction) and submission, dry runs included.

### Launch Materialization (`api.materialize`)

Env and mounts come from the same `compose_launch_env`,
`resolve_launch_runtime_cache` and `resolve_platform_env_by_host` the launch
uses (resolved read-only), so a unit's env is what the executor would receive.

`api.plan` stops at placement. `api.materialize(options, plan=…) ->
ResolvedLaunchSpec` resolves the rest — per-unit argv, env, mounts, devices and
the worker/rank topology — **read-only**: no image pull, no model distribution,
no cache creation, no network probing. It reuses a `RunPlan`'s placement rather
than re-deciding, so it cannot disagree with the launch it describes.

The shape separates three things a flat "one container per host" model
conflates, each of which silently produces a wrong launch:

- **Launch units vs. workers.** A unit is a container / process tree; a worker
  owns an accelerator. Scheduler ranks number *workers*, vLLM's `--node-rank`
  numbers *process trees*, and the two diverge as soon as a host owns more than
  one GPU. `generate_node_command` cannot express that (it takes one rank and
  infers the rest), so `generate_launch_unit_command` takes both namespaces
  explicitly; `_generate_parallel_command` is the shared renderer so the
  single- and multi-worker paths cannot drift.
- **Service domains.** A unit never crosses a service boundary, which permits
  several DP/PD service containers on one host.
- **Adapter topology.** Runtime-specific parallelism is opaque payload guarded
  by a canonical digest, rather than schema fields growing per runtime.

Two details: the command is a **bash argv** (`bash --noprofile --norc -c …`)
because sparkrun executes generated serve commands as scripts, so pipes,
redirects and expansions must survive the boundary; and executor mounts are
resolved and included, since a strategy creating its own containers would
otherwise simply not have what `ExecutorConfig.volumes` would have added. The
HF cache and pinned model inputs are marked read-only — a privileged controller
in the workload container must not leak ownership back into the shared cache.
`image_digest` is populated only from an already-pinned `name@sha256:` ref;
resolving one would need a remote probe, which is what "read-only" rules out.

### Workload identity — intent vs. fingerprint

Three different questions, two digests. Getting them confused is destructive,
because a matching intent is `api.run`'s licence to **destroy**:

| Question | Key | Consumers |
|----------|-----|-----------|
| Which served endpoint is this? | `generate_intent_id` | `stop` / `logs` / `status` / `--ensure` |
| May I replace that? | `generate_intent_id` | occupancy exclusion + eviction |
| Is this *exactly* this configuration? | `derive_recipe_fingerprint` | benchmark identity, provenance |

`generate_intent_id` hashes runtime + model + **container** + port +
served-model-name + non-default parallelism. The container image is in there
because the intent is the destroy key: two recipes serving the same model on
the same port through different images (a stable build and a nightly) are
workloads a user runs side by side, and while the image was excluded, launching
the second silently evicted the first (observed live on a 4-host cluster).
`--image` writes through to `recipe.container`, so overrides are covered.

**The served name has two resolutions, deliberately.** The supported spelling is
`defaults.served_model_name`, which every runtime reconciles into the rendered
command via `RuntimePlugin._augment_served_model_name`. A recipe may instead
hardcode `--served-model-name` in its `command:` template, which bypasses that
and is invisible to the config chain — so
`core/recipe.py:resolve_served_model_name` (declared → `command:` →
model id, via `extract_served_model_name_from_command`) is the shared last
resort for everything that needs the name for **display or routing**: the
benchmark's request target (this was issue #257 — llama-benchy asked for the
model id, HTTP 404, whole sweep dead), proxy-discovery metadata, and container
labels. `generate_intent_id` is the **non**-consumer: it still hashes only the
*declared* name, because widening it would change the intent id of every recipe
that hardcodes the flag and orphan already-running workloads from `stop` /
`logs` / `--ensure`, which recompute it. Precedent for parsing the template at
all: `kv_cache_dtype` (issue #248).

**A benchmark framework wants one of the two, and which one is a property of
the framework** (`benchmarking/base.py:resolve_request_model`). `recipe.model`
identifies the *weights*; the served name is what the endpoint answers to. The
common path passed `recipe.model` to every framework, which is right for
llama-benchy — its `--model` is the tokenizer identity and the request name
rides a separate `--served-model-name`, which is what #257 fixed — and wrong
for anything whose `--model` is simply the name it sends. tool-eval-bench is
that shape, so an aliased recipe 404'd all 15 scenarios while the suite exited
0 (issue #298). So the **served name is the default** and the model id is the
declared exception (`BenchmarkingPlugin.model_argument_is_model_id`, the
`Executor.status_scope` / `BuilderPlugin.transforms_image` precedent): the two
coincide for every recipe without an alias, so defaulting the other way buys
nothing and costs every request on the recipes where they differ. Three details:
the `:quant` suffix is stripped from the **fallback only** (a declared alias is
free-form and `qwen3:8b` is a real name); resume resolves off the *recorded*
recipe, like the model id it replaced; and `-b model=` — previously dropped on
the floor by tool-eval-bench's arg loop, so the flag looked accepted — is now
the explicit override for an endpoint whose name sparkrun cannot see.

**The benchmark tokenizer is chosen, and recorded portably** (#352,
`benchmarking/_tokenizer.py`, `BenchmarkingPlugin.finalize_benchmark_args`).
llama-benchy tokenizes locally: a root `tokenizer.json`, else `AutoTokenizer`
with `trust_remote_code=False`, else gpt2. A checkpoint whose root tokenizer is
remote code (Qwen4) silently got gpt2 (counts off by tens of percent, and an
offline failure after the model load). When nothing set `tokenizer`,
llama-benchy's `finalize_benchmark_args` picks the one standard `tokenizer.json`
in a subfolder, else warns; a plain root config or `tokenizer.model` gets
nothing (it loads fine, and a false warning trains people to ignore it). The
value is `hf://<repo>[@rev]/<path>`, never a cache path: bench args are run
identity and published metadata, and a path would publish a username.
`build_benchmark_command` turns it into the cached file, dropping the flag
(llama-benchy's own default) if it cannot. The hook runs after every layer is
merged (unlike `prepare_benchmark_args`, it sees `-b`), and the caller ignores a
non-mapping result. Hub lookups go through `hub_metadata_call` and catch their
own errors (a gated repo must not fail the run); conftest stubs
`list_repo_files` with the other Hub reads.

It stays narrow otherwise — serve arguments are **not** hashed — because
`stop` / `logs` / `--ensure` recompute it from the recipe without the flags the
user typed at launch. Three reasons not to widen it to the fingerprint:

1. Discovery breaks: `run r --gpu-mem 0.9` then `stop r` would not match.
2. Eviction stops working for the common relaunch (tweak one flag → a
   different intent → the old deployment is never replaced and keeps the GPUs).
3. The fingerprint is not stable across the launch boundary:
   `launch_inference` folds `resolve_platform_runtime_flags` into
   `recipe.defaults`, keyed off the **placed hosts'** hardware — so the config chain it hashes differs before vs. after
   launch, and is placement-dependent. Fine as a provenance digest derived once
   and threaded down; unusable as a lookup key.

### Status Discovery ("what's running where?")

All workload-status discovery flows through **one source**, `api.status`, in two
tiers:

- **`api.status(hosts, cluster=…) -> ClusterStatus`** — the lean *occupancy*
  snapshot (per-host `used_slots`/`free_slots`/`workloads`, `errors`). Consumed
  by the occupancy schedulers, `api/_hosts.py` placement, proxy discovery, and
  `api/_stop.py` teardown (intent→cluster_id). Data-only shape in
  `core/cluster_status.py`.
- **`api.status_report(hosts, cluster=…, cache_dir=…) -> ClusterStatusResult`** —
  the *display* tier: `classify_cluster_status(status(...))` shapes the snapshot
  into groups/solo/idle/pending + cached job-metadata enrichment (the CLI-facing
  aggregate in `core/cluster_manager.py`). Used by `cluster status` and `stop
  --all`.

**Free ≠ idle.** A host that a pending model download or image distribution is
staging onto is minutes from taking its whole GPU, so the display tier splits
the reachable/zero-container hosts into `idle_hosts` and `preparing_hosts`
using the pending-op locks (`core/pending_ops.py`), which have always recorded
their `hosts` — the report simply discarded them and reported the targets as
idle. Attribution is literal (case + `user@` normalized, no DNS): an op that
matches nothing in the queried host list is dropped as another cluster's, while
one that recorded *no* hosts is still shown but pinned to none — "unknown
scope" must never read as "affects every host". Each op carries derived
`matched_hosts` / `other_hosts`. This stays **display-only**: pending locks are
control-node-local and best-effort, so `preparing_hosts` is a lower bound, and
feeding it into the occupancy snapshot would let a stale lock refuse a launch
onto a genuinely free host. Locks also carry `job_cluster_id` / `cluster`, so a
pending op can name the job it is preparing (its lock *key* remains the
image/model/host hash — distribution runs before the launch commits).

**Which cluster is being reported** is `cli/_common.py:resolve_host_context()`
→ `HostContext`. `resolve_hosts` consults the default cluster, so a flagless
invocation ends up with a concrete host list; handing that to `api.status_report`
with `cluster=None` made `resolve_cluster` short-circuit to an *anonymous*
`ClusterDefinition` (`api/_resolve.py`: explicit hosts are checked **before**
the default-cluster step) and silently dropped that cluster's executor pin,
`executor_config`, `hosts_hardware` and transport from the sweep. Any command
that pairs a resolved host list with an `api.*` cluster argument must forward
`HostContext.cluster_name`; `HostContext.describe()` is the matching banner, so
the report also *says* what it covers. `HostContext.cluster_def` is the loaded
effective cluster: `with_host_context` injects the whole `HostContext` into
commands that declare `host_context`, which forward `.cluster_def` / `.cluster`
instead of re-resolving it. An unreadable effective cluster is a
`ClickException`, never an anonymous fallback.

Under the hood, `api.status` calls
`orchestration/executor.py:query_status_for_cluster(cluster, hosts, …)`, which
**sweeps every enabled executor on the cluster's status substrate and merges**:

- **`Executor.status_scope`** (ClassVar, default `"host"`) is the substrate an
  executor's `query_status` inspects. Executors sharing a scope inspect
  *disjoint* state on the *same* substrate (docker containers vs `local`
  pidfiles on the SSH hosts) and are merged (`ClusterStatus.merge` — N-way
  fold, first snapshot authoritative). A provider executor declares its own
  scope (`k8s`, `modal`) and is queried alone.
- The **cluster's scope** = `status_scope` of the executor it would launch with
  (`resolve_executor_name`, i.e. explicit override → cluster pin →
  config/default). So an SSH/Thunder cluster → `"host"` (docker + local); a
  Modal cluster → `"modal"`; a k8s cluster → `"k8s"`. The scope's default
  executor is queried first (wins per-`cluster_id` collisions); a single failing
  executor is skipped; an unresolvable executor (gated-off provider plugin)
  degrades to an empty snapshot rather than raising.

Each `Executor.query_status(hosts, …)` inspects its own backend (docker `docker
ps`, local pidfile scan, k8s/modal control plane) and returns a `ClusterStatus`.
There is no separate status extension point.

**Post-mortem** (`Executor.describe_terminated(sources, …) -> {(host, container):
TerminationInfo}`) is the *dead* peer of `query_status`: that reports what is
running; this reports, for something that is **not**, whether its remains are
still on the substrate and how the operator inspects them. `query_status` runs
`docker ps` (running only), so it structurally cannot make that distinction —
which is why `api.logs`'s liveness precheck needs a second question rather than
a wider answer to the first.

Every part of the answer is substrate-specific, including the remediation
wording: `docker logs` is wrong advice on a k8s cluster and meaningless for a
`local` job (a native process whose output is a host logfile). So
`TerminationInfo` carries `investigate_hints` supplied by the executor;
`api/_logs.py` lays them out and never authors them. Keyed by `(host,
container)` because a container name is unique only per host — Ray worker
containers share one name across nodes.

Three rules, all of which exist because a `False` verdict is what **deletes**
cached job metadata:

- `exists=None` / an absent entry means *cannot tell* (unreachable host, no
  container engine, an executor with no post-mortem support) and must never be
  read as "gone". The base-class default is `{}`, so an unimplemented executor
  degrades to preserving metadata.
- Best-effort throughout: it never raises, exactly like `query_status` and the
  `verify_*` preflights.
- **`--rm` is why this is not a plain existence check.** `auto_remove` defaults
  to `True`, so the daemon deletes a container the moment it exits: absence is
  the *normal* outcome of a crash, not evidence a workload never ran. The Docker
  executor knows its own config, so it reports *which* it was and hints at `-o
  auto_remove=false` for the next attempt, instead of reporting the most
  interesting failure as stale bookkeeping.

### Job Metadata Lifecycle ("what have I launched?")

`~/.cache/sparkrun/jobs/<digest>.yaml` is written by every launch and read by
`stop` / `logs` / proxy discovery / `--ensure`. It is **append-only in
practice**: only an explicit `stop` (or the `logs` staleness path) removes an
entry, and a job that crashed under `auto_remove` is gone from docker before
anything asks about it. Left alone this reaches hundreds of dead entries
against a couple of dozen live intents.

**A job records how to *reach* it, not just where it ran.** `hosts` answers
"where"; `cluster` + `ssh_user` answer "as what". Without them, `stop <cluster_id>`
— which recovers its hosts from this file and so names no cluster — resolved to
an *anonymous* `ClusterDefinition`, dropping the cluster's SSH user, executor
pin, `executor_config` and transport, and SSH-ing as the control node's own
login. On a cluster whose `user:` differs from that login, every teardown
connection was refused while `stop` still printed a success line and the
workload kept serving (issue #277). `api._resolve.resolve_cluster_for_job` is
the read side, in strict order: an explicitly named cluster → the one the job
recorded → the recorded `ssh_user` alone. `api.stop` and `api.open_log_target`
share `api._resolve.resolve_workload_target`: by id, hosts are explicit →
recorded → the named cluster's; by recipe, the discovery range; with metadata the
connection is always the job's own, and `transport_prepared` says whether
discovery already prepared that exact connection, so each is prepared once.

Three properties are load-bearing:

- The recorded cluster supplies **connection identity only**; hosts stay the
  job's own, or the user's `--hosts`. A load-aware scheduler may have placed the
  workload on a subset, and widening teardown back to the cluster's full host
  list is not a fix, it is a different command.
- `ssh_user` is recorded **separately** from the cluster name, so a job that
  outlives its cluster (renamed, deleted, read on another control node) keeps
  the part that decides whether the hosts are reachable at all. It only ever
  *fills* a gap — a resolved cluster's own `user` wins, since that is current
  configuration while the recorded value is history.
- Both are **omitted when unknown**, never written empty: the read side has to
  tell "anonymous `--hosts` launch" from "written before sparkrun recorded
  this", and an empty `ssh_user` would be applied as a real username.

All three `save_job_metadata` call sites in `launch_inference` must forward
them, because each rewrites the file wholesale — a site that forgot would erase
them a phase later, and the symptom (a teardown that cannot authenticate) looks
nothing like the cause.

Three more pieces keep the cache usable:

- **`started_at`** is stamped at launch. The read side (`api.list_jobs`) always
  looked for it but nothing wrote it, so every job was untimed and the
  documented "most recent first" ordering silently degraded to alphabetical by
  hex digest. `_resolve_started_at` backfills from file mtime for entries
  predating the field — on any existing cache that is nearly all of them, so
  without the backfill the fix would do nothing for anyone.
- **`list_jobs(limit=N)`** pre-ranks by mtime (a stat per file) and parses only
  the top N. Each file embeds a full serialized recipe state, so an unpruned
  cache is ~1.7 MB and ~1.5 s to load — fine for a report, far too slow for
  shell completion, which runs on every TAB.
- **`prune_job_metadata`** keeps an entry only when it is *both* among the
  newest `keep_per_intent` (3) for its `intent_id` *and* younger than
  `max_age_days` (30). The per-intent window is deliberately not a global
  count: "keep newest N overall" would erase every trace of a rarely-run
  workload. Nothing in `protected_cluster_ids` is ever deleted.

**Pruning runs from `run`, and only from `run`,** because that is the one
command that both grows the cache and already holds a live occupancy snapshot —
the eviction sweep's, which `_evict_superseded_deployments` now returns
alongside the evictions. Age alone is *not* a sufficient guard: a long-lived
server easily outlives the cutoff, and deleting its metadata strands the
deployment. Where that snapshot is absent (`--dry-run`, or a failed status
query) the prune is skipped entirely — `None` vs. an empty set is the
difference between "couldn't look" and "looked, nothing there". Opt out with
`jobs.autoprune: false`; sweep manually with the advanced-only
`sparkrun setup prune-job-metadata-cache` (which has no snapshot, and says so).

**`running.json`** is the completion half. Completion filters to what is
*actually running*, which means a live `api.status` sweep — a deliberate
choice: a list of dozens of dead hex digests is not worth having. The cost is
managed rather than avoided:

- **Cache first.** A recorded snapshot is reused for `COMPLETION_CACHE_TTL_S`
  (60s), so a burst of TABs costs one sweep, not one per keystroke. Measured:
  1.15s cold, 0.08s warm. The TTL is far shorter than the file's own
  `RUNNING_SNAPSHOT_MAX_AGE_S` (600s) because the point here is to make a burst
  cheap — the longer window would keep offering a workload for ten minutes
  after it was stopped. The long window is still honoured as a *fallback* when
  a sweep fails: stale beats nothing.
- **A snapshot is only reused when it covers the target's hosts.** One left by
  a sweep of some other cluster says nothing about this one, and treating its
  hosts as unobserved would put every dead job back in the list.
- **Hard-bounded.** `COMPLETION_STATUS_TIMEOUT_S` (5s) is a per-host subprocess
  timeout with the hosts swept in parallel, so an unreachable host costs that
  ceiling once instead of hanging the shell. `completion.status_timeout_s: 0`
  disables the sweep entirely for anyone on a flaky link.
- `api.status` records every sweep it performs, so the sweep completion
  triggers is what makes the next TAB instant — and any other command's sweep
  primes it too.

The recorded *hosts* matter as much as the cluster_ids. A sweep is frequently
partial (placement queries a candidate subset), and without knowing what was
covered a reader cannot tell "not running" from "not looked at" — it would hide
live workloads on unswept hosts. So an unswept host's workloads are *unknown*
and kept — **except** when the job lies entirely outside the target cluster.
Those are the leftovers of clusters that no longer exist (a torn-down cloud
instance keeps its jobs forever and its hostnames stop resolving, so they can
never be verified); verifying them would mean sweeping every cluster any recent
job touched, paying a full connect timeout for each dead one. Naming that
cluster sweeps it. A stale or absent snapshot still means show everything.

**Completion targets** (`cli/_common.py:_complete_targets`) offer **recipe
names first, cluster_ids second**, because on bash there is no way to annotate
a completion — `BashComplete.format_completion` emits `type,value` and drops
the help text entirely (zsh and fish render it). The value has to carry the
meaning, and a recipe name does while a hex digest does not. The split is
forced by how each form resolves: `logs <recipe>` goes through
`resolve_cluster`, so recipe names are scoped to the cluster the invocation
targets; `logs <cluster_id>` reads its hosts from the metadata and so stays
valid regardless.

The **target** is the `--cluster` / `--hosts` already on the command line
(completion runs after Click has parsed the options it has seen), else whatever
`resolve_cluster()` returns with no arguments. It is never *guessed* — inferring
one from, say, the most recent job would point completion's SSH sweep at a
cluster the user never named. With no target nothing can be confirmed dead, so
everything cached is offered.

That makes `resolve_cluster`'s chain load-bearing here, and it was missing a
step. **The default cluster** (`sparkrun cluster set-default`, stored in a
marker file the `ClusterManager` owns rather than in `config.yaml`) is now
consulted between `hosts_input` and `config.default_hosts` — the ordering
`core/hosts.py:resolve_hosts` has always used. The two resolvers disagreed, so
a user whose only host source was a default cluster got `HostsUnreachable` from
every `api.*` entry point that resolves without an explicit cluster. It returns
the whole definition rather than just the hosts, so the cluster's SSH user /
executor / scheduler come with it; a dangling default (naming a deleted
cluster) falls through to the next source instead of raising.

**`SPARKRUN_CLUSTER`** overrides the default for one shell, inside
`ClusterManager.get_default()`, the one read every default-cluster consumer
goes through, so no caller needs to know about it. An unknown or invalid name
warns once and falls back to the persisted default (a stale export must not
block a command). The marker file is never written from it:
`get_persisted_default()` is what `delete` clears against, and
`default_override()` is what display surfaces use to say `(from SPARKRUN_CLUSTER)`.
It reads the *process* env, so a daemon resolves its own environment, not the
client's.

**Mount-source preflight** (`Executor.verify_mount_sources(paths, hosts, …)`) is
the substrate peer of `query_status` on the *write* path: "do these identity-mount
sources already exist where the workload will run?" It validates pre-placed model
weights (an absolute-path `model:` or `cluster_config.resolved_model_path`, which
skip download+distribution) *before* the launch commits to that skip. Host-substrate
executors (docker/local) override it to SSH `test -e` the hosts via the shared
`ssh.verify_host_paths` helper; provider executors (k8s/modal) probe their own
volumes; the base default is a safe no-op (`{}`). Wired at the launch choke point
by `launcher._verify_mount_sources` (skipped on `--dry-run`), which raises a
`RecipeError` listing host→missing-path gaps. It probes through the launch's own
per-host executors (`host_executors`), as does the ENTRYPOINT probe below:
re-resolving one from the serve overrides missed `--executor` and CLI
`executor_config`, so it checked volumes the launch would not bind. Best-effort like `query_status`: an
unresolvable executor or unreachable host degrades to "couldn't verify" and never
blocks — only a *confirmed*-missing path fails the launch. This is why an
absolute-path model works from a **remote control machine** that isn't a cluster
member: the check runs on the *targets*, not the control node.

**ENTRYPOINT preflight** (`Executor.verify_command_passthrough(image, hosts, …)`)
is the second write-path preflight: "will the command I append actually *run* on
this image?" sparkrun always emits its launcher as CMD **arguments** (`docker run
<image> bash -c <b64 cmd>`), so the image's ENTRYPOINT decides their fate — and
the two idioms in wide use are indistinguishable by `docker image inspect`:
a **passthrough** wrapper (`/opt/nvidia/nvidia_entrypoint.sh` → `exec "$@"`,
inherited by nearly every NGC image, so this is the *common* case) versus a
**consuming** one (`ENTRYPOINT ["vllm","serve"]`, which parses sparkrun's
`bash -c …` as its own flags and never starts the workload). Warning on "non-empty
ENTRYPOINT" would fire on every working image; auto-clearing would strip the NGC
wrapper's setup from all of them.

So the verdict is established *empirically* (`containers/entrypoint.py` +
`scripts/image_entrypoint_probe.sh`): no ENTRYPOINT → `absent`, no container
started; else run the real argv shape and look for a **computed** sentinel on
stdout (computed because a consuming entrypoint typically echoes the argv it
rejected — an echo can reproduce a literal token, never the evaluated one) →
`pass`; else re-run with `--entrypoint ''` and only call it `fail` if *that*
succeeds, so a stale CDI spec / absent GPU / missing bash degrades to `unknown`
rather than a bogus verdict. That second run is also what lets the error claim
the fix is *verified*.

Wired via `distribute_from_config`'s `after_container_sync` hook — the image is
resident everywhere but the long, interruptible model sync hasn't started — and
`launcher._verify_image_command_passthrough` raises a `RecipeError` naming both
fixes (`executor_config: {entrypoint: ""}` or `-o entrypoint=''`) rather than
auto-clearing: the probe proves clearing *works*, not that it's *harmless*.
`DockerExecutor` skips the probe entirely when `config.entrypoint is not None` —
otherwise it would reject the very fix it recommends. One host is probed (the
verdict is a property of the image; distribution already established it matches
everywhere), ~0.7s for the passthrough case. Fail-open throughout; kill switch
`SPARKRUN_NO_IMAGE_PROBE=1`. Fail-open is not silent: an `unknown` verdict
(unreachable host, probe error, or a declared ENTRYPOINT whose container would
not start) logs one warning naming the `entrypoint: ""` remedy, because the
consuming case otherwise surfaces only as a later hook exit 137. The probe (and
`verify_host_paths`) pass `allow_local=True`: the launch dispatches locally on a
solo host, and a host refusing SSH to itself used to skip both checks (#352). `entrypoint` is in
`core/resolve.py:EXECUTOR_OVERRIDE_KEYS`, which `RunOptions.__post_init__` lifts
out of `overrides` into `executor_config` — at the API boundary, so `run`,
`benchmark`, `proxy load`, `export recipe --realize` and library callers all route
`-o entrypoint=''` to `ExecutorConfig` instead of the serve command (it used to be
split in `cli/_run.py` only, so every other path reported it unmapped and dropped it).

### Live monitoring (telemetry + occupancy)

Monitoring has a second axis alongside occupancy — **telemetry** (per-host/node
util/mem/temp) — abstracted the same way status is, by **substrate scope**:

- **`TelemetryProvider`** (`orchestration/telemetry/`, SAF ext point
  `EXT_TELEMETRY`) is the telemetry peer of `Executor.query_status`, selected by
  `scope` (matches `status_scope`). Telemetry is a substrate property, not
  per-executor — docker and local share one host source — so there is one
  provider per scope. Core ships `HostTelemetryProvider` (scope `"host"`,
  wrapping `ClusterMonitor` / `NvMonitorClusterMonitor`); k8s/modal providers
  ship in their plugins. `get_telemetry_provider(scope)` returns the stateless
  singleton (or `None` → occupancy-only monitoring). A live collection's state
  lives on the `TelemetrySession` from `provider.open(...)`.
- **`api.open_telemetry`** — raw telemetry session for a cluster's scope.
- **`api.open_live_monitor` / `api.live_monitor`** — compose the telemetry
  stream with a background `api.status` occupancy poll into
  `MonitorFrame` snapshots (per-host `HostActivity` = telemetry + the workloads
  occupying the host). Substrate-agnostic: a host cluster combines
  `host_monitor.sh` + docker/local occupancy, a k8s cluster would combine k8s
  metrics + k8s occupancy — clients see the same shape. `LiveMonitorSession`
  also retains a bounded per-host ring buffer of recent telemetry samples
  (`history(host)`, wall-clock-stamped, oldest first, readable after close;
  window via `history_points`, else `monitor.history_points` in `config.yaml`,
  default 120) for sparklines/moving averages. It is not part of `MonitorFrame`.
  A reading is recorded **once**, deduped by sample *object identity*: a session
  returns the same object until a new reading parses, and a stalled stream keeps
  its last one for up to `interval*5` before the watchdog clears it, so
  re-recording would draw an outage as a flat live line. On the daemon,
  `/v1/streams/monitor` sends one `{"type": "history", "series": [HostHistory…]}`
  backfill before its first frame (the hub's shared sessions have often been
  recording for an earlier subscriber). It uses `series`, not `hosts`, because
  the desktop client parses every event's `hosts` as frame rows. The wire codec
  is an allowlist (`api/_wire_fields.py`), so a new `MonitorSample` field must be
  added there too or the daemon drops it; a test guards the two staying equal.

The `cluster monitor` TUI drives a `LiveMonitorSession`, so its Jobs column and
detail pane show **all** executors' workloads (docker + local + provider), not
just the docker containers `host_monitor.sh`'s embedded `docker ps` used to
report. The detail panel shows node meters on top and a selectable workload list below,
which can open an in-panel live log stream (`LogView`) or dump logs to a local file (`DumpLogScreen`).
Log viewing pages older history through `LogTarget.page()` (an end-addressed read over the shared tail primitive),
with rank-grouped multi-source back-scroll for multi-container workloads; dumping goes through `LogTarget.dump()`
(atomic `.partial` publication). Scopes are container-based (1 container, 2 node, 3 cluster) with frame-derived
equivalence deduplication.
The `--simple` / `--json` telemetry-only paths still use `ClusterMonitor`
directly.

### Frontend contract (`api/_frontend.py`, `core/log_vocabulary.py`)

The interactive monitor ships as the `sparkrun-tui` plugin (default on alpha;
core's `cli/_monitor_*` UI is the fallback until it is default everywhere). A
frontend imports only `sparkrun.api` / `sparkrun.plugins` / `sparkrun.application`
— the TUI has a test failing on anything else — so what it needs is public:
`api.resolve_target` (the CLI's `resolve_host_context` is a thin renderer over
`core/host_context.resolve_host_context_core`, and the API version never mutates
config), `api.run_monitor_ui` (the one path for `cluster monitor` and `sparkrun
tui`; it forwards the cluster definition, never the CLI's global SSH defaults),
`plugins.cli_context(ctx)`, `api.load_recipe`, `api.describe_untrusted_hooks`,
`api.get_job`, `api.runtime_family`, and lazy re-exports of the monitoring,
log-source and recipe-preview types. New public functions need a daemon
`EXCLUSIONS` entry (`daemon/coverage.py`) or a wire op.

Runtime knowledge lives on the runtime, expressed as semantics, never styles:
`RuntimePlugin.log_vocabulary()` returns regex rules tagged with `LOG_ROLES`
(a role a frontend does not know stays unstyled, so the set can grow), and
`runtime_metrics_spec()` may declare `MetricDescriptor`s (label, semantic
format, priority, summary). Core supplies descriptors for the `WellKnownMetrics`
names and every frame carries the effective set, failed frames included.

Metrics specs may declare `format="prometheus"`: the host reader returns text
unparsed and `core/prometheus_text.py` parses it control-side. vLLM, SGLang and
llama.cpp map their `/metrics` onto the shared names through
`runtimes/_prometheus_metrics.py` (series spellings listed newest first, absent
never zero). Structured SGLang/llama.cpp recipes now render `--enable-metrics` /
`--metrics` (off with `-o enable_metrics=false` / `-o metrics=false`); a
`command:` template is rendered as written. A 404 or 401/403 ends the target as
`unsupported` rather than being polled, and the TUI then hands the footer back
to log scraping. The CLI's context carries a terminal confirmation handler, so a
full-screen frontend must bind its own (`ConfirmationBroker`); the TUI does.

### Transport Layer (`transports/`)

The **transport** is the connectivity seam: *how sparkrun reaches / prepares a
cluster's hosts* before the generic SSH machinery runs. It is orthogonal to the
**executor** (`orchestration/executors/`, *how the workload runs on the host*) —
a provider-transport cluster still uses the docker executor.

- **`base.py`** — `Transport` SAF `Plugin` (selector `transport_name`, extension point `EXT_TRANSPORT`) with `prepare(cluster, *, dry_run=…)` (default no-op) and its delete-time counterpart `cleanup_cluster(cluster, *, dry_run=…)` (release out-of-band state — ssh alias/key — on cluster delete). A transport self-gates via `required_feature_flag` (like `Executor`). Discovered via `find_types_in_modules("sparkrun.transports", Transport)` in `core.bootstrap` — mirrors `Executor`.
- **`ssh.py`** — `SshTransport` (`transport_name = "ssh"`), the default; `prepare()` is a no-op, so every existing cluster is byte-identical to before transports existed.
- **`session.py`** — `HostSession` / `SshHostSession`, the *runtime* peer of `prepare`. `prepare` makes a host reachable; a session executes **exact argv** on it (plus `upload` and `docker_registry` against the host's own daemon). Everything else sparkrun runs remotely is a generated *script* piped to `bash -s`, which is wrong for a managed binary invoked with structured arguments — re-quoting through a generated shell script is a correctness hazard there, not a convenience. Local dispatch bypasses the shell entirely so the two paths cannot disagree about quoting; a non-zero command is *data* (only an unusable session raises); and `close()` is the cancellation handle, killing in-flight process groups so an interrupted caller does not orphan remote work. `Transport.open_host_session` defaults to `SshHostSession`, so every existing cluster has one without declaring anything.
- **`__init__.py`** — SAF-backed resolution: `resolve_transport(name)` / `list_transports()` query `get_extensions(EXT_TRANSPORT)` by `transport_name` (returning the stateless SAF singleton). `prepare_cluster_transport(cluster)` (run/status/logs/stop), `open_cluster_host_session(cluster)` (executable session, gated the same way) and `cleanup_cluster_transport(cluster)` (delete) are the single call-site helpers. `_require_transport_enabled` reads the resolved transport's `required_feature_flag` and fails closed at the `prepare` call site (never a silent SSH downgrade, never SAF `is_multi_extension` hiding) — a gated selector yields a clear "enable it with …" error rather than "unknown transport". `cleanup_cluster_transport` is deliberately **ungated** (teardown must succeed even if the flag was later disabled) and tolerant of an absent transport plugin.
- **Thunder Compute** (`transport: thunder`) is **no longer in core** — it was externalized to the out-of-tree `sparkrun_thunder` plugin (the reference example for the plugin system). It registers `ThunderTransport` (SAF), its own `transports.thunder` feature flag, and the `sparkrun cluster import thunder` command (via `register_cli_command`). Core keeps only the generic seam; a `transport: thunder` cluster fails closed unless the plugin is loaded (`core.external_plugins` + `transports.thunder`).

`ClusterDefinition.transport: str = "ssh"` + `provider_ref` select the transport
(serialized only when non-default). The single wiring is
`api/_resolve.py:prepare_transport(cluster_def)` — called by `api.run` / `api.status`
/ `api.logs` / `api.stop` right after `resolve_cluster`, before any SSH — which
translates `TransportError` → `SparkrunError` for clean CLI errors. **Layering:
`cli/api → transports → {core, orchestration}`; `orchestration` never imports
`transports`.** `sparkrun cluster import thunder` attaches one single-host cluster
per RUNNING instance (attach-only; multi-node out of scope, multi-GPU-per-node
handled by the probe).

### Tailscale Endpoint Publishing (`setup tailscale`)

`sparkrun setup tailscale` (gated behind `cli.setup.tailscale`, off by default) joins cluster
hosts to a **tailnet** and surfaces the inference HTTP endpoint to the rest of the user's network.
It is a **control-plane / endpoint-publishing** feature — orthogonal to the transport seam and NOT
a data-plane path (NCCL stays on InfiniBand/CX7). Auth is via a Tailscale **OAuth client** that mints
a short-lived, pre-authorized, **tagged** auth key per join batch (never a long-lived key in config);
exposure is a **raw tailnet port** (`http://<ip>:<port>/v1`), not `tailscale serve`.

3-layer split mirroring `setup k8s`: `cli/_setup/_tailscale.py` (thin Click group, self-gates like
`_k8s.py`) → `api/tailscale/` (console-free `join`/`status`/`expose`/`down` + dataclasses + errors)
→ `orchestration/tailscale/` (`api.py` stdlib OAuth + key-mint + device REST client, `scripts.py` +
`scripts/tailscale_join*.sh` join scripts driven through `run_with_sudo_fallback`, `local.py` for
control-machine `tailscale ip` probes used by `expose --proxy`). Layering: `cli → api.tailscale →
orchestration.tailscale → {orchestration.ssh/sudo, core.config}`. Design spec: `.slop/tailscale-setup.md`.

### RDMA Fabric Verification (`setup rdma-test`)

`infiniband.py` *detects* the fabric; `orchestration/rdma.py` *exercises* it.
`validate_ib_connectivity` only proves an IB IP answers SSH — which a link
silently running at 1 Gb/s over the management NIC would also do. Verifying
what `setup cx7` configured was a manual copy-paste procedure until this
command; the 3-layer split is the tailscale one (`cli/_setup/_rdma.py` →
`api/setup/_rdma.py` → `orchestration/rdma.py` + `scripts/rdma_*.sh`).

**A link is a subnet, not a host pair.** `setup cx7` gives every
point-to-point cable its own /24, so `derive_link_pairs` recovers the physical
topology by grouping configured interfaces by subnet — no probing. Deliberately
*not* `networking.detect_topology()`, which discovers links by arping *before*
addresses exist: right for planning, needless work afterwards. `CX7Interface`
is the input because it carries `name` + `ip` + **`hca`** per interface;
`IBDetectionResult` cannot serve here (it keeps only the first iface/IP per host
and its HCA names survive only as a comma-joined `NCCL_IB_HCA` string). A subnet
carrying >2 hosts is a switched segment and is **chained**, not meshed, so
coverage stays O(N).

**Both twins must run at once.** A DGX Spark QSFP112 cable presents as two RDMA
devices (`rocep1s0f1`, `roceP2p1s0f1`). Driven one at a time each reaches
~100 Gb/s; the cable's real ~196 Gb/s only appears concurrently — so `RdmaPair`
groups every link between two hosts and the suite adds an aggregate pass. A
per-device-only suite under-reports by half. That is what `rdma_perftest.sh`'s
concurrency is for, and why its output is **framed** per run
(`SPARKRUN_RDMA_RUN_<i>_BEGIN`): concurrent streams would otherwise interleave
into something unparseable.

**The client's retry is the rendezvous.** Server and client are dispatched
simultaneously over separate SSH connections, so the client can arrive first.
perftest has no wait-for-peer mode, and `-R` (rdma_cm) opens **no TCP listener**
that `health.wait_for_port` could observe — so the gate that the native cluster
path uses is unavailable here. `_run_round` gives the server a `RDMA_PRE_SLEEP`
head start and retries the client; every command runs under `timeout`, so a
server whose client never arrives dies on its own.

**mpirun across containers is the shared trtllm mechanism.**
`orchestration/mpi.py:build_rsh_wrapper` was extracted from
`TrtllmRuntime._generate_rsh_wrapper` (byte-identical; trtllm now calls it):
`--mca plm_rsh_agent` points at an agent that SSHes to the peer *host* and
`docker exec`s into its container, so no sshd is needed inside the image. Its
values are emitted bare or double-quoted and therefore **validated, not
shell-quoted** — quoting would change what bash sees and break the existing
contract.

**Severity is split, and the expectation is derived.** Only a test that could
not run at all is a `FAIL`; underperformance is a `WARN` (the `setup check`
convention — WARN does not exit 1). The bandwidth expectation comes from the
link's own sysfs `rate` (`rate_to_gbps`), so the verdict is meaningful on
hardware that is not a DGX Spark; a hardcoded "expect 100 Gb/s" would misreport
every other NVIDIA platform. Parsers return `None` rather than fabricating a
number, so a refused connection is never reported as a measurement.

**Only the NCCL suite needs the image.** perftest ships preinstalled on DGX OS
and needs no CUDA, so the common "did my cable work?" check costs no image pull;
the image is a fallback there and a requirement only for the collective (whose
NCCL + nccl-tests build is ~10 minutes — not something a diagnostic may do to a
cluster). `docker/rdma-test/` builds it; `image.env` is the single home of the
**NCCL version, which is the release cadence** — bump it when NCCL cuts a
release.

Each architecture is built **natively** and the results merged into one
manifest — never cross-built under QEMU, which turns nvcc across four GPU
architectures from a ~20 minute build into hours. CI runs `ubuntu-24.04-arm`
and `ubuntu-24.04` in parallel and pushes by digest (artifacts carry the
digests between jobs); `build.sh --push` / `--merge` is the same flow by hand,
using per-arch **tags** instead, because two separate machines share only the
registry. **The runtime stage is plain Ubuntu, not the NGC CUDA runtime image.** Only
the *builder* needs the CUDA toolchain. Measured on arm64: 4.3 GB inheriting
`nvcr.io/nvidia/cuda:*-runtime` against **739 MB** on `ubuntu:24.04` with
identical contents — the base carries ~1.9 GB of cuBLAS / cuFFT / cuSPARSE /
cuSolver / cuRAND and the only CUDA library anything here links is
`libcudart`, at 768 KB. `libnccl_static.a` (252 MB) and nccl-tests' `.o`
objects (41 MB) are dropped **in the builder**, since deleting them in the
runtime stage would leave them in an earlier layer that still counts. The
full nccl-tests binary set is kept, so `rdma_test(nccl_binary=…)` accepts any
collective it names. Three consequences of leaving the CUDA base:

- **`NVIDIA_DRIVER_CAPABILITIES=compute,utility` becomes ours to set.** The
  container runtime defaults to `utility`, which excludes compute — CUDA is
  simply absent and the collective fails with nothing explaining why.
- **CUDA's library path is architecture-specific** (`targets/sbsa-linux/lib`
  vs `targets/x86_64-linux/lib`), so a `COPY` naming one builds on one
  architecture and fails on the other. The builder stages `libcudart` to a
  fixed path where a shell can expand the glob.
- **`UBUNTU_TAG` is pinned beside `UBUNTU_VERSION`.** NGC tags read
  `<cuda>-devel-ubuntu24.04`, the Ubuntu image is `ubuntu:24.04`, and a
  Dockerfile `FROM` has no shell — `${UBUNTU_VERSION#ubuntu}` is not
  expansion Docker performs.

Three further traps are each silent-until-production, and all were hit
building the image for real. `tests/test_rdma_image.py` guards every one.

- **`image.env` is `source`d, so multi-word values must be quoted.**
  Unquoted, bash reads `NVCC_GENCODE=-gencode=A -gencode=B` as an assignment
  prefixing the command `-gencode=B`, never sets the variable, and the build
  drops every architecture including `sm_121` — an image that cannot run on a
  DGX Spark, with nothing erroring. CI therefore `source`s it too rather than
  `cat`-ing it into `$GITHUB_ENV`, which takes values literally and would
  carry the quote characters into the build-arg.
- **No stage `ARG` may share a name with an NGC base-image `ENV`.** The CUDA
  images set `ENV NCCL_VERSION=<the libnccl2 they bundle>`, and an inherited
  ENV outranks a same-named ARG **under the legacy builder but not under
  BuildKit** — so `ARG NCCL_VERSION` built our pinned NCCL under `buildx` and
  NVIDIA's bundled 2.30.7-1 under `DOCKER_BUILDKIT=0`, from one Dockerfile.
  Hence `NCCL_GIT_REF` / `NCCL_TESTS_GIT_REF`, names NGC does not define, plus
  a post-clone `git describe` check so a mis-resolved pin fails loudly rather
  than building a version nobody asked for.
- **nccl-tests is pinned, and `CXXFLAGS` is not the way to fix it.** Cloned
  unpinned, it broke the moment upstream added the `device_api/gin` tests,
  whose `utils/common.cc` instantiates the deprecated MPI C++ bindings —
  headers Ubuntu ships without `libmpi_cxx`. `CXXFLAGS=-DOMPI_SKIP_MPICXX`
  looks like the fix and is worse: a variable set on make's command line
  *replaces* the Makefile's assignment, dropping nccl-tests' own include paths
  and failing earlier (`gethostname was not declared`). The pin is the fix. `DEFAULT_RDMA_TEST_IMAGE` is pinned to that tag, not `:latest`, so two
runs a month apart are comparable; `tests/test_rdma_image.py` is the drift
guard, since a Python constant naming an image nobody built fails minutes into
a run on the cluster. `--ulimit memlock=-1:-1` is not optional (RDMA pins
memory; `ibv_reg_mr` fails without it), and `--device` entries are enumerated
from `/dev/infiniband/*` at runtime rather than passing the directory.

**Two gates, split at the suite boundary, and the axis is *maturity* — not
blast radius.** perftest is the proven "did my cable work?" check, and gating
it was friction exactly when a user's networking is already broken; it ships on
every channel under `cli.setup.rdma_test`, now a kill switch (`default=True`,
no channel overrides — the `executor.docker` shape). The collective is young —
mpirun across containers, the purpose-built nccl-tests image, a bus-bandwidth
verdict — so `--suite nccl` / `all` ride alpha under `cli.setup.rdma_test.nccl`.
This *narrows* beta, which had the collective under the single flag.

Deliberately **not** split on "needs the container": the perftest suite falls
back to the image on a host without perftest, and refusing that would break the
proven check on non-DGX-OS hosts for no gain. The image is incidental to the
axis.

`api/setup/_rdma.py:available_suites(config)` is the single source of truth and
has two consumers, which is what keeps the help honest:

- **The refusal** (`rdma_test`), checked before the CX7 probe *and* before the
  dry-run branches — a dry run must not plan a suite the real run would refuse,
  and the refusal must not follow a fan-out of SSH. The CLI re-checks first
  purely to fail before its `Testing RDMA fabric across N host(s)` banner can
  claim work that will not happen; both raise `gated_suite_message(suite)`, one
  wording so the enable instruction cannot drift.
- **The help**, which **omits** a gated suite rather than listing it as
  unavailable — from the one-line summary (what `setup --help` shows), the
  `Suites:` block, the examples, the `--suite` metavar, shell completion, and
  the NCCL-only `--size`. Built at import and passed as `help=` (Click prefers
  it over `__doc__`), so it is display-only: an import-time read cannot see a
  `--config` override, which is why enforcement re-resolves at runtime. The
  `_SuiteChoice` still *accepts* every suite, so a gated value reaches the
  actionable error instead of Click's `'nccl' is not one of 'perftest'`, which
  names no way forward.

`setup check`'s `rdma` check is the cheap peer: it reports devices
present/ACTIVE from the *same* probe and never sends a byte, pointing at this
command for the rest.

### Inference Gateway (`proxy/` + `api/proxy/`)

The **gateway** is the process fronting every discovered inference endpoint
behind one OpenAI-compatible API. The default implementation, `ProxyEngine`
(LiteLLM), ships as the bundled `litellm` plugin
(`plugins/litellm/engine.py`); `sparkrun.proxy` keeps only the shared registry,
contracts and process supervision. SparkRoute is a separately installed plugin,
and any installed plugin can register another implementation. One word throughout: **gateway** is
the pluggable family, `proxy` is the user-facing command.

Three mechanisms, deliberately separate:

- **Registration** — `proxy/gateway.py:register_gateway(name, feature_flag=,
  loader=)`; `gateway_class(name)` is the one place a name becomes an
  implementation. The registry is **in-process** rather than a SAF extension
  point because an engine is *constructed with arguments* (host, port, master
  key, state dir) rather than resolved as a stateless singleton — the same
  reason `platforms` and `models/kv` stayed in-process. Registration carries a
  **loader**, not the class, so an engine module can import this one without a
  cycle and registering costs nothing at import time. Repeated registration of
  an equal provider is a no-op; anything else claiming that name raises
  `PluginConflictError`. Distinct providers need distinct names.
  litellm registers from its bundled plugin's `register(v)`, which is on by
  default (no loading gate), so `proxy` resolves to *something* without any
  installed plugin.
- **Availability** — `gateway.<name>` feature flag, under the umbrella
  `gateway` flag (off → every `gateway.*` resolves off). `gateway.litellm` is
  declared in the litellm plugin's manifest and defaults on for **every**
  channel. SparkRoute is not bundled: installing its plugin brings its
  `gateway.sparkroute` flag, off by default, and enabling a flag does not
  install code. Explicit config/env overrides take precedence; see
  `docs/SPARKROUTE.md`.
- **Selection** — exactly one gateway is used at a time, arbitrated in
  `resolve_gateway()`: an explicit name (`proxy.gateway:` in `proxy.yaml`, or
  `--gateway`) must be known *and* enabled; with no name, the default wins when
  enabled, else the single remaining enabled gateway, else
  `AmbiguousGatewayError`. Enabling a second gateway's flag does **not** switch
  to it. The flag registry has **no** notion of mutually-exclusive flags —
  nothing stops a user enabling two, so resolution refuses to guess (mirrors
  `_default_executor_name`).

`api.discovery_snapshot(metadata_only=True)` is the gateway's all-jobs discovery:
no status sweep, still HTTP-probed. `recipe_name` is added in the api layer, not in
`DiscoverySnapshot.to_dict`, because that projection is also the strictly-decoded
`workloads.*` endpoint contract.

"Unregistered" and "disabled" are deliberately distinct errors: a name can be
known to the flag registry while its plugin failed to load, and telling that
user to enable a flag that is already on is a dead end.

**`GatewaySupervisor` (`proxy/_supervisor.py`)** holds everything a gateway
does *as a local process* — spawn, startup grace, SIGTERM/reap/zombie
detection, the `state.yaml` format, 0600/0700 permissions, the auto-discover
sidecar, the insecure-bind warning. `ProxyEngine` subclasses it, so LiteLLM's
argv, environment and config format are all that remain gateway-specific. Two
implementations writing that state format independently would eventually
disagree about it, and the symptom is a proxy nobody can stop.
`GatewayState` is the read-only half, split out so a caller that only needs
"what is running" (the auto-discover daemon, a status probe) doesn't construct
a supervisor whose `gateway_name` is blank.

Capabilities are **declared** rather than branched on by name, which is what
keeps `gateway_class` the only place a name resolves to an implementation:

| Attribute | Default | Why it exists |
|-----------|---------|---------------|
| `supports_autodiscover` | `True` | A gateway owning its own desired state would fight sparkrun's daemon. `start()` warns and disables rather than silently dropping a configured setting. |
| `wants_proxy_config` | `False` | Management paths resolve their engine from the *state file*. A config-driven gateway without `proxy.yaml` computes an **empty** desired state, so `proxy alias add` would delete every deployment it wasn't told about. |
| `data_plane_authenticated` | `False` | The safe assumption. A gateway that authenticates says so, rather than every gateway being trusted to have opted out of the warning by accident. |

`prepare_config(endpoints, aliases, write=)` puts config generation on the
engine: what a gateway's config *is* — a rendering of discovered endpoints, or
a list of desired bindings — is the implementation's business. `write=False`
is not a convenience; a dry run reports which aliases *would* apply, and
answering that from the same code that renders the real config is what keeps
the preview honest.

The model-management surface (`sync_models`, `sync_aliases`,
`query_models`, `register_loaded_model`, `unregister_loaded_model`)
lives on the base **because `api.proxy` resolves an engine from the state
file** — a LiteLLM-only method reached against another running gateway was an
`AttributeError` far from its cause. Unsupported sync hooks raise
`NotImplementedError`; unavailable model queries raise `GatewayQueryError`.
The registration hooks return `None`, meaning
"discovery-driven, do the ordinary endpoint sync", which makes them a true
no-op seam for LiteLLM while giving `proxy load` / `unload` somewhere to hook.

**Gate placement**: `ProxyEngine.start()` is the *one* enforcement point —
bringing a gateway up, checked before `--dry-run` so a dry run can't advertise
a start that would be refused. `stop` / `status` / `models` / `sync` /
`alias_*` and the auto-discover daemon's `_restart_proxy` path are **ungated**:
a proxy started while the flag was on must stay manageable (and stoppable)
after it is turned off, and the daemon keeps driving the engine it was started
with. Same rule `cleanup_cluster_transport` follows for transports. That rule
extends to a *missing* implementation: when the state file names a gateway
whose plugin is not loaded, `_running_engine` falls back to a bare
`GatewaySupervisor` bound to the recorded name rather than raising — state
reading and SIGTERM are gateway-independent, and raising would strand a live
process that nothing could then describe or kill.

**The auto-discover daemon is gateway-neutral.** It is handed `{gateway,
state_dir, interval, removal_grace_sweeps}` and reconciles through
`api.proxy.sync`, which re-resolves the implementation from the state file on
every sweep — so a `proxy start --restart` that swaps gateways is followed
rather than fought. It therefore no longer carries the master key: the
credential belongs to whichever engine the state file names. A previously
healthy endpoint survives `discover_removal_grace_sweeps - 1` consecutive
misses (default 2, `proxy.discover_removal_grace_sweeps`, `1` restores
remove-on-first-miss) — one timed-out probe is not evidence a workload is gone,
and evicting it costs a restart plus a window of 404s for a model that is
serving fine. Identity is `cluster_id` when present, since an address is not
stable across a relaunch.

**`--foreground` follows the gateway, not its child**
(`GatewaySupervisor.supervise_foreground`). LiteLLM applies a model change by
being *replaced*: the daemon's `_restart_proxy` SIGTERMs the gateway and spawns
a new one as the daemon's own child. A foreground parent that `wait()`ed on its
child returned at the first change, and its cleanup stopped the daemon and
erased the replacement's state, leaving a gateway nothing could see or stop.
Under systemd it would restart the whole service on every model change. When
the watched process exits, the state file decides: a replacement recorded,
follow it; `stop_requested`, exit 0; anything else is a crash and exits
non-zero, so `Restart=on-failure` fires. The state alone cannot tell these
apart. `stop()` deliberately keeps the state of a non-child gateway (it does not
block), and `_restart_proxy` has a window where the old PID is dead and the new
one is not yet recorded. So **both write their intent into `state.yaml` before
signalling** (`_mark_state(stop_requested=True)` / `restarting=True`), and the
supervisor waits out a `restarting` window (`REPLACEMENT_WAIT_TIMEOUT`) rather
than reading it as a crash. A failed restart records `restart_failed` (it no
longer clears the state, which now always means a stop). A stop that lands
mid-restart wins. The restart checks before spawning, and
`_commit_replacement` re-checks under `_state_lock` (an flock on a sidecar)
and terminates the replacement if a stop arrived. The lock is required
because an unlocked mark could rewrite the old PID over the new one.

**Under a restart the record belongs to the restart** (issue #348). The
restart read a *missing* record as a stop, so anything that deleted
`state.yaml` in the window between SIGTERM and spawn left the port unserved
with no record. Now `stop()` / `_stop_and_wait` see `restarting` and only mark
`stop_requested` (`_clear_state(unless_restarting=True)`), including when the
old PID is already dead: `_read_pid()` finds nothing live then, which used to
make `proxy stop` a silent no-op the replacement then outran. The restart
decides on its own record (`_restart_outcome`, keyed by `instance_id`, which
survives restarts and changes only on a fresh start): `stop_requested` →
abort and clear; another instance → a `proxy start` took over, touch nothing;
missing → removed from outside, start the replacement anyway. And a
replacement that will not start is retried once on the config it replaced
(`litellm_config.yaml.previous`, a file because the restart may run in the
supervisor a request was handed to), with `restart_rolled_back` turning
the sync into an error, since the change did not land. A digest of the rejected
config (`.rejected`) stops every auto-discover sweep from taking the healthy
gateway down to retry it; a different desired config applies normally, and a
fresh start (or a restart that succeeds) clears it. Three
consequences that are each a lost stop if undone: an aborted restart clears its
own record on **every** abort path (a `restarting` + `stop_requested` record
left behind waits out `REPLACEMENT_WAIT_TIMEOUT` and reads as a crash, which a
unit answers by restarting); `_classify_exit` reads `stop_requested` **before**
`restarting`; and `_finish_foreground` also clears with `unless_restarting`,
since a record it deleted would read to the restart as removed from outside.
`restarting` carries the `restarter`'s identity, so one whose process died
mid-restart stops counting as in flight (`_restart_pending`). Only
state naming a PID the loop supervised is cleared, and cleanup runs with
SIGINT/SIGTERM ignored (`_signals_deferred`) so a second Ctrl-C cannot abort
it halfway. A replacement is followed only when the loop saw `restarting` or
the new record carries the same `supervisor`; otherwise someone else started a
proxy after stopping ours. SparkRoute never restarts its process (it reconciles
over its admin API). From plugin 0.2.1 its foreground start reconciles once the
admin API answers and then calls `supervise_foreground` when the host has it.
`api.proxy._foreground_exit_status` still maps a raw `-SIGTERM` to 0 for
gateways that return `proc.wait()` themselves, because a crash is never SIGTERM.

**Relay handoff: a restart never closes the port** (issue #342,
`proxy/_relay.py`, `GatewaySupervisor._handoff_restart`). A gateway declaring
`restart_handoff` (LiteLLM) runs on a private loopback port behind a
`TcpRelay` that the supervising process owns; a change starts the replacement
beside it, polls `handoff_health_path` on its own port, commits the record,
switches the relay, and drains the old one on a thread (SIGTERM: uvicorn stops
accepting and finishes in-flight responses; SIGKILL after `drain_timeout_s`).
Measured with real LiteLLM: 0/153 refused vs 103/108 with `restart`. Rules that
are each silently wrong if undone:

- **Only the process holding the relay can restart.** Under the relay it is
  always recorded as `controller`, so `_restart_proxy` elsewhere goes through
  the `restart_requested` handshake, and in the supervisor the relay branch
  comes **before** the unit branch: `systemctl restart` would kill the relay.
- **Every mode needs a long-lived process.** Plain `proxy start` spawns
  `python -m sparkrun.proxy.supervise <spec>` detached (spec 0600, holds the
  master key, deleted on read) and waits for it to record a gateway. It gets
  `application_config_path` from `api.proxy`, or the child would resolve the
  default config (in tests, the developer's real one).
- **A rejected replacement costs nothing**: the old gateway never stopped, so
  `_handoff_rejected` only restores `.previous` and writes `.rejected`.
- **`pid` stays the serving gateway**, so stop / status / `_classify_exit` and
  the #348 rules are unchanged; a stop SIGTERMs it and the supervisor exits.
- **A dead relay thread ends the supervisor** (exit 1) rather than holding a
  port that forwards nothing.
- **A restart request is answered, never erased.** `_complete_restart_request`
  clears `restart_requested` only if it is still that request, records the
  answer in a bounded `restart_results` map, and `_commit_replacement` carries
  the handshake keys over. A request landing mid-handoff (sweeps, alias edits)
  used to vanish with its config change already on disk, so it was never served.
  Requesters wait `_restart_request_timeout` (scaled to the handoff, not 45s).
- **The gateway being started is tracked** (`_starting`), so an interrupt or a
  daemon cancel (checked in the handoff's abort) stops it instead of orphaning
  it on its private port; an interrupted handoff resets `restarting`.
- **Detached mode logs per generation**: the supervisor writes `supervisor.log`
  and each gateway gets a freshly rotated `litellm.log` (#343). Under a unit or
  `--foreground` output stays on the journal/terminal. A detached start waits
  for `service_ready`, written once auto-discover is up, and passes its relay
  decision to the child through `SPARKRUN_GATEWAY_HANDOFF`.
- The relay resolves the bind family (`"::"` binds dual-stack), propagates a
  reset on either side to the other (a gateway must learn its client left, or
  a drain waits out its timeout), and stops processes through their `Popen`,
  never a raw PID. Its listener accepts into the backlog from bind, so clients
  connecting during the first cold start wait rather than being refused.
- `SPARKRUN_GATEWAY_HANDOFF` overrides `gateways.<name>.handoff` because it
  reaches child processes; conftest sets it to `restart` (fake gateway commands
  never answer a health check) and tests opt in with `relay_handoff`.

LiteLLM's launch also pins `uvx --python ">=3.10,<3.14"` (`LITELLM_PYTHON`):
the pinned release's uvloop cannot import on 3.14 and uvx picks uv's newest.

**State from a previous boot names no process** (`_from_previous_boot`).
`state.yaml` is on disk, so it survives a crash. After a reboot its PID is
easily reused, and `kill(pid, 0)` would make the boot-started unit refuse to
start and `proxy stop` signal a stranger. Records carry `boot_id`; one from
another boot reads as not running. Records without it keep their old meaning.

**Foreground supervision holds no host reservation.** `proxy start` runs under
`operation_boundary(mutation=True)`, which for a flagless start reserves the
default cluster's hosts in `operations.sqlite3`. `supervise_foreground` calls
`coordination.release_reservations()` first: the start stays guarded, but a
proxy supervised for days (the systemd unit) had refused every `run` on those
hosts with `ResourceBusy`. The daemon backend releases before `wait_gateway`
for the same reason. `proxy stop` reserves nothing (it touches no cluster
host), or it would collide with the proxy it stops.

**Restarts from outside the unit go through it** (`ProxyEngine._restart_proxy`).
`proxy alias add`, `sync` and load/unload restart LiteLLM from the user's
shell. Spawning the replacement there would put it outside the unit's cgroup
and drop the record. So when the state names a unit and the current process
is not the supervised one, the restart is `systemctl restart` plus a wait
(`UNIT_RESTART_TIMEOUT`) for the new PID. Inside the unit, the daemon spawns
directly and carries the record over.

**Discovery scope** (`api.proxy.resolve_discovery_scope`, first hit wins):
`--hosts`/`--hosts-file` (one invocation) → `--cluster` (saved as
`proxy.cluster`) → saved `proxy.cluster` → the default cluster → `config.yaml`
`cluster.hosts` → metadata-only. `proxy.cluster` is written **only** for an
explicit `--cluster`. The default is resolved at every start so `cluster
set-default` is followed, which is what keeps a systemd unit flagless. Before
this, discovery skipped the default cluster entirely and applied a cluster's SSH
user only for an explicit `--cluster`. A chosen cluster contributes its whole
definition (`cluster_def` reaches `api.status`, and the daemon re-resolves it
by name). A dangling saved cluster warns and falls through rather than failing,
because a proxy starting at boot should come up. An unknown *explicit*
`--cluster` fails before anything is saved. `ProxyStartResult.discovery`
carries the deciding layer for the `Discovery:` line.

**`proxy systemd`** (`proxy/_systemd.py` primitives → `api/proxy/_service.py` →
`cli/_proxy_systemd.py`). The unit runs `proxy start --foreground` with no
flags, so it serves whatever `proxy.yaml` says at each start and is never
rewritten for a setting change.

- **Scopes.** System (default) is `/etc/systemd/system`, `User=<you>`, and starts
  at boot regardless of logins. `--user` starts at boot only while logind
  lingering is on, which can be switched off later.
- **Naming.** `sparkrun-proxy.service`, or `sparkrun-proxy-<user>.service` when
  the plain name belongs to another user. Nothing records which was chosen:
  lookup checks exactly those two and takes the first whose `User=` is the
  caller and whose profile marker matches, so no record can drift. A unit
  named for you but owned by someone else is never yours.
- **Sudoers grant.** It allows exactly `start` / `stop` / `restart` of that one
  unit, with an absolute `systemctl` path and no wildcards, checked with
  `visudo -cf` before the move. With it, `proxy start` / `stop` /
  `start --restart` route through the unit without a prompt, so systemd's
  state stays truthful. The sudoers file is named after the unit *stem*: sudo
  silently skips `sudoers.d` names containing `.`.
- **Hooking `proxy start` / `stop`.** `proxy start` delegates when a unit is
  installed. It never delegates for `--foreground` or inside the supervised
  process (`SPARKRUN_PROXY_SUPERVISOR` is set): that is what the unit itself
  runs, and delegating there would recurse. Settings given to a delegated
  start are saved first, which is how the unit picks them up. `proxy stop`
  goes through the unit named in the state's `supervisor` record, falling back
  to SIGTERM, which the supervisor reads as a clean stop.
- **Probing the grant.** `/etc/sudoers.d` is root-only, so `status` asks
  `sudo -n -l <exact argv>` whether the grant works instead of stat'ing it.
- **The unit's binary.** `ExecStart` is the sparkrun the user actually ran
  (`sys.argv[0]`), not the first on PATH, which can be an older install
  without the supervision above.
- **Tests.** conftest points `SYSTEM_UNIT_DIR` / `user_unit_dir` at sandbox
  dirs. Otherwise a developer with the real unit installed would have the
  suite start and stop it.

**Gateway-specific settings are namespaced** under `gateways.<name>` in
`proxy.yaml` (`ProxyConfig.gateway_settings(name)`): a top-level key reads as
applying to whichever gateway runs. LiteLLM emits
`gateways.litellm.router_settings` verbatim, and a change to it alone restarts
the proxy, since LiteLLM reads it only at startup. SparkRoute owns
`gateways.sparkroute`, including its binding and discovery catalogs. Its plugin
reads only that namespace and merges generated-state changes under the shared
proxy lock. Legacy locations are not read or migrated. Keep plugin-specific
schema and persistence in the plugin rather than adding SparkRoute accessors to core.

**`proxy.yaml` has two writers** — the daemon and any `sparkrun proxy` command
— so `ProxyConfig.save()` locks a stable sidecar, re-reads, and merges only the
sections *that instance* modified; a whole-document save silently discards the
other's change. An alias removal is recorded as an explicit deletion, because
"not in my copy" is not an instruction to delete a document this instance never
saw. Locking goes through `utils.fs.file_lock` (msvcrt on Windows, flock
elsewhere) and writes through `utils.fs.atomic_private_write`, so neither
module imports `fcntl` itself. **A save never merges into a document it could
not parse** (`_read(strict=True)`): writing only the pending keys back over a
typo'd file would erase the bind host and master key, and the next start would
listen on every interface unauthenticated. The daemon's sweep logs that error
and retries; plain reads still degrade to defaults.

`api/proxy/` is the console-free facade (mirrors `api/tailscale/`): `start`,
`stop`, `status`, `models`, `sync`, `register_loaded_model` /
`unregister_loaded_model`, `add_alias` / `remove_alias` / `list_aliases`, plus
`resolve_gateway` / `list_gateways`. `cli/_proxy.py` is a renderer over it, and
the desktop sidecar calls it directly. `ProxyUnsupported` is the "this gateway
has no such capability" *answer*, distinct from a failure. `ProxyUpdateFailed`
wraps `GatewayOperationError` (of which `ProxyRestartError` is the LiteLLM
member) — a base every gateway's management failures derive from, so `sync`
translates one exception type instead of catching bare `RuntimeError` and
reporting an unrelated engine bug as a routine update failure. The state file
records `gateway`, so management paths bind to *what is running* rather than to
what is currently configured. Layering: `cli → api.proxy → sparkrun.proxy →
{core, orchestration}`; `sparkrun.proxy` imports of `api` stay deferred
(`proxy.discovery` imports `sparkrun.api`, so module-level would be circular).

Two declarative seams a gateway consumes, both deliberately **outside** the
workload's identity (`derive_recipe_fingerprint`) — describing what a
deployment can do must not change what it *is*, or declaring a capability on a
running deployment would force it to be re-admitted:

- `RuntimePlugin.native_protocols(recipe)` — API dialects served natively, most
  preferred first. **Fail-closed** (base returns `["openai"]`): a protocol
  selects the upstream URL, headers, parser, streaming framing, error
  vocabulary and retry classification, so under-claiming costs a translation
  while over-claiming sends wrong-shaped bytes to a server that cannot parse
  them. A runtime that gained a dialect at some version must gate on the
  recipe's resolved container tag, not on the runtime name.
- Recipe `capabilities:` / `unsupported_capabilities:` — declared in
  `_KNOWN_KEYS` and parsed as real attributes precisely so they stay out of
  `runtime_config` (which would put them in the fingerprint *and* the serve
  command). sparkrun never infers them; nothing in a recipe reveals them.

`RunOptions.owner` tags the component that launched a workload (persisted to
job metadata, omitted when unset) so an automated supervisor can tell its own
jobs from identically-configured ones a human started, and refuse to tear the
latter down. `RunPlan.recipe_fingerprint` is derived in `api.plan` and threaded
through `launch_inference` to **all three** `save_job_metadata` call sites —
each rewrites the file wholesale, so a site that forgot would erase it a phase
later. It must be pre-launch: `launch_inference` folds the platform flags
(`resolve_platform_runtime_flags`) into `recipe.defaults`, keyed off the placed
hosts' hardware, *before* metadata is
saved, so a digest taken inside the launcher is placement-dependent and the
caller that later matches on it can never reproduce the value.

### SSH Access Bootstrap (`api/setup/`)

Every setup phase — CX7 detection, shared-cache detection, the mesh itself —
assumes passwordless control→host SSH. `api/setup/` is the console-free layer
that *establishes* that, and it is the first piece of the wizard written to be
GUI-drivable (the desktop app's sidecar can call it directly instead of
shelling out to a terminal wizard).

| Function                          | Purpose                                                                              |
|-----------------------------------|--------------------------------------------------------------------------------------|
| `probe_ssh_access`                | `BatchMode=yes` reachability sweep → `SshProbe` per host                              |
| `ensure_local_key`                | Find an existing identity, else generate `~/.ssh/sparkrun_ed25519`                    |
| `install_public_key_interactive`  | Install the pubkey on one host via password auth                                      |
| `mesh_ssh_keys_native`            | host↔host key mesh with **no local shell**                                            |

**Everything here runs on a bare Windows control machine.** The only external
binaries are `ssh` and `ssh-keygen` (Windows 10+ ships both); there is no
`bash`, no paramiko. Two design rules follow from that and should not be
relaxed:

- **Key material travels over stdin, never argv.** Scripts are generated with
  the key embedded (single-quoted, or a quoted heredoc for the mesh) and piped
  to `bash -s`, so nothing depends on the *local* platform's command-line
  quoting — the difference between working and mangling a key on Windows.
- **`probe_ssh_access` adds `StrictHostKeyChecking=accept-new`.** `build_ssh_cmd`
  already forces `BatchMode=yes`; with the stock `ask` policy a first-contact
  host fails host-key verification and would be misreported as *unreachable*
  rather than merely unknown.

`SshProbe` distinguishes **auth failure** (host answered, rejected us → a
bootstrap candidate), **host-key failure** (changed key → operator must resolve;
never auto-fixed), and **unreachable** (network/sshd). Only the first is
offered a key install. The install's exit code is treated as a hint —
success is confirmed by re-probing, which is the only trustworthy signal.

**A changed host key is the operator's call, asked, never assumed**
(`api/setup/_host_keys.py`). A re-imaged Spark and a man-in-the-middle look the
same, so `find_changed_host_keys` only *reports* (per key type: recorded vs
presented SHA256), and `replace_host_key(host, fingerprint)` re-scans and writes
only if the host still presents the approved fingerprint. **It changes exactly
one thing**: the recorded key of the approved type under the exact name ssh
checks. That is why `known_hosts` is parsed and rewritten in Python (plain,
hashed `|1|salt|hmac` and pattern entries, ssh's negation rule) instead of
`ssh-keygen -R`. That command drops *every* type for the host, and re-adding
what the host presents would trust keys nobody looked at: a MITM that cannot
fake the ed25519 key the operator checked could still answer the rsa scan. It
also deletes wildcard and multi-name lines covering other hosts. So:
- a line naming several hosts only loses the one name;
- a stale key that comes from a wildcard entry is refused;
- `@revoked` keys are refused;
- unapproved new types are left for ssh's `accept-new`;
- the scan reads only lines for the scanned host (`--` before it);
- names with `*?!,` are never written;
- a host reached through `ProxyJump` / `ProxyCommand` is not scanned (a direct
  keyscan could reach a different machine at that address).

Matching follows OpenSSH, not `fnmatch`: patterns have only `*` and `?` (`[` is
literal, as in `[10.0.0.*]:2222`), and a matching `!` vetoes the line. Lines are
split on any whitespace (a tab-separated stale key otherwise survives beside the
new one, and since ssh accepts *any* matching key, nothing would ever report it).
A pattern on the same line as the exact name counts as a wildcard, so that line is
refused rather than trimmed to the pattern. Bytes elsewhere in the file survive
the rewrite (surrogateescape).

Writes are atomic, LF-only, mode-preserving, through a symlink, under
`~/.ssh/.known_hosts.sparkrun.lock`, the lock `known_hosts_refresh.sh` also takes.
A multi-type replace backs up once (`backup=` on the first call only), so `.old`
is the file as it was before that host. Scope is
the first `UserKnownHostsFile` as `ssh -G` resolves it (`HostName` / `Port`
→ `[host]:port` / `HostKeyAlias` / `HashKnownHosts`); host-to-host entries are
`known_hosts_refresh.sh`'s, and a stale key in a second user file or the global
file is not found. The CLI (`_resolve_changed_host_keys`) asks **once per host**
`[y/N]` listing every changed type. `--yes` and a non-terminal never accept, they
print `ssh-keygen -R`. Answers are remembered per process (`_host_key_answers`),
so the wizard's gate, its mesh step and a CX7 re-mesh do not ask twice, and `yes`
is threaded into `_run_ssh_mesh`. It runs in the access gate (wizard, native
mesh) and in `_run_ssh_mesh` just before the script, *after* control-key
resolution, so a broken `ssh.key` still fails before anything runs. Both functions
are daemon ops (`setup.find_changed_host_keys` read, `setup.replace_host_key`
admin). Detection is advisory and never fails setup (an uncheckable host is
reported by ssh on the next connection). Tests: `conftest.unanswered_host_key_scans`
stubs only `_scan` (the network half) and resets the answers; `ssh-keyscan` is on
the I/O guard's list; fixtures pin `HashKnownHosts=no` because Ubuntu's system
`ssh_config` turns it on.

**CLI wiring** (`cli/_setup/_ssh.py`): `_ensure_ssh_access` is the wizard's gate
(prints, prompts, persists a generated key as `ssh.key`); `_default_ssh_user`
replaces the old `os.environ.get("USER", "root")` — POSIX-only, so on Windows it
made every first connection as `root`. `_run_ssh_mesh` prefers
`scripts/mesh_ssh_keys.sh` and falls back to `mesh_ssh_keys_native` when local
`bash` is absent. The wizard runs the gate **once**, after the cluster-name and
SSH-username prompts and before any other probe. `setup ssh` runs it only on the
native path (which needs key auth from its first connection; the script
bootstraps with passwords), with `offer_user_change=False`: `setup ssh` does not
persist a user, so a corrected one would mesh as a user later commands never use.

**The mesh authorizes the key sparkrun connects with, not one it picks.**
`api.setup.resolve_control_key` (console-free; the CLI's `_resolve_control_key`
only renders it, and the daemon exposes it as `setup.resolve_control_key`, so a
GUI-driven setup picks the same key) resolves what ssh will *offer*: `ssh.key`,
authoritative (a `.pem` without `.pub` is derived via `ssh-keygen -y`, never
substituted or overwritten) → `orchestration.ssh.offered_identities` (honours an
ssh-config `IdentityFile`, which also suppresses the defaults) → stock identities
→ generated `sparkrun_ed25519`, recorded as `ssh.key` (failure to record is
fatal). **Read ssh's effective config through `effective_ssh_config`**, which
runs `ssh -G` with `build_ssh_cmd`'s exact argv: a bare `ssh -G user@host`
ignores `ssh.key` and `ssh.options` (`-F`, `-o IdentityFile=…`) and so answers a
different question. (`_ssh_diagnose.find_local_public_key`,
`_ssh_rotation._connection` and `orchestration/_ssh_identity.resolve_ssh_user`
still parse `ssh -G` themselves.) The resolved key is passed to
`mesh_ssh_keys.sh` as `SPARKRUN_CONTROL_PUBKEY` / `SPARKRUN_CONTROL_KEY` and
installed on every host, same user or not. ssh drops its default identities once
`-i` names an existing file, so the script's old choice (nothing for the same
user, an `ssh -G` stock key otherwise) left `ssh user@host` working while every
sparkrun command got "Permission denied (publickey)" until the wizard ran. After
the mesh, `_verify_control_access` connects with the configured user, key and
options and **fails** the mesh on refusal, naming the key; it runs even with
`--no-discover-ips`.

**known_hosts refresh** (`networking.distribute_host_keys` →
`scripts/known_hosts_refresh.sh`) must **replace**, never append. ssh accepts a
host when *any* recorded key matches, so the old append-only keyscan hid a
changed host key (re-imaged Spark) while keeping the stale one trusted, and —
`-H` salts every hash, so `sort -u` never deduped — grew the file every run.
Per target it compares scanned vs `ssh-keygen -F`: a recorded key whose *type*
the host now presents differently is `ssh-keygen -R`'d and reported as
replaced, *even when nothing is missing* (the old code left hosts holding both).
One concurrent `ssh-keyscan` call for all targets, because a sequential loop
paid 5s per unreachable address and the control machine never reaches CX7
fabric IPs (`setup ssh` passes `local_ips=` the control-reachable set). Targets
are lowercased (`ssh-keyscan` prints hostnames that way) and charset-validated
(they include addresses parsed from remote output). "+ this machine" is claimed
only when something was actually registered locally.

> Note: other `os.environ.get("USER", "root")` call sites remain outside setup
> (`cli/_common.py`, `orchestration/primitives.py:is_local_user`,
> `orchestration/distribution.py`, `core/launcher.py`). They affect *launch-time*
> cross-user decisions and are still POSIX-only.

### Recipe System

Recipes are YAML files with fields: `model`, `runtime`, `container`, `containers`, `command`, `defaults`, `env`,
`metadata`, `min_nodes`, `max_nodes`. A plugin may also own additional top-level keys (see Plugin-Owned Recipe Items
above). The `Recipe` class (`core/recipe.py`) uses SAF `Variables` for config chain resolution —
CLI overrides → recipe defaults → runtime defaults.

Recipe resolution: CLI → `find_recipe()` (module-level function in `core/recipe.py`) → searches bundled recipes, local
`./recipes/`, user config recipes, and git-cloned registries.

A recipe revived from job metadata or the registry cache restores `pre_exec` from
`_raw` when it has `mods`: the saved entries are a past launch's mod injections
(with that launch's cache paths), and keeping them injected the mods twice.

Two recipe format versions exist: v1 (eugr-style, auto-detected by `recipe_version: "1"` or presence of `build_args`/
`mods`) and v2 (sparkrun native). vLLM recipes are resolved to either `vllm-ray` (if Ray hints are present) or
`vllm-distributed` (default). See `RECIPES.md` for the full specification.

### Recipe `include:` and `overrides:` (`core/recipe_include.py`, `core/recipe_overrides.py`)

**`include:` is resolved at load, into one merged recipe.** `Recipe.load` merges
the chain before constructing, so fingerprint, intent, validation and a
flattened `export` all see an ordinary recipe. `Recipe(data)` with an unresolved
`include` **raises**: silently dropping the base is the failure mode. What
survives separately is provenance (`recipe.include_chain`), for two consumers:

- **Trust** (`launcher._include_chain_trusted`): the chain is as trusted as its
  least trusted registry base, so a local wrapper cannot launder a third-party
  recipe's hooks. Sibling includes share the includer's source.
- **Mods**: an unscoped mod inherited from an `@registry` base is rewritten to
  `@registry/<mod>`, because mods resolve next to the recipe being *launched*.

A base in a foreign recipe format (`@lil/<Entry>`, or a sibling a format claims)
goes through the same `_load_foreign_format` dispatch as `Recipe.load`: translated,
validated by the format, trust-gated, and refused when the format is unavailable.
Merging it as raw YAML would launch a recipe nobody wrote. `offline` is threaded
through (`listing_view` passes `True`).

Sibling references take no path separators. They are refused outright
(`allow_local_includes=False`) for URL-fetched and catalog-imported recipes, whose
"directory" is a cache of other people's files. Listing (`recipe_summary`,
`is_recipe_file`) resolves **sibling includes only** through `listing_view`: a
catalog scan must never reach the registry manager, which can clone.

**`overrides:` mutate effective values; identity reads declared ones.**
`apply_recipe_override_layers` (called once, from `api.plan`, before the intent,
fingerprint and placement) writes matched layers into `recipe.defaults` / `env` /
`container`, so every consumer sees them unchanged. First it snapshots the
declared values (`declared_defaults` / `declared_env` / `declared_container`,
also serialized). `generate_intent_id` and `derive_recipe_fingerprint` read the
snapshot (`build_config_chain(declared=True)`), because `stop` / `logs` /
`--ensure` recompute them from a freshly loaded recipe that never had overrides
applied. For the same reason layers may not set `port` / `served_model_name` /
parallelism, and `when.config` predicates read the *declared* chain: overrides
cannot feed each other.

Three more rules that fail silently if broken:

- **CLI writes are recorded, not re-derived.** `-e`, `-o env.*` and `--image`
  write straight into `recipe.env` / `recipe.container` *before* planning, so
  `apply_recipe_overrides` / `apply_env_overrides` record them
  (`_cli_env_keys`, `_cli_image`) and matched layers skip them. `-o` serve keys
  need nothing: they are a higher config-chain layer.
- **A launch never spans a hardware split.** Launch-wide layers have one value,
  so `api/_run.py:_place_with_overrides` partitions candidates
  (`partition_hosts_by_hardware`) and places within one agreeing group. **The
  scheduler picks**: a probe placement over all candidates with the declared
  config orders the groups (rank 0's group first), then the rest in cluster order
  on no-fit. All passes share **one** status sweep (`resolve_effective_hosts(
  status_snapshot=…)`), which keeps plan's one-sweep property. `RunPlan.candidate_hosts`
  stays the whole cluster (cluster-id derivation, eviction). Only a pinned
  `layout:` across a split still raises (`OverrideConflictError` → `SparkrunError`).
- **Unknown selector or operator → no match + warning**
  (`override-unknown-selector`). Registries version independently, and "matched
  because we couldn't tell" applies tuning to the wrong launch.

Hardware facts (`CUTE_DSL_ARCH`, allocator env) belong to the platform tier,
not to overrides. See Platform default tiers above.

`recipe_overrides.unevaluable_reasons` is the single answer to "can this sparkrun
evaluate this entry?"; the launch and `recipe validate` both use it, so validation
reports exactly what a launch would skip.

**`export recipe --realize`** (`api/_realize.py:realize_recipe`) is `api.plan` plus
`to_dict(effective=True)`: matched layers and CLI serve overrides are baked in and the
`overrides:` block is dropped, so launching the file on the same hardware renders the
same serve command. Three details that are easy to break:

- **The plan is forced non-dry.** A dry-run plan skips `_observe_plan_hardware`, so it
  would realize against inventory or platform assumptions rather than the hosts. Planning
  is still read-only (a probe plus a status sweep).
- **Selector-only defaults are dropped** (`launcher.selector_only_config_keys`).
  `report_unmapped_config_keys` treats `when.config` keys as consumed, but once the overrides
  are gone nothing reads them, and the realized recipe would warn at every launch. A key
  given on the CLI is kept.
- **Platform tiers are not baked in.** They are the platform's to apply at launch, and a
  realized recipe restating them would trip `restated-platform-env`.
  `metadata.realized_for` records the platform, accelerator and node count (no host names;
  `metadata` is outside the fingerprint).

**Pinning** (`api/_pin.py`, on by default, `--no-pin` off) has two sources, and the difference
is the point. **Online** asks what the references name *now*: `containers/digest.py:resolve_registry_digest`
(OCI API, bearer challenge, anonymous or inline `~/.docker/config.json` auth, no credential
helpers) and `models/revision.py:resolve_hub_commit` (through `hub_metadata_call`).
**Offline** (`--offline`) asks what the cluster *holds*: `resolve_host_digest` and
`resolve_cached_commit` over SSH. This is the seam a future `run --offline` should reuse.
Four details that fail silently if broken:

- **The builder decides which image is pinned** (`BuilderPlugin.pull_ref`, side-effect free).
  eugr's pull-first choice is one pure function, `_select_image`, called by both `prepare()`
  and `pull_ref`, so they cannot disagree. `tests/test_pinning.py` has a drift guard comparing
  them. `None` means a local build: pinning refuses rather than keep a mutable tag.
- **A `docker load`ed image has no `RepoDigests`**, only its image id. sparkrun's push and
  delegated modes produce exactly that, so offline matches digestless hosts by image id to a
  holder that has one (usually the control machine). Hosts that each record a digest agree
  by digest instead, since image ids vary across storage drivers.
- **Hosts must agree.** A mismatch (different builds, different cached commits) raises. The
  control-machine cache is a fallback only for hosts *missing* the model
  (`RevisionResolutionError.missing`), never for a disagreement.
- **Pins are the manifest digest** the registry serves for the tag (the index for multi-arch),
  which is what `docker pull repo@sha256:` resolves per platform.

### Recipe Validation (`core/validation.py`)

The single aggregator behind `sparkrun recipe validate`, and — through
`validate_for_launch` — behind what `run` / `benchmark` / `proxy launch` print
and refuse, so the four cannot drift.

Three severities, separated by one question: *if this recipe runs on a cluster
that isn't the author's — or on a later sparkrun — does it break or behave
differently?* **Errors** are things sparkrun cannot honor (always fatal).
**Warnings** are yes. **Suggestions** are no: it works as written and merely
gives something up, so they are for authors and registry CI and `run` does not
print them at all. Only errors are fatal by default; `--strict` is
`--fail-on warning`.

The **"or on a later sparkrun"** clause is the deprecation axis, added
deliberately rather than filed under suggestions. Read with place alone, a
deprecation answers "no" — it behaves identically everywhere *today* — which
would make `sparkrun run` silent about it. It does **not** add a fourth
severity: `--fail-on` still ranks three.

**Deprecations are collapsed at launch, not downgraded.** `RecipeIssue.deprecation`
is a *display* flag; `summarize_deprecations` replaces every deprecation finding
with one line naming the count and `sparkrun recipe validate <ref>`. The
migration is the author's work and at launch you are usually running someone
else's recipe — three deprecations printed in full is three paragraphs between
you and your logs. It runs **after** `should_fail`, on the display list only, so
`--strict` still fails on a deprecation it described in one line. `run` threads
the reference the user typed (`recipe_ref`) so the suggested command is pasteable.

**Source-shape checks must read `recipe._raw`; they would be silently wrong without
it** — the parsed recipe is lossy exactly where they look:

- `_resolve_brace_escapes` collapses `{{`→`{` in `defaults` **in place** at
  load, so by validation time the evidence is gone from `recipe.defaults`.
  (`command:` is untouched — masking happens inside `render_command`.)
- `Recipe.__init__` **derives** `mode` from the node range (`auto` → `cluster`
  when `min_nodes > 1`). Reporting the deprecated `mode:` key off the parsed
  value would fire on every recipe that correctly uses `min_nodes`/`max_nodes`
  and never wrote `mode` at all — i.e. on exactly what the finding advises.

Scalar `pre_exec`, `post_exec`, and `post_commands` values are normalized into
one-item lists, preserving multiline shell state. `scalar-hook-command-list`
reads `_raw` to suggest wrapping the whole block in a list (`- |`). The
`dangling-line-continuation` suggestion advises removing an unmatched terminal
backslash from `command:`; flag injection tolerates it while preserving escaped
literal backslashes. These are suggestions, not deprecations: normal launch and
`--strict` permit them, while `--fail-on suggestion` enforces authoring cleanup.

**Deprecation notices belong here, not at their point of use.** Two of them
previously lived only as a `logger.warning` on a path `recipe validate` never
takes: one inside `render_command` (reached only by an actual launch) and one
inside `EugrVllmRayRuntime.prepare` (reached only *after* image distribution).
So the command whose entire job is to report what is wrong with a recipe was
silent while `sparkrun run` was not. Both are now findings; the original sites
keep a `debug` line.

Catalogue notes worth knowing before adding a check:

- **A finding that fires on correct recipes is how a report teaches people to
  skim it.** `_CONSUMED_RUNTIME_CONFIG_KEYS` exists solely for this:
  `build_args` at the top level is the *v1 spelling* and is read by name, so
  without the allowlist `unknown-top-level-key` would fire on every v1 recipe
  ever published. New `runtime_config.get()` call sites must join that list.
  `implicit-builder` is the same lesson measured: it reported all 47 registry
  recipes with an inferred builder until it stopped reporting the 40 inferred
  from a **first-party** `ghcr.io/spark-arena/` image. The concern is "sparkrun
  guessed about an artifact it does not control"; for its own images sparkrun
  owns both the image and the rule, so keeping them in step is its job.
- **`mods` is not a builder signal**, and `resolve_builder` (the catalog peer of
  the resolver chain, feeding `sparkrun list` / `api.search_recipes`) thought it
  was. The two disagreed in *both* directions — the display path counted `mods`
  (so a v2 recipe with `mods:` and an ordinary container was listed as
  `builder: eugr` while resolving to no builder at all) and missed the
  `container:` prefix (so a recipe that really does get an eugr build was listed
  as having none). They now share `_has_eugr_signal`, with a test asserting they
  agree rather than trusting the helper. A catalog that disagrees with the
  launch about what will be built is worse than one that says nothing, because
  it is read as an answer.
- **`EUGR_CONTAINER_PREFIX` is narrower than `FIRST_PARTY_CONTAINER_PREFIX` on
  purpose.** Being first-party does not make an image an eugr build
  (`dgx-spark-sglang` is neither), so the *inference* stays pinned to the
  `dgx-vllm-eugr-nightly*` families while the *advice* is suppressed for the
  whole org. Widening the inference would change what gets built for recipes
  that never asked for it. `core` cannot import `builders`, so the eugr prefix
  is spelled twice and drift-guarded by a test.
- **A finding names the signal it actually found**, not the catalogue of
  signals it might have. A list reads as a guess and sends the reader to the
  wrong entry — which is exactly how a recipe flagged for its `container:` was
  diagnosed as having been flagged for its `mods:`.
- **`misplaced-config-key` vs `unmapped-config-key`.** The latter
  (`launcher.report_unmapped_config_keys`) reads `defaults` and `-o` overrides —
  precisely the set an absorbed *top-level* key is not in. Nothing reported that
  shape before: `max_model_len: 8192` at the top level lands in `runtime_config`,
  which nothing consumes generically, and the rendered command shows nothing
  missing.
- **The two cache-env findings are opposite on purpose.** `get_extra_env()`
  (`HF_HOME`/`HF_HUB_CACHE`) is merged **last** so a recipe setting them is
  *discarded* (`overridden-cache-env`); the runtime-cache tier
  (`XDG_CACHE_HOME`) is merged **first** so a recipe setting it *wins* and the
  compile caches land off the mount (`managed-cache-env`). Same-looking
  mistake, opposite outcome, opposite advice.
- **`hardcoded-serve-flag` and `restated-model-arg` are mirror images.** The
  first is about values sparkrun *reads* from the config chain, the second
  about values it *writes* into the command. Both are suggestions for the same
  reason — the rendered command serves exactly what it says, identically
  everywhere — but the mechanisms defeated differ, so the advice does too.
  `recipe.model` is rewritten mid-launch by three mechanisms that all reach the
  command only through `{model}`: `resolved_model_path` (which also sets
  `_skip_model_distribution`), an absolute `model:`, and a pre-synced GGUF
  (whose raw value still carries the `:quant` suffix no runtime parses). None
  is the author's to control. Measured: 39 of the 118 cached registry recipes
  with a `command:` restate the id, and the id appears **nowhere else** in any
  of them — which is why matching is whole-token and never substring.
- **`restated-managed-path` reads `command:`, the hook lists and `defaults:`
  values, but deliberately not `env:`.** `env` already has two dedicated checks
  whose subject is a recipe touching sparkrun's cache wiring; a third message
  about the same assignment is the noise this catalogue exists to avoid.
  `_`-prefixed defaults are excluded for the same reason —
  `internal-config-key` owns that line and says strictly more.
- **`internal-config-key` fills a hole `_is_internal_config_key` left.** That
  helper excludes `_`-prefixed keys from the unmapped-key report — correctly,
  since they *are* consumed — which left a recipe **declaring** one
  (`_gguf_model_path`, `_mmproj_path`) with no diagnostic at all. The injected
  value outranks `defaults`, so the literal is normally dead; it wins under
  `--dry-run` (the command you review is not the one that runs), for pre-placed
  weights, and when the GGUF was not pre-synced here. Warning, not error: a
  requirement sparkrun's resolution cannot express is a reason to keep the key.
- **`deprecated-recipe-name` is a deprecation for something already inert.**
  `name:` is the v1 spelling; `Recipe.__init__` assigns the filename stem
  unconditionally (the `data.get("name", …)` beside it is commented out), so a
  declared name is *discarded on load* rather than merely scheduled to stop
  working — which is worth saying plainly, since a recipe that names itself one
  thing and resolves as another is only visible by listing it. It must read
  `_raw` (the parsed attribute is never the declared value — the `mode:` trap)
  via `getattr`, since `__setstate__` does not restore `_raw` and a recipe
  revived from the registry cache has no attribute at all. Gated on **not** v1,
  the same way the brace escape is: every v1 recipe in the cached corpus
  declares one and already carries `deprecated-recipe-format`, whose migration
  subsumes it; three v2 recipes declare one, which is the population this is
  for. Note the test fixtures had to drop `name:` too — `conftest`'s v2
  samples and `test_cli`'s carried it, which is how widely the v1 idiom had
  spread.
- **`inline-script` names tools, never shape.** A recipe carrying a program —
  a heredoc'd patch script, `sed -i` over the installed package, a launch-time
  `pip install` — is building an image at launch, out of a string. It offers
  **two peer remedies** rather than steering to one: publish a custom
  container image (once, at build time, by the tooling built for it — right
  when the change is stable or expensive, and costs a registry to publish to)
  or add a `mods:` entry (travels with the recipe, needs no build
  infrastructure — right when publishing is impractical or the change is small
  and recipe-specific). A mod still runs per node per launch; that cost is
  inherent to patching at runtime and is deliberately *not* the finding's
  argument. What both buy is that the script becomes a **file**: reviewable on
  its own, and never passed through the placeholder renderer. That second half
  is sparkrun-specific rather than stylistic, because the homes render
  differently and only the file forms leave the script alone. `command:` goes
  through `render_command`, whose escape mode is inferred *from the template*
  (`uses_brace_escapes`), so an embedded program must double every literal
  brace and drags the whole template into v1 escape mode — one missed brace
  mis-renders it silently. A `pre_exec` string goes through
  `render_hook_command`, which does not collapse `{{` but still substitutes
  `{name}`, so a program is exposed to a collision with any config key it
  spells. A mod's `run.sh`, and anything baked into the image, is never
  rendered at all. Shape
  is deliberately *not* a signal: the corpus clusters at 10–19 command lines
  with nothing over 40, so a line-count threshold would report the recipes with
  the most flags rather than the ones carrying code. Every signal measures zero
  across the corpus except `pip install` (2 recipes), which is why the check
  can afford to be broad. Suggestion, because an inline patch runs identically
  everywhere — what is lost is reviewability, not portability. It reads
  `defaults:` values too (a default reaches the command through its
  placeholder, so a program can be written one remove away), but with
  `site-packages` withheld there: every other signal names a *verb*, which is
  unambiguous wherever it appears, while that one names a *location* — the
  target of a write in a command, but as likely a plain path in
  `defaults.chat_template`.
- **`hardcoded-rendezvous-flag`'s flag list is the runtime's own**
  (`RuntimePlugin.managed_rendezvous_flags`), with **no shared core** even
  where two runtimes spell a flag identically. Which flags coordinate a launch
  is a property of the engine — Atlas says `--rank`/`--world-size` where vLLM
  says `--node-rank`/`--nnodes`, llama.cpp dials workers with `--rpc`, and
  `vllm-ray` (Ray) and `trtllm` (`mpirun -H`) rendezvous outside the serve
  command and so declare nothing. Declaring nothing is the base default and
  disables the check, which is what an out-of-tree runtime built against an
  older base class gets. It is a **warning** because the *single-node*
  direction breaks: these flags are appended unconditionally by
  `generate_node_command` (none of the `reconcile_flag_in_command` guarding
  that `--served-model-name` and `--distributed-executor-backend` get), so
  multi-node merely emits them twice and argparse drops the recipe's — but
  under `world_nodes <= 1` sparkrun appends *nothing*, and the recipe's
  `--nnodes 2` plus the author's head IP survive verbatim into a launch that
  rendezvouses with a host that is not there, or trips sglang's
  `(tp*pp) % nnodes == 0` assert before binding a port (issue #284).
  `--data-parallel-size` and sglang's `--dp-size` are excluded: they are
  injected only when the template did not supply them, so writing them is a
  supported choice rather than a collision.
- Every check runs through `_safe`, so a check that trips over an unexpected
  recipe shape costs its own finding and nothing else — it must not be able to
  block a launch it was only meant to describe.

### Registry System

The `RegistryManager` (`core/registry.py`) tracks recipe collections from remote git repos using sparse checkouts.
Registries are stored in `~/.config/sparkrun/registries.yaml`; cached clones live under `~/.cache/sparkrun/registries/`.

**Registry assets** — recipes, benchmark profiles, tuning configs and mods are all "a named file under a per-registry
subdirectory", so the shape is data, not four code paths. `RegistryAsset` (`RECIPE_ASSET`, `BENCHMARK_ASSET`,
`TUNING_ASSET`, `MODS_ASSET`) names the subpath field, whether the scan recurses, and the extension precedence; the
generic machinery hangs off it:

| Function                   | Role                                                                                     |
|----------------------------|------------------------------------------------------------------------------------------|
| `_iter_registries`         | the one enabled / visibility / name filter (every scan routes through it)                  |
| `asset_dir`                | `<cache>/<entry.<subpath_field>>` when it exists — the four `_*_dir` accessors wrap this   |
| `find_asset_in_registries` | resolve one name; per-registry flat-then-recursive, optional `accept` predicate            |
| `iter_asset_files`         | the *catalog* peer — same rules, so listing and lookup can never disagree                  |
| `qualified_asset_name`     | the typeable `@registry/<relpath>` label used to disambiguate                              |

Two rules are shared by every asset kind and are the reason the scan is not a plain `rglob`:

- **Flat beats nested, per registry.** A flat `<dir>/<name>.yaml` wins and suppresses that registry's recursive scan —
  but never another registry's (the bug fixed in #227).
- **`.yaml` beats a same-stem `.yml`, per directory.** They are one asset spelled two ways; treating them as two would
  produce an "ambiguous" error no name could resolve. The same stem in *different* subdirectories stays two distinct
  assets, so the catalog is never deduped by name.

Ambiguity therefore means "genuinely several assets", and both `RecipeAmbiguousError` and `ProfileAmbiguousError` carry
path-qualified `labels` (shared wording via `format_ambiguity`). Tuning configs and mods share only `asset_dir` —
tuning lookup is by runtime and returns a collection, so it is deliberately not routed through
`find_asset_in_registries`.

**Default registry initialization** (first run, no `registries.yaml`):

1. `_load_registries()` → no file → `_default_registries()`
2. `_default_registries()` calls `_init_defaults_from_manifests()` which clones each URL in `DEFAULT_REGISTRIES_GIT` and
   reads its `.sparkrun/registry.yaml` manifest via `_discover_manifest_entries()`. URLs that fail are skipped
   individually (partial success).
3. Discovered manifest entries are merged with `FALLBACK_DEFAULT_REGISTRIES`: manifest entries take priority by name;
   non-conflicting fallback entries are appended to fill gaps in registry coverage.
4. The combined list is saved to `registries.yaml` for subsequent loads.
5. If all manifest URLs fail, pure `FALLBACK_DEFAULT_REGISTRIES` is returned (offline/no-git safety net).

**`subpath: "/"` means the repository root** (`REPO_ROOT_SUBPATH`), for catalogs whose manifests sit at the top
level. Subpaths are always repo-relative, so `/` can mean nothing else (`""` already means "serves no assets of
that kind"). Resolve it only through `resolve_registry_subpath`: `Path(...) / "/"` is the **filesystem** root, which is
why `asset_dir`, completion and `list_recipes` stopped building `cache_root / name / subpath` by hand. Two
consequences: sparse checkout is **disabled** for such a registry (`_apply_sparse_paths`), since cone mode has no
"everything" pattern, and recursive scans skip dot-directories (`_in_hidden_dir`), or a root-level registry would
list its own `.sparkrun/registry.yaml` as a recipe.

**`registries.yaml` is parsed once per version of the file** (`_read_registries_document`, a module-level cache keyed
by path and `(mtime_ns, ctime_ns, size, inode)`, validated with one `stat` per use). Saves are **atomic**
(`_write_registries_document`: temp file + `os.replace`, mode preserved), so every version has a fresh inode and
the key is exact even on coarse-mtime filesystems. A save caches its document only if the file is still its own
inode after the replace, so a concurrent writer is never served under our copy. Every lookup reads through
`_load_registries`, which parsed the file four times per call. It is *not* read once at construction, because the
file is shared mutable state and long-lived processes (sidecar, proxy daemon) must see another terminal's `registry
add`. Module-level because `SparkrunConfig.get_registry_manager()` builds a fresh manager per call. `_save_registries`
records what it wrote (so a coarse-mtime filesystem cannot serve a stale copy after our own write), callers get deep
copies (entries are mutated in place), and `reset_to_defaults` drops the entry. A test that injects registry content
must write the file, not patch `read_yaml`.

**Manifest format** (`.sparkrun/registry.yaml` in a git repo): supports both canonical keys (`subpath`,
`tuning_subpath`, `benchmark_subpath`) and short keys (`recipes`, `tuning`, `benchmarks`). Canonical keys take
precedence when both are present.

**Shared clones**: When multiple registries point to the same git URL, a single shared clone is used at `_url_<hash>/`
with per-registry symlinks. Sparse checkout paths are the union of all subpaths for that URL.

**Reserved name prefixes**: Names starting with reserved prefixes (`sparkrun`, `official`, `arena`, etc.) can only be
used by repos hosted under allowed GitHub organizations (`spark-arena`, `scitrera`, `eugr`, `dbotwinick`,
`raphaelamorim`). Enforced via `validate_registry_name()`.

**Path containment** is a *separate* question from namespace legitimacy, and a name can be perfectly safe and still be an
impersonation. Names and subpaths come from remote `.sparkrun/registry.yaml` manifests and both become real paths — a
name is a directory under the cache root (`_cache_dir` is `cache_root / name`, and `_link_registry_to_shared` `rmtree`s
a non-link cache dir, so an escaping name is a *delete* primitive), and a subpath is resolved inside it (`asset_dir` is
`_cache_dir(name) / subpath`, whose contents `find_recipe` offers as runnable recipes, so an escaping subpath is a
*read* primitive feeding the recipe loader). `assert_safe_registry_name` / `assert_safe_registry_subpath` /
`assert_safe_registry_entry` contain this; both charsets require each path component to start alphanumeric, which rules
out `.`/`..`, dotfiles, a leading `-` (git would read it as an option) and the `_url_<hash>` shared-clone prefix in one
rule. `validate_registry_name` runs the name check **first** — `../sparkrun-x` doesn't *start with* a reserved prefix, so
the namespace rule alone would pass it. Enforcement differs by entry point on purpose: `add_registry` raises,
`_discover_manifest_entries` drops the bad entry and keeps the rest (raising only when nothing survives, so a hostile
manifest is never a successful no-op add), and `_load_registries_from_file` skips-with-warning — narrower than the
enclosing `except`, which reverts to the shipped defaults and would let one hand-edited entry discard every registry the
user has. Per-entry parsing is total (`_entry_from_document`: missing/non-string fields are a skip, string booleans are
parsed so `trusted: "false"` is not truthy). The `except` fallback is **in-memory only** (`_default_registries(persist=False)`)
and copies the unreadable file to `registries.yaml.unreadable` first: it used to save the defaults over the user's file
whenever manifest discovery succeeded, erasing their registries and trust grants. `SUBPATH_FIELDS` is the list any new path-forming field must join, or it escapes validation entirely. See
`docs/SECURITY.md`.

**Tab completion**: `RecipeNameType.shell_complete()` in `_common.py` supports `@registry/recipe` syntax — `@` prefix
lists registries, `@registry/` lists recipes from that registry. Falls back to showing registry names when recipe cache
isn't populated.

### Foreign Recipe Formats (`core/recipe_formats.py`)

A registry entry carries a `format` (default `"sparkrun"`, written to
`registries.yaml` only when non-default, accepted from manifests, and held to an
identifier charset by `assert_safe_registry_entry`). A plugin that understands
another launcher's manifests registers a `RecipeFormat`: `iter_files(root)`,
`name_of(path, root)`, `load(path, *, registry_manager, offline) -> v2 dict`, and
an optional `claims(path, data)` for direct paths. What comes out is an ordinary
recipe, so nothing downstream knows the format existed. In-process like
`register_kv_strategy`, and enlisted with `enlist_registry_state` so a failed plugin
load rolls it back. Anything but an equal re-registration raises `PluginConflictError`.

Three rules, each silently wrong if broken:

- **Lookup is built from listing's enumerator** (`find_in_format` = `iter_files`
  + `name_of`). Everything that enumerates recipes dispatches on the format:
  `find_asset_in_registries`, `_list_dir_recipes`, `qualified_asset_name`,
  `list_recipes` (via `list_foreign_format_recipes`) and the metadata exporter.
  `get_recipe_paths()` **excludes** foreign registries, because its callers scan
  what it returns as sparkrun YAML.
- **An unregistered format is inert, never misread.** Without its plugin a
  foreign registry lists and resolves nothing, and `Recipe.load` of one of its
  files **raises**. A lil manifest has a top-level `model:`, so reading it as v2
  would build a launchable recipe nobody wrote. `Recipe.load` finds the format
  through the owning registry (`format_for_path`, which returns an explicit
  `PathOwnership` and lets `RegistryError` propagate: an orphaned or doubly-owned
  cache path must not read as "outside"), or from `recipe_format=` when the
  caller already holds the entry (`api/_catalog.py`). `claims()` is consulted
  **only** for a path outside every registry **from a local source**: never a
  native registry's file, never a URL-fetched or imported recipe
  (`allow_local_includes=False`). The format's `load()` receives the same
  `allow_local` flag, so it can refuse to read neighbouring files.
- **A foreign format needs trust** (`entry_recipe_format`). A registry's own
  manifest chooses its `format:`, so an untrusted third-party repo could
  otherwise pick which installed plugin parses its files. It is honored only for
  a **trusted** registry or a **plugin-declared** one (whose format came from
  local code). Otherwise the registry is inert, the same as an unregistered
  format, and `registry show` says why. `registry disable/enable/untrust`
  *materializes* a declared entry (clearing `declared_by`), so the gate also
  accepts an entry that a loaded plugin still declares with the same
  name, URL and format (`_still_declared`). Without that, one `disable`/`enable`
  would turn `@lil` off for good. A caller-named `recipe_format=` is honored
  only where the owning registry agrees; it can never bypass the gate.
- **Listing is offline.** `_list_dir_recipes` calls `load(offline=True)`. A
  format needing remote facts (checkpoint config) must degrade locally, the same
  budget rule as the Hub metadata work.

### lil Catalog (`plugins/lil/`, flag `registry.lil`, alpha)

Serves `@lil/<Entry>` from the [lil](https://github.com/local-inference-lab/lil) launcher's catalog
(`local-inference-lab/lil-catalog` on Hugging Face, one `<Entry>/lil.yaml` each). It is the first user of three
seams: a plugin-declared registry (`subpath: "/"`, `format: lil`), a `RecipeFormat`, and recipe `overrides:`. A
manifest translates to an ordinary v2 recipe for the B12X vLLM image, so `run`, `export`, `-o` and validation need
nothing lil-specific.

- **Layering** (`manifest.py`) is lil's: vendored bases `defaults` → `family` (parent chain) → entry, where
  mappings merge and scalars, lists and explicit nulls replace. The bases are **not** in the catalog (the launcher
  embeds them), so `bases.yaml` is vendored at a pinned upstream commit. `BASES_UPSTREAM.sha256` is its drift guard.
- **Translation** (`translate.py`) follows lil's `buildVLLMArgv` flag for flag. What lil decides per launch becomes
  generated overrides: the loader per arch, PCIe vs multi-node all-reduce tuning, speculator alternatives
  (`-o speculator=dflash|none`), and lil's own `when:` (kind → nodes, arch, tp, speculator → `config.speculator`).
  A manifest's `gpu_memory_utilization` becomes an override gated on `capability ne unified-memory`. This is a
  deliberate departure from lil, which passes it everywhere: the values (0.9–0.975) are tuned for discrete cards
  and fail at startup on GB10, which falls back to the platform default (0.8). It depends on GB10 carrying the
  `unified-memory` tag even when *detected*, which is why the platform declares it (`declared_capabilities`).
  The parity test skips this flag.
- **Checkpoint facts** (`checkpoint.py`, a port of lil's MTP expert-backend detection, `fit` TP and cudagraph
  capture sizes) come **cache first** through the shared Hub path (`models/vram.py:cached_hub_file`,
  `fetch_model_config(local_only=)`). Listing is offline and degrades (no TP) instead of failing.
- **TP is decided at load**, because it is workload identity and `when:` reads it: `fit` against DGX Spark GB10
  usable memory. `--tp` overrides. Because `stop` / `logs` / `--ensure` recompute it, the facts must not
  drift. They are one quantity from every source (stored shard file sizes, from a *complete* local snapshot or
  from the Hub; never the index's `total_size`, which is what lil's local path uses and would flip `fit` after a
  download), and the first complete answer is memoised at `<cache>/lil/facts/`.
- **Manifests are third-party content.** `environment:` is held to lil's rules (name charset, strings only) plus
  a denylist (lil's `derivedEnvironment`, the HF / XDG cache wiring, `LD_PRELOAD` / `PYTHONPATH` / `PATH`, the
  `NCCL_` / `GLOO_` / `UCX_` / `OMPI_` / `SPARKRUN_` prefixes). A catalog entry setting `PYTHONPATH` at a
  "weights" snapshot is code execution without `trust_remote_code`. Every plain-string serve value is held to
  `[A-Za-z0-9_.:/@+,=-]`, because it reaches the `bash -c` command unquoted while lil passes argv. Violations
  raise `LilManifestError`; they are never repaired.
- **Parity is tested, not asserted.** `tests/test_lil_plugin.py::test_matches_lil_render` compares the rendered
  serve flags against `lil render --format json` output captured in `tests/fixtures/lil/` (8 entries, 0 diffs, TP
  included). Re-capture with `.slop/lil_capture_golden.py` (needs a built lil binary and the network) when the
  catalog or the launcher moves.
- The structured vLLM command now passes a pinned `model_revision` as `--revision` itself
  (`VllmRuntimeBase.structured_revision_args`; not for GGUF `repo:quant` or pre-placed weights). This was a general gap, found by the parity run: without it a
  command-less pinned recipe dies offline with `LocalEntryNotFoundError`.

### NVIDIA Jetson (`plugins/jetson/`, flag `platform.jetson`, alpha)

Ported from the jetsonrun prototype. Detection is the plugin's
`register_hardware_probe` fragment (device-tree `model` / module ids in
`compatible`, `MemTotal`, L4T release), never the hostname or a bare Tegra id.
Four things are easy to break:

- **`nvidia-smi` names the same GPU.** On an Orin it reports `Orin (nvgpu)`
  (slug `orin-(nvgpu)`, memory `[N/A]`). The enricher replaces every integrated
  entry (`is_integrated_gpu`: known model or `smi_prefixes`) with one
  `jetson-orin` accelerator, or the board reports two GPUs. The probed compute
  capability is carried over as the cross-check.
- **Memory is measured**, the smaller of `MemTotal` and any GPU figure. A family
  spans 4 GB to 64 GB boards, and `memory_gb` is what recipe `overrides:` select
  on (stock 8 GB Orin Nano 7.31, `jetson-orin-slim` ~7.75, 16 GB NX ~15.3).
- **Compute capability and `unified-memory` are declared** (`default_compute_capability`,
  `declared_capabilities`), as for GB10; without them `arch` resolved to nothing.
- **Platforms register with `prepend=True`**, ahead of nvidia-generic, which
  claims any NVIDIA accelerator.

No `default_image` / runtime flags / env by design: Jetson software moves with
JetPack, so recipes name the container they were qualified with, and a healthy
board validates silently (the prototype's always-on JetPack warning is gone).
The setup plans add `nvidia_container` and `sudoers` (the drop-caches rule an
8 GB board needs before launch); `earlyoom` stays out. The plugin declares
`jetson-orin` / `jetson-orin-experimental` (hidden): the `jetson-orin/{official,
experimental}-recipes` paths of `spark-arena/recipe-registry`, recipes only, so the
repo's top-level DGX Spark recipes, tuning and mods are never served to a Jetson
through them. **Docker GPU access is `--runtime nvidia`** (`gpu_access_mode: runtime`,
`docker._nvidia_gpu_args`, the Jetson platform's executor default). Verified on
an Orin Nano (L4T R39.2.1, toolkit 1.19.1): `--gpus` is refused (the toolkit
runs in CSV mode and rejects the hook that flag invokes), no CDI spec ships,
and the runtime gives `/dev/nvmap`, `/dev/nvgpu` and a working `cuInit`. So
DGX Spark's `gpus` default must not reach a Jetson, `cdi_required` treats
`runtime` like `gpus`, and `jetson_container` passes only when dockerd has the
`nvidia` runtime registered.

### ssh / exec (`plugins/connect/`, flags `cli.ssh` / `cli.exec`, beta/alpha)

The `connect` plugin is on by default and owns two commands, each behind its own
manifest-declared flag (named for the command path, the `cli.setup.k8s` rule, not
for the plugin, whose own switch is `plugins.enabled.connect`). Stable opts in with
`setup features enable cli.ssh` / `cli.exec`. `register()` checks each flag, so an
off command is not registered at all. `connect` is a hidden alias of `ssh`.

- **`sparkrun ssh [N | CLUSTER[/N]] [-- CMD]`**: `N` indexes the cluster's
  **saved host list** (not a running job's head, which a load-aware scheduler may
  place elsewhere). No target means node 0 of the default cluster (so it follows
  `SPARKRUN_CLUSTER`). Naming the cluster both ways is refused.
- **`sparkrun exec [N | WORKLOAD[/N]] [-- CMD]`**: `WORKLOAD` is a recipe or a
  workload id, `N` indexes its containers head first (`runtime.log_sources`
  order). No workload means the only one running on the host context, or an
  error listing them. The node suffix comes off the **last** `/` only when it is
  digits, so `@registry/recipe/1` works. All digits alone is always a node.

Seams, so nothing here is CLI-only:

- **`Executor.interactive_exec_argv(host, container, command, *, tty, ssh_kwargs,
  resource)`** returns the control-machine argv. Docker: `docker exec -i [-t] ctr
  sh -c ...` (bash when the image has it, else `sh`), no `--user` (exec inherits
  `docker run --user`). k8s: local `kubectl exec`, honoring a native resource's
  pod / container / namespace. **local**: no container, so the equivalent of
  `docker exec` is the workload process's own environment. The script checks the
  PID record and owner as `stop` does, then imports `/proc/<pid>/environ` and the
  cwd of a live group member: exactly what the serve command got, including
  `uv-venv`'s `env_file` activation and the launch env. A login shell re-asserts
  that `PATH` after `~/.bashrc`, which may prepend another python. When no member
  is readable it falls back to the executor prelude and says it lacks the launch
  env. The script travels base64, so the host user's login shell never parses it.
- **`interactive_ssh_argv`** (`orchestration/ssh.py`) is the one interactive ssh
  builder: `ssh` and both host-substrate executors use it. It is the only caller
  of `build_ssh_cmd(batch_mode=False)`; a person is at the keyboard, so password
  and host-key prompts must reach them.
- **`ssh_destination(host, user)`** builds every `[user@]host` (ssh, the stdin
  pipeline, both rsync directions, `SshHostSession.upload`, the setup key
  install). A host starting with `-` (`-oProxyCommand=...`) would be an ssh
  option executed on the control machine, and a user prefix only hides that for
  clusters that set one. Hosts may not contain whitespace; users may contain a
  space (directory accounts), never a leading `-` or control characters.
- **`api.open_exec_target`** resolves through `api._workload.open_workload`, the
  front half `open_log_target` now shares, so logs and exec cannot disagree about
  which container, executor or connection. Liveness reuses
  `_verify_log_source_alive` on the one selected container. It is a daemon
  **exclusion** (`daemon/coverage.py`): it hands a local terminal to a shell in a
  workload, which over the wire would be remote command execution.
- **Containers are addressed over the *placed* hosts.** Rank i lives on the i-th
  host the job was placed on (job metadata `hosts`), not the i-th cluster host:
  under an occupancy scheduler a tp1 job on host 3 is `<cid>_solo` there.
  `resolve_workload_target`'s recipe form returns the discovery range (right for
  `stop`, which sweeps everything), so `open_workload` swaps in the recorded hosts
  unless the caller named hosts. This also fixed `logs <recipe>` on a subset
  placement. `exec` passes hosts to the API only when the user typed them, so
  `--cluster` names the connection and the job's record still decides the topology.

CLI details: `--` is split off in `parse_args` before Click binds `TARGET`
(otherwise `ssh -- uptime` targets `uptime`), which also stops completion
offering targets after it. One word after `--` passes through as shell syntax
(ssh's convention: `-- 'ps | grep x'`); several are quoted one argument each.
`-t` for a command only when stdin *and* stdout are terminals (a forced PTY on
redirected output writes CRLF). POSIX `execvp`s the tool; Windows runs it as a
child and passes the status. A missing `ssh`/`kubectl` is a clean error, checked
before anything is replaced.

### Plugin-Declared Registries (`core/registry_defaults.py`)

`BOOTSTRAP_REGISTRY_URLS` / `FALLBACK_DEFAULT_REGISTRIES` are closed constants. `register_default_registry(entry,
owner=…)` is the extension point beside them, for a plugin whose recipes are **inert without it** — its registry
resolves (`@coldsnap/<recipe>`) for anyone with the plugin enabled, with nothing to `registry add`. In-process (the
`platforms` / `register_kv_strategy` precedent), re-exported from `sparkrun.plugins`, called from `register(v)`.
Author-facing docs: `docs/PLUGINS.md`; full rationale: `.slop/plugin-declared-registries-design.md`.

Six properties are load-bearing:

- **Registration does no I/O.** `init_sparkrun` runs on *every* shell completion (Click resolves the command tree
  through `PluggableGroup.get_command`; measured ~30 ms stock against a 92 ms unavoidable `import sparkrun.cli`), so
  anything expensive lands on the interactive path. This is also why a plugin cannot source its *names* from a remote
  `.sparkrun/registry.yaml` — the overlay must be computable offline. Declare in code; the repo manifest stays for
  users adding the registry by URL.
- **An overlay, never persisted.** `_apply_plugin_overlay` runs **last** in `_load_registries` / `_default_registries`,
  after every convergent rewrite and any save, so declared entries never reach the migration or persistence path.
  `_save_registries` additionally skips anything with `declared_by` set — every mutating command reads through
  `_load_registries` and rewrites the whole document, so without that filter the first `registry disable` of anything
  would quietly persist every declared registry and they would outlive their plugin. Uninstalling is therefore free:
  declaration gone, entry gone, nothing to reap.
- **Materialize on mutation.** `enable`/`disable`/`trust`/`untrust` call `_materialize_declared`, which *clears*
  `declared_by` — that is what lets the entry through `_save_registries`, and from then on the file wins. `remove`
  writes a **tombstone** (`suppressed_plugin_registries`) instead of deleting, because there is nothing in
  `registries.yaml` to delete and dropping it in memory would let the declaration restore it next launch — a removal
  that silently fails to remove. `add_registry` clears the tombstone.
- **Trust is tiered by provenance, and the tier comes from the loader.** In-tree may ship `trusted=True` (same review
  and release gate as the shipped defaults; for a vendored plugin, a pinned commit with per-file digests); out-of-tree
  is forced `False` — installing a plugin says "I want this capability", not "I grant its recipe repo standing
  hook-execution rights over whatever it contains next month". `load_plugin_module(…, tier=…)` sets a **contextvar**
  around the load rather than taking an argument, because the *plugin* makes the registration call; the default is
  `OUT_OF_TREE` (least privilege), so a declaration made outside any loader cannot acquire in-tree trust.
  Only a release-bundled plugin at its shipped path is in-tree (`plugin_metadata.is_bundled_plugin`); a package
  separately installed into the `sparkrun.plugins` namespace (e.g. a managed ColdSnap) loads at the out-of-tree tier.
- **Collisions are refused and warned, not ranked.** A declaration colliding with a shipped default is rejected with a
  warning naming the owner — checked **before** the file-entry rule, since a shipped default is normally present in the
  file and the reverse order would silently ignore a plugin trying to redefine `official`. Ranking would permit a
  namespace redirect that `validate_registry_name` cannot catch (it only guards *reserved* names). The user's own file
  entry is the one true override.
- **Validation raises at the declaration's call site** (`validate_registry_name` + `assert_safe_registry_entry`) rather
  than dropping the entry where the overlay is applied: a plugin is local code we can fix, unlike a hostile remote
  manifest that must be survived. Note `validate_registry_name` checks the **registry URL's** org, not the plugin
  repo's — `EXTERNAL_RESERVED_NAMES` reserves `coldsnap` / `coldsnap-vanilla` to `sparksq`. Reservation stays in core
  so a plugin cannot reserve its own namespace.

Telemetry counts declared registries as `plugin_registry_count` and excludes them from `non_default_*` — a first-party
plugin contributing its own registry is not "the user added a third party", and counting it as such would silently
change a metric already in published series.

### Recipe Catalog ("what recipes exist?")

All recipe *enumeration* flows through one function, **`api.search_recipes(query, …) -> list[RecipeSummary]`**
(`api/_recipes.py`) — the console-free peer of `api.status` for the catalog rather than the cluster. It merges the
configured registries with working-directory recipes, applies the registry/runtime filters, and returns typed
`RecipeSummary` rows (`api/_models.py`; `.to_dict()` yields the legacy `core.recipe.recipe_summary` mapping the CLI
formatters and `--json` consume). `sparkrun list` / `sparkrun recipe search` and their aliases are thin renderers over
it, and the desktop sidecar calls it directly instead of reaching into `RegistryManager`.

Two knobs carry the semantic difference between the commands:

| Knob            | `list`  | `search` | Meaning                                                                       |
|-----------------|---------|----------|-------------------------------------------------------------------------------|
| `unique_names`  | `True`  | `False`  | One row per unqualified name (locals first) vs every copy                     |
| `include_local` | `True`  | `True`   | Include CWD recipes (dropped anyway when a registry filter is set)            |

`unique_names` is why `list` shows a name once while `search` shows all of its variants: a registry's recipe dir is
scanned with `rglob`, so `3x-spark-cluster/foo.yaml` and `4x-spark-cluster/foo.yaml` are *different recipes sharing a
qualified name*. Only literal repeats (same resolved path, e.g. via shared-clone symlinks) are dropped unconditionally
— never dedupe the catalog by name.

**Implicit registry scope**: the positional QUERY of `recipe list` / `recipe search` (and the top-level `list` /
`search` aliases) accepts the same `@registry` syntax recipe *names* use — `@community` and `@community/` mean
`--registry community`, and anything after the `/` becomes the remaining query (`@community/qwen`).
`core/registry.py:resolve_registry_filter()` is the single resolver for both spellings (exposed as
`api.resolve_recipe_filter` for callers that need to name the resolved filter, e.g. in an empty-result message): it
strips the scope, rejects a scope that conflicts with an explicit `--registry`, then validates the resulting name —
unknown or disabled registries raise `RegistryFilterError` (→ `api.InvalidRegistryFilter` → `click.UsageError`)
listing the available ones, rather than silently yielding "No recipes found", whether the name arrived via the
shorthand or `--registry` (matching `registry list-benchmark-profiles`, which already validated upfront). A registry
filter implies `include_hidden` — naming a registry outranks its visibility default. The `RECIPE_QUERY` param type
completes `@` into `@registry/` and delegates to `RECIPE_NAME` past the slash.

`core.recipe.recipe_matches_query()` is the one matching predicate (substring over name / file / model /
description), shared by `RegistryManager.search_recipes` and the CWD scan so a local recipe is found on the same
terms as a registry one.

### Model & Container Distribution

Before launching, sparkrun can pre-sync models and container images from the control machine to target hosts:

- **Models** (`models/`): Downloads from HuggingFace Hub locally via `snapshot_download` (`models/download.py`), then
  rsyncs to targets (`models/distribute.py`). GGUF models use colon syntax (`repo:quant`) for
  selective quant-file download. `models/download.py:model_cache_path()` is the **only** implementation of the HF
  `models--org--name` cache mangling — the remote ensure scripts take the resolved path as a rendered `{cache_path}`
  rather than re-deriving it in bash, which is how the check and the rsync destination once disagreed (issue #291).

  **The remote cache check must honor `revision`.** It once reached only the *downloader*, so a host holding a
  different revision reported a hit and the pin was silently ignored — the workload served weights the recipe had
  explicitly pinned against. Snapshot resolution reads the *target's* filesystem, so unlike the mangling it cannot be
  rendered control-side; it lives in one included helper (`scripts/_hf_snapshots.sh`) whose contract mirrors
  `is_model_cached` — an explicit revision checks that ref or commit **only, with no fallback**, while an unpinned
  lookup prefers `refs/main` and falls back to any snapshot. Two things there are load-bearing: the helper is
  **brace-free including its comments** (both callers go through `str.format()`, so one brace is a `KeyError` inside a
  launch — the `_mgmt_iface.sh` rule), and the shell scan stays **recursive** where `is_model_cached` globs the
  snapshot's top level only, because narrowing it would re-download every repo that shards weights into a
  subdirectory. `revision` is recipe content, so it is `shlex.quote`d and reaches the downloader through the script's
  positional parameters — interpolating it as command text was a live injection running on every host.

  **A model directory is not always self-contained, and a name is not a file.** Since huggingface_hub 1.32 a
  cache-wide shared blob store (`hub/blobs/<xx>/<sha256>`, **on by default**, opt out with
  `HF_HUB_DISABLE_SHARED_BLOBS`) holds the bytes, and the per-model `blobs/<sha>` entries become symlinks pointing
  *out* of `models--org--name`. Distribution rsyncs that one directory, so `--links` alone reproduced both symlink
  layers and transferred no payload — rsync still exited 0, and the launch failed much later inside the engine, on
  the worker, as a rendezvous timeout. Both transfer paths therefore carry **`--copy-unsafe-links`**, which
  materialises only the links that leave the tree; plain `-L` would dereference the in-tree `snapshots/ -> blobs/`
  hop as well and roughly double the bytes on disk. Destination deduplication is per repo blob; cross-repo
  deduplication remains source-side. The presence probes require a **resolved regular file**:
  `is_model_cached`, `resolve_gguf_path`, and `resolve_mmproj_path` filter on `Path.is_file()`, and the two ensure
  scripts use `find -L … -type f`. GGUF filtering precedes fallback/precision selection so an unusable candidate
  cannot hide usable weights or a projector. The `-L` is load-bearing in the opposite
  direction — a bare `-type f` rejects the symlinks every real HF cache uses, and would re-download on every launch.
  These are presence heuristics, not read-permission or snapshot-completeness checks. A false hit skips the remote
  download, but head fan-out still runs; with the old flags retries repeated the broken transfer. Corrected rsync
  flags repair existing destinations without cache deletion (issue #299).
- **Transfers are bounded by progress, not time** (`models/_stream.py:ProgressWatch`, #324). A fixed 2-hour
  deadline failed every transfer whose size outgrew the link (195 GiB at 20 MiB/s). `execute_stream` now takes
  `idle_timeout` + a `ProgressWatch` fed by the caller's stdout parser, and raises `ModelTransferStalled` when the
  **byte count** stops growing; output without growth (rsync repeating a progress line) is not progress. One watch
  per attempt, because a retried rsync counts from zero while `CopyProgress` keeps the cross-attempt maximum.
  `core/model_distribution.py:transfer_timeouts` resolves `model_transfer_idle_timeout_s` / `_timeout_s` (opt-in
  ceiling, 0 = none) / `_stall_retries`; `ModelCopyRequest.timeout` is `None` by default, and `try_model_transfer`
  hands third-party providers `PROVIDER_FALLBACK_TIMEOUT_S` instead, since older providers do arithmetic on it.
  rsync `--timeout` (exit 30) is the same interval as a backstop and counts as a stall. The watch deliberately
  does **not** run where a healthy rsync moves no bytes: after `expected` bytes (NFS close/flush can take minutes)
  and, on a resume (`armed=False`), before the first byte (the receiver checksums the whole partial) — a false
  stall there would be #324 again. rsync `--timeout` bounds both.
- **Reuse before transfer** (`models/snapshot_links.py`): manifest preparation keeps sparkrun snapshots
  self-contained regular files (what lets the cache agent budget and prune them), and neither the repair
  download (`hf_hub_download(local_dir=…)`, which never consults the cache) nor the `--copy-links` fan-out looked
  at what a host already held. A revision bump of a ~450 GiB model whose files sat unchanged in the repo's HF
  `blobs/<etag>` was downloaded and copied again in full and filled the disks. Before the first observation,
  `prepare_model` now runs a bash pass on every host (under the publication lease) that makes each manifest
  entry a **hard link** to `blobs/<checksum>` (the etag *is* the manifest checksum) when it has the expected
  size, or to the same file of **another revision sparkrun prepared on that host**: each one's saved manifest
  (state directory, read in one round-trip) records path, size and checksum. That second source matters most,
  because the first disappears when the HF revision is deleted to make room, and every later bump would be a full
  download again. Missing entries need no transfer, and a duplicate copy is replaced and its space reported. Five
  rules, each silently wrong if broken: hard links, not symlinks or new blobs (a snapshot's bytes stay its own, so
  prune budgets and frees them like any sparkrun snapshot; prune does evict a Hub-layout snapshot's
  exclusive blobs with it, `_cache_agent.exclusive_blobs`, but a new blob shared by several revisions would
  be freed by none of their prunes). The one exception is a *missing* entry whose candidates all refuse a hard
  link (EPERM under `fs.protected_hardlinks`, EXDEV): it becomes the Hub's own `../../blobs/<checksum>` symlink,
  which `hf cache rm` and `delete()` both treat as a reference. It is never a symlink to another revision's
  snapshot file, which that revision's delete would leave dangling, and never a replacement for a copy we hold.
  **Link before hashing**, so an unlinkable candidate is never hashed. Only refusals the host explains qualify for the
  fallback: another filesystem, another user's file (the only cause whose INFO line names `setup permissions`), or
  a blob resolving outside the cache. Any other `ln` failure is a warning. A hard-link source must also resolve
  inside `$root/hub`: any path component can be a symlink, and a writer to the cache (a root container) must not
  get a host file hard-linked into the mount. A copy we hold is replaced
  only after `cmp` or the checksum policy proves the blob identical (name plus size suffices only for a
  *missing* entry, as with `hf_hub_download`); `_cache_agent.delete()` credits an inode once every name of it
  is removed, since `allocation()` credits no individual name of a shared inode; and a budget prune skips a
  snapshot that would free nothing. The repair download reports progress the way the copy leg does: the
  adapter prints `SPARKRUN_MODEL_PROGRESS <done> <total>` from a staging-dir sampler, and
  `acquisition.RepairProgress` turns it into feedback events (log line every 10s).
- **Cache locations** (`models/cache_locations.py`): the retention operations (`list` / `prune` / `pin` /
  `reconcile` / `delete`) run once per *cache*, not per host. Run per host on a shared NFS cache, `list`
  repeated one table N times and `delete` previewed and confirmed N times the bytes it frees. `cache_operation`
  groups hosts by a read-only identity probe:
  - a network filesystem is keyed by mount source, path in the export, and inode (the server's file id agrees
    across clients);
  - a local filesystem is keyed by `boot_id`, device and inode, so identically imaged machines' disks never
    merge, but one machine under two names does;
  - a failed probe stays its own location.

  The key can only err toward *more* locations. Mutating actions also nonce-verify (write through one host's
  path, read back through the others, retrying for NFS caching), into a persistent file rewritten in place,
  because a new name can sit behind negative-lookup caching. Previews never write. `CacheReport.location`
  carries the hosts; `inspect`/`repair` stay per host (they validate bindings, which are per host).
- **Adoption** (`models/adoption.py`, agent `scan` / `adopt`): `model-cache adopt` makes an externally downloaded
  revision tracked by writing its usage record, and nothing else. In particular **no manifest**: snapshots are often a
  deliberate subset of their revision (one GGUF quant), and a saved manifest is what a pinned launch reads as the
  complete inventory. The record lists exactly the files present (anything else would read as "untracked files",
  which is never eligible), and the agent re-checks that list under the publication flock. Online, every present
  file must exist in the origin's `file_selection="all"` inventory at its size (missing files are fine); offline,
  only blob-linked (Hub-layout) entries qualify. `last_used` defaults to now, so adopting never makes anything
  prune-eligible on the spot. A model or `--all` is required. The re-check under the flock compares `(path, kind,
  size)`, which is what was verified against the origin, not names alone. `record_use` (every launch) compares
  endpoints exactly, so an adopted record's endpoint would fail launches spelled differently: origins compare
  normalized (`_cache_contract.same_origin`), and a record that was only adopted takes over the first preparing
  launch's endpoint. `scan` validates existing records like `observe`, so an unreadable one is reported, not
  silently treated as tracked.
- **Containers** (`containers/`): Pulls image locally (`containers/registry.py`), then streams via
  `docker save | ssh docker load` (`containers/distribute.py`, `containers/sync.py`). Checks image IDs to skip hosts
  that already have the correct image.
- **VRAM estimation** (`models/vram.py`): Model weights, the GPU memory budget, and the arithmetic that combines them
  with a KV cache estimate. Supports HuggingFace model auto-detection to resolve parameter counts.
  `Recipe.estimate_vram()` writes every detected field back into `metadata`, which is what lets later calls skip the
  HF fetch. `kv_cache_dtype` is resolved CLI → metadata → HF quant config → `defaults.kv_cache_dtype` →
  `--kv-cache-dtype` parsed from the `command:` template (last resort, with a warning). When no dtype is resolved, the
  estimator computes with `bfloat16` but leaves `VRAMEstimate.kv_dtype` as `None` so the CLI formatter can show
  `bfloat16 (default)` rather than silently reporting a guessed value. Element widths live in the `models/dtypes.py`
  leaf (weights and KV are separate tables — NVFP4's KV packing carries block scales its weight packing does not).

#### Hub Metadata Budget (`models/hub.py`)

Everything that asks the HuggingFace Hub for **metadata** — `fetch_model_config`, `fetch_hf_quant_config`,
`fetch_safetensors_size`, `fetch_safetensors_params`, `fetch_model_visibility` — routes through
`hub_metadata_call`. Weight downloads do **not**: a 200 GB pull legitimately takes hours and must not be
budgeted. The distinction is the whole design. Everything behind this seam is *advisory* — the launch already
degrades to "no memory claim" when an estimate is unavailable (`api/_hosts.py`) — so none of it is worth a
second of unexplained hang (issue #278, where `sparkrun run` sat for 10+ minutes printing nothing).

**The guarantee: the advisory phase costs at most `hub.metadata_budget_s`** (default 30 s; `0` = unbounded).
Four levers, because four separate things were unbounded and no one of them subsumes the rest:

| Lever | Bounds | Why nothing simpler works |
|-------|--------|---------------------------|
| `configure_hub_client` | every httpx call in the library | `huggingface_hub` builds its shared client with `timeout=None`; `list_repo_tree` accepts no `timeout` argument, so the client factory is the only reachable knob |
| `_align_download_timeouts` | `hf_hub_download`'s own ceilings | it passes `HF_HUB_ETAG_TIMEOUT` / `HF_HUB_DOWNLOAD_TIMEOUT` explicitly, which *override* the client — so the client default silently missed the calls sparkrun makes most |
| `without_xet` | metadata transfers on Xet repos | `hf_xet` is a Rust HTTP stack honouring none of the Python timeouts. Metadata is kilobytes of JSON, where Xet's chunk dedup buys nothing; weight downloads keep it |
| `_run_with_deadline` | one lookup, whatever it does inside | `http_backoff` retries 5× with exponential backoff at fixed call sites. Measured: ~40 s for one `hf_hub_download` with the client bounded at 3 s. **A per-request ceiling does not bound a lookup** |

The last one is the only structural layer, and it is why the guarantee survives a `huggingface_hub` upgrade.
It abandons a daemon thread rather than cancelling (Python cannot interrupt a blocked socket read); the
breaker bounds that to one leaked thread per command, and a parked thread burns no CPU and cannot hold the
interpreter open.

Three rules are load-bearing:

- **Only time trips the breaker.** A 404 for `hf_quant_config.json` is the normal outcome for most repos and
  costs milliseconds; classifying library exceptions would report a missing optional file as an outage.
- **Negatives are memoised, successes are not.** `Recipe.estimate_vram` writes *successful* detection back
  into `metadata` and re-runs detection when it is absent — so an unreachable Hub failed `needs_detection`
  every time and refetched on all three estimates a single `run` performs. Successes are already carried by
  that write-back; duplicating it here would hand callers a shared mutable dict.
- **`hub_degraded_message` returns its string once.** Fifteen lookups share one breaker. `cli/_run.py` calls
  it from both points where the phase can run out (the plan, and the VRAM table after it) precisely because
  the once-only contract makes that correct rather than merely tolerable.

Escape hatches, in the order the message offers them: `HF_HUB_OFFLINE=1`, `--no-auto-detect` (which calls
`disable_hub_metadata()` — process-wide rather than an `auto_detect=False` threaded down, because
`estimate_vram` runs from host resolution, the banner, the scheduling pass *and* telemetry, and a flag
reaching three of those four would look like it worked), and raising `hub.metadata_budget_s`.

The other half of #278 was that **nothing was printed before `api.plan`**, so the pause was unattributable.
`cli/_run.py` now prints the identity lines (version / runtime / image / model) above the plan — they need
nothing from it — followed by a `Planning: ...` line. Everything placement-dependent still renders from
`run_plan`, so the display cannot disagree with the launch.

#### KV Cache Sizing (`models/kv/`)

Sizing the KV cache is architecture-specific, so it is a seam rather than a branch. `vram.py` names no attention
architecture; it resolves a strategy and asks it. See `.slop/kv-cache-sizing-design.md` for the rationale.

A `KVCacheStrategy` (`kv/_base.py`) answers three questions — *how big at length L* (`size`), *how big per token*
(`KVSizing.per_token_bytes`, for display), and *how long fits in a budget* (`tokens_for_budget`). **Sizing is a total
for a requested length, not a per-token figure multiplied out.** Per-token is the special case: it holds for dense and
MLA but not for a sliding-window layer (caches `min(max_model_len, window)`) or a Mamba/SSM layer (state is per
*sequence*). Making the total primitive is what keeps those addable.

| Strategy | Module | Priority | Sizing |
|----------|--------|----------|--------|
| `mla`    | `kv/mla.py`   | 10   | DeepSeek V2/V3/V4 compressed latent — one latent per token per layer, **replicated across TP ranks** (only PP divides it). Selected by `kv_lora_rank`/`qk_rope_head_dim`, by an `*_ds_mla` packed layout in `kv_dtype`, or by a `deepseek_v*`/`kimiko*` `model_type`. `mla_latent_dim()` normalizes V2/V3 (latent + RoPE tail on top) and V4 (both folded into `head_dim`) to the NoPE width, so the tail counts once. |
| `dense`  | `kv/dense.py` | 1000 | `2 * layers * kv_heads * head_dim * bytes`. Claims everything, so resolution always terminates. |

Resolution is **order-sensitive** (most specific `detect()` first), which is why the registry is in-process rather
than SAF — the `platforms/` precedent. Out-of-tree plugins call `register_kv_strategy()` from their `register(v)`
hook.

Two rules the seam exists to enforce:

- **Detection is separate from sizing.** A strategy that recognises a model but cannot size it returns
  `KVSizing(total_bytes=None, unsizable_reason=…)` — it does *not* fall through to dense, whose formula would
  overestimate a latent cache by ~100x. `VRAMEstimate.kv_arch` therefore reports the detected architecture even when
  the estimate is unavailable; relabelling it dense would misreport it to `to_dict()` (benchmark export) and flip the
  replication rule a `kv_vram_per_token` override still depends on.
- **A strategy *declares* the architecture fields it reads** (`ArchField`: canonical name, HF config keys, kind,
  validation, docs). That declaration is the single source of truth for HF extraction (`extract_arch_fields`), recipe
  `metadata` keys, their validation, and the post-estimate write-back — four sites that were four hand-maintained
  copies of the same list, where omitting one silently reverted the estimate on the path that decides placement.
  `estimate_vram(arch={...})` takes them as a mapping, never as per-architecture keyword arguments.

Recipe export drops the written-back `metadata.layer_types` (a list as long as the model) unless the
estimate reads it (`kv/mla.py:layer_types_affect_sizing`: an MLA model with `linear_attention` layers,
where `size()` refuses rather than guesses). It must not be dropped there: once the other architecture
fields are in `metadata` it is not re-detected, and the refusal would become a wrong estimate.

`tests/test_kv_strategies.py` registers a sliding-window strategy at runtime and asserts it reaches extraction,
estimation, recipe write-back and validation with **no core edit** — the executable form of that claim.

### Runtime Cache (`core/runtime_cache.py` + `orchestration/runtime_cache.py`)

Containers are `--rm`, so every launch discarded its compilation and autotune output — torch.compile /
Inductor graphs, Triton cubins, FlashInfer JIT modules, and the TRT-LLM autotuner, which was never
written at all (issue #256). A host directory is now mounted at `/cache/runtime`, sibling of
`/cache/huggingface` and the same convention.

**The load-bearing invariant is that directory keying is hygiene, never correctness.** The host path
is `<root>/<family>/[<image-key>/][<model-key>/]`, and `key_by_image` defaults **off** — so nothing
may depend on the key to avoid loading a stale artifact. torch.compile / Inductor / Triton /
FlashInfer are content-addressed internally and are correct (and far more useful) in a tree shared
across image versions. TRT-LLM's autotuner is the exception in both directions: it holds tactics for
exactly one configuration, so it carries `derive_recipe_fingerprint` **in its filename** regardless
of the directory key; and it validates neither the version nor the GPU it records, so `trtllm`
returns `{"key_by_image": True}` from `runtime_cache_defaults()` — the runtime tier, so every TRT-LLM
recipe including a user's own is safe without a `runtime_cache:` block.

The container path is **constant**; all keying is host-side, so recipes and serve commands never
spell a key.

| Piece | Role |
|-------|------|
| `RuntimePlugin.runtime_cache_paths(fingerprint=)` | env var → `CachePath` **relative** to the mount (`file=True` ⇒ only the parent is created) |
| `RuntimePlugin.runtime_cache_defaults()` | runtime tier of the settings chain — same slot `default_executor()` holds in `resolve_executor` |
| `resolve_runtime_cache_settings` | recipe → CLI → cluster → config → runtime → baseline; `SPARKRUN_NO_RUNTIME_CACHE` beats all |
| `build_runtime_cache_mounts` | volumes + env + dirs, or `None` (⇒ byte-identical to pre-feature) |
| `Executor.ensure_runtime_cache` | write-path peer of `verify_mount_sources`; base no-op, docker/local share the SSH impl |

Two env rules are load-bearing and fail *silently* if broken (both have regression tests):

- **`XDG_CACHE_HOME` is the catch-all, so `HF_HOME`/`HF_HUB_CACHE` must stay explicitly set** —
  `huggingface_hub` honors XDG, and losing that ordering relocates the model cache off its own mount
  and re-downloads the weights on every launch.
- **The cache env is injected at the *lowest* tier**, not through `get_extra_env` (which wins over
  `recipe.env` and would clobber a recipe that points `VLLM_CACHE_ROOT` itself).

`ensure_runtime_cache` does mkdir + marker-touch + prune in **one** SSH round-trip. The `mkdir` is not
optional — Docker materializes a missing `-v` source **root-owned**, breaking rootless and breaking
`local` outright. Pruning ages trees by the `.sparkrun-last-used` marker rather than directory mtime,
because reading a cache never touches the directory: an mtime-aged sweep would delete exactly the warm
trees it should keep. Best-effort throughout — a cache that could not be prepared costs a recompile,
never a launch. Manual sweep: `sparkrun setup prune-runtime-cache`. Design: `.slop/runtime-cache-design.md`.

### Kernel Tuning (`tuning/`)

Provides utilities for running Triton fused MoE kernel tuning on DGX Spark and auto-mounting the resulting configs in
inference runs. Common tuning internals live in `tuning/_common.py`; runtime-specific helpers are in `tuning/sglang.py`
and `tuning/vllm.py`. `tuning/sync.py` handles syncing tuning configs from registries to local cache and runtime name
normalization.

### Utilities (`utils/`)

Shared helpers used across multiple modules to avoid circular imports:

- `shell.quote()` / `shell.validate_interpolated_path()` — the **two** tools for getting a value into a generated
  shell script, and picking the wrong one is silently wrong in opposite directions. `quote()` is for values with no
  expansion to preserve (a model id, a GGUF quant, a revision). `validate_interpolated_path()` is for paths emitted
  **inside double quotes precisely so `~/` or `$HOME/` expands on the target** (`disk_info.py` rewrites `~/`→`$HOME/`
  for exactly this; `mods.py` ships such a default) — quoting those points the cache at a literal `$HOME` and
  re-downloads the weights every launch. It is deliberately *not* a path allowlist like `uv_venv._validate_host_path`:
  these have always been double-quoted, so a directory with a space works today and refusing it would be a regression
  for no gain — only what survives double quotes is rejected (`"`, backtick, `\`, newline, and `$` other than
  `$HOME`). Recipe content reaches all of these (`model:`, its `:quant` suffix, `model_revision`,
  `cluster_config.remote_cache_dir`), and every one of them was confirmed to *execute* before hardening. Note a value
  can need both treatments at once: a model id is quoted where used as a value **and** folded into the cache path by
  `model_cache_path`, where it can only be refused — so a hostile id raises rather than rendering.
- `text.excerpt(text, limit)` — the one way to bound command output for a message: keeps the start *and* the end,
  cut at line boundaries, with the omitted count stated. Failing commands explain themselves last (a traceback's
  exception line), so the old `stderr[:500]` head-cuts dropped exactly the cause (issue #325). Hook failures
  (`pre_exec` / `post_exec` / `post_commands`) also write the complete, redacted output to
  `~/.cache/sparkrun/failures/<cluster_id>-<host>.log` (0600, overwritten by the next failure there, pruned after
  30 days) and name it in the error. Writing that file is best effort and never replaces the hook's own error. Full
  remote-script stdout/stderr is DEBUG-logged on failure too (`ssh._log_captured_output`), which is what
  `--collect-diagnostics` records; before this, a failing script's stderr was logged at no level at all.
- `coerce_value()` — type coercion for CLI string inputs (to int, float, bool)
- `suppress_noisy_loggers()` — silences verbose HTTP/transport loggers
- `resolve_ssh_user()` — SSH user resolution (cluster → config → local login via `getpass` → fallback)
- `is_valid_ip()`, `parse_kv_output()`, `load_yaml()` — parsing helpers
- `cli_formatters.py` — Presentation-layer formatting for recipe tables and CLI output

### Config & State Paths

| Path                                 | Purpose                                           |
|--------------------------------------|---------------------------------------------------|
| `~/.config/sparkrun/config.yaml`     | User configuration                                |
| `~/.config/sparkrun/clusters/*.yaml` | Named cluster definitions                         |
| `~/.config/sparkrun/registries.yaml` | Custom recipe registry list                       |
| `~/.cache/sparkrun/registries/`      | Git-cloned recipe registries                      |
| `~/.cache/sparkrun/jobs/`            | Job metadata (cluster_id → recipe mapping)        |
| `~/.cache/sparkrun/pending/`         | PID lock files for in-progress operations         |
| `~/.cache/sparkrun/failures/`        | Full, redacted output of the latest hook failure per workload and host |
| `~/.cache/huggingface/`              | HuggingFace model cache (mounted into containers) |

Readiness budgets live under `readiness:` in `config.yaml`
(`port_timeout_s` / `health_timeout_s`, `0` = unbounded) — raise
`port_timeout_s` for engines with long graph-capture phases; see Launch
Timing above.

The live-monitor history window is `monitor.history_points` (default 120
samples per host; a non-positive value falls back to the default).

Recipe hook commands are bounded by `hooks.timeout_s` (default 3600, no
unbounded spelling: a non-positive value falls back to the default). An
entry may set its own as `{command: ..., timeout: N}`; `timeout: 0` there,
and only there, means no limit (no watchdog, no control-side timeout), so
unbounded is always a per-command decision written in the recipe. The deadline is
enforced **inside the container** (`hooks.timed_hook_script`: the hook in
its own process group, a bash watchdog that TERMs then KILLs it), because
killing the ssh / `docker exec` client leaves the hook running. Pure bash
on purpose: busybox `timeout` signals only its direct child. `post_commands`
run in their own session and are killed as a group. Entry shapes are
checked by one predicate (`hook_entry_problems`), shared by `recipe
validate` and the runner.

HuggingFace Hub budgets live under `hub:` (`timeout_s` per request,
`metadata_budget_s` for the whole advisory phase, `0` = unbounded — see Hub
Metadata Budget above). Note the asymmetry with `readiness.*`: a non-positive
`timeout_s` falls back to the default rather than meaning "unbounded", because
an unbounded Hub client is the defect and has no spelling.

### Feature Flags (`core/features.py`)

Channel-aware gating for experimental plugins and behavior. Each `FeatureFlag`
(registered in the module-level `FEATURE_FLAGS` registry) carries a
`description`, per-channel `channel_defaults`, and a baseline `default`.
`is_feature_enabled(name, config=…)` resolves with precedence: env override
(`SPARKRUN_FEATURE_<NAME>`, dots→underscores) → `features.<name>` in
`config.yaml` → per-channel default → baseline → fail-closed for unknown flags.

The active channel reuses the release channel from `core/channels.py`
(`stable`/`beta`/`alpha`): `SparkrunConfig.feature_channel` reads
`features.channel`, falling back to `self_update.channel`. Via `channel_defaults`
a flag can be on-by-default for `alpha` while off for `stable`/`beta`. The
built-in flags — `executor.local` and `executor.k8s` (gating the corresponding
experimental executors), `cli.setup.k8s` (gating the entire `sparkrun setup
k8s` command group), `cli.setup.tailscale` (gating the `sparkrun setup
tailscale` group), and `transports.thunder` (gating the Thunder Compute
transport + `cluster import thunder`) — are off by default on **every** channel;
enable them explicitly per-flag. `builder.uv_venv` is the first flag to use
`channel_defaults` for a *plugin* rather than for visibility: off on `stable`,
on for `beta`/`alpha` (see Environment Builders below). The `setup k8s` group self-gates in its Click
callback (raises pointing at `setup features enable cli.setup.k8s`) and hides
itself from `setup --help` unless the flag resolves on at import; `setup
tailscale` and `cluster import thunder` gate the same way
(`cli.setup.tailscale` / `transports.thunder`), and the Thunder transport also
fails closed at use in `transports.prepare_cluster_transport` so an
already-imported Thunder cluster can't run once the flag is off.

**Docker gate (`executor.docker`)**: the default executor gates like every other
one — for uniformity and a future opt-out — but ships **enabled on every channel**
(`default=True`, no channel overrides). Disabling it (`features.executor.docker:
false`) removes docker from `list_executors()` / explicit selection, and the
baseline-default resolution honors that: `_resolve_executor_name` no longer
hard-codes `"docker"` when no layer names an executor — `_default_executor_name`
returns docker when enabled, else the sole enabled executor, else raises "name
one / set `default_executor`" (never silently runs on a disabled backend).

**Runtime gates (`runtime.*`)**: every in-tree runtime declares
`RuntimePlugin.required_feature_flag`, one flag per engine family
(`runtime.vllm` covers vllm-ray, vllm-distributed and eugr-vllm; then
`runtime.sglang`, `.llama_cpp`, `.trtllm`, `.atlas`, `.modular_max`,
`.tokenary`). All default on, on every channel, except `runtime.tokenary`
(experimental, off everywhere). A gated-off runtime hides itself through
`is_multi_extension` and is recorded in `runtimes.base.GATED_OFF_RUNTIMES` at
registration, so `get_runtime` raises `RuntimeUnavailableError` (a
`ValueError`, naming the flag) rather than "Unknown runtime", and `recipe
validate` reports `runtime-disabled`, not `unknown-runtime`: the recipe is
fine, the install has the engine switched off. Tests that resolve tokenary
through the registry must enable it (subprocess, as in `TestRuntimeGates`).

**Gateway gates**: see Inference Gateway above for the defaults (stated once
there). Exclusivity ("one gateway at a time") is arbitrated at *resolution*, not
by the flag registry.

**Visibility-only gate**: `cli.setup.features` (via `channel_defaults`, **on for
`beta`/`alpha`, off for `stable`**) is different — it does NOT gate execution.
The `setup features` group is always functional; the flag only decides whether it
appears in `setup --help` (`@setup.group("features", hidden=not
_setup_features_visible_at_import())`, no callback raise). So a stable user can
still run `setup features enable <flag>` even though the group is hidden.

**Plugin gating**: a plugin opts in by setting `required_feature_flag = "<flag>"`
(e.g. on `LocalExecutor`/`K8sExecutor`) and self-gates via `is_multi_extension` —
SAF only exposes a multi-extension plugin through `get_extensions` when that hook
returns True, so a gated plugin stays in the plugin registry but is absent from
`list_executors()`, tab-completion, and resolution. `core.bootstrap` stays a pure
discovery loop (no config reads); the gate resolves config itself via
`features.feature_gate_enabled` at registration time (env overrides
short-circuit before any file read). The decision is frozen per-process, which
is fine for the one-shot CLI. An explicitly-requested but gated/unknown executor
raises `ExecutorUnavailableError` (never a silent docker fallback); teardown of a
job whose executor was later disabled will also fail — the accepted cost of
relying on an experimental, opt-in feature.

Manage via `sparkrun setup features {list,enable,disable,reset}` (advanced, under
`setup`). Example `config.yaml`:

```yaml
features:
  channel: alpha          # optional; defaults to self_update.channel
  executor.k8s: true      # explicit per-flag override (beats channel default)
  executor.local: true
```

Tests: the `isolate_stateful` conftest fixture force-enables the two executor
flags via env so the legacy executor suite (which predates gating) keeps
passing. `tests/test_features.py` unit-tests the gate directly
(`K8sExecutor().is_multi_extension(...)`) and exercises exclusion end-to-end in a
clean subprocess (SAF exposes `is_multi_extension` once at registration and the
registry is process-global, so a plugin can't be re-hidden mid-process).

**`sparkrun daemon help` renders the operation catalog**
(`cli/_daemon_help.py`). There is one catalog,
`core.daemon_registry.operation_catalog`, which `GET /v1/ops` also serves, so the
reference can never list an operation the daemon lacks. Without `--url`/`--socket`
it initializes the application and `register_core_ops()` exactly as the server's
lifespan does. Text comes from the library rather than a second copy
(`daemon/op_docs.py`):
- an op's description is `DESCRIPTIONS` → its `sparkrun.api` target's docstring
  summary → the generic fallback;
- field notes come from the target's `Args:` section and, for options-model ops
  (`workloads.run` takes `RunOptions`), the model's attribute docstrings across
  its MRO, plus `ADAPTER_FIELD_DOCS` for fields the daemon adapter adds;
- `core_targets()` maps every core op to its target (`SPECS`, `OPTION_SPECS`,
  `special_ops.SPECIAL_TARGETS`, model-cache bindings, `workloads.workload_target`);
  a new op family belongs there.

`_describe` is `lru_cache`d because a description is part of an op's definition:
an equal re-registration must stay equal after a test double replaces the library
attribute. `test_daemon_help` fails on any core op with a generic or duplicate
description, which is what makes a reference worth reading.

**`api` never imports `sparkrun.daemon` for shared types**: the job-store
`Conflict` lives in `core.coordination` (re-exported by `daemon.jobs`);
`tests/test_api_daemon_layering.py` guards it.

### Retiring legacy readers

Old saved data is read until a verified migration exists. Do not delete a legacy
reader because a CLI deprecation window elapsed. Each removal needs versioned
fixtures from supported releases, an implemented converter or recovery path
shipped for at least one release, and a release note naming the supported source
versions. Readers that must stay until then:

| Data | What removal requires |
| --- | --- |
| Unlabelled sparkrun containers, k8s ownership, historical local PID/log paths, old exported services | Explicit adoption into canonical ownership/metadata (or an operator recovery command that can inspect and stop them), resolved against the application/config identity. Never auto-adopt foreign or ambiguous resources; test interrupted adoption and stale metadata. |
| Benchmark IDs, older host fields, saved specification, restored timestamps | A versioned state converter (preview + backup) preserving IDs, completed measurements, pending tasks, original timestamps and provenance; migrate-twice and resume-only-pending tests; never overwrite a newer unsupported schema. |
| `BenchmarkStateSnapshot.extras` | Move each integration's data into its own `context.data` namespace. Arena reads the historical `submission_id` on resume, so a retried migration must never mint a second submission ID or duplicate an upload. |
| v1 recipe fields/topology, `eugr-vllm`, persisted `cluster_config` | Audit registries and saved snapshots; a converter to canonical fields that reports ambiguous translations; compare resolved commands, images, placement, env, workload identity and stop/log lookup before and after. |

A converter inventories without writes (no credentials in reports, no probing of
unrelated application roots), previews deterministically, backs up, applies under
the per-state lock with atomic replacement (journaled across files), verifies IDs
and references, and keeps the original until the operator confirms. Never silently
regenerate an identity. User-facing CLI retirement windows live in
`docs/UPGRADING_0_4.md`.

### Testing Patterns

Tests use pytest with `pytest-timeout`: each test has a 120-second wall-clock limit and a stack dump after 60 seconds.
These are hang guards; external I/O still needs a fixture. The `conftest.py` provides an `isolate_stateful` autouse fixture that redirects
SAF's stateful root to `tmp_path`, preventing tests from touching `~/.config/sparkrun/`. The bootstrap singleton (
`_variables`) is reset between tests. All core module imports in tests use `sparkrun.core.*` paths (e.g.,
`from sparkrun.core.registry import RegistryManager`).

`sparkrun.api` re-exports returned core types lazily through a module `__getattr__`
(`_LAZY_TYPES`); add new ones there rather than importing their modules eagerly,
which every `import sparkrun.api` (including shell completion) would pay for.

Mock SSH/Docker operations in tests so no real hosts are needed. Common fixtures: `tmp_recipe_dir` (creates
sample v1/v2 recipes), `cluster_dir`, `hosts_file`, `v` (initialized SAF Variables instance).

**Keep tests isolated from the developer's state and external services.** `isolate_stateful` redirects state and
stubs registry downloads; other fixtures control locality, metadata, and test-specific SSH/Docker boundaries:

| Guard                                                          | What it prevents                                                                                    |
|----------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| `DEFAULT_CONFIG_DIR` → `tmp_path` (+ `STATEFUL_ROOT`)          | reading the developer's clusters / registries / default hosts                                        |
| `DEFAULT_CACHE_DIR` → `tmp_path` (+ `pending_ops`, `tuning._common`, which bind it at import) | reading *live* state — `ProxyEngine` defaults `state_dir` to `DEFAULT_CACHE_DIR/proxy`, so a test would report on (and `stop()` would SIGTERM) a really-running proxy |
| `BOOTSTRAP_REGISTRY_URLS` → `[]`                               | first-run manifest discovery git-cloning three GitHub repos                                          |
| `RegistryManager._clone_or_pull` → stub                        | every other registry `git clone` / `fetch`                                                           |
| `SPARKRUN_TEST_RUNTIME_STATE_ROOT` → per-test dir (`isolate_runtime_state`) | writing leases into the real `~/.sparkrun-runtime`, and a live lease there (another suite, an orphaned worker, a real daemon) failing every core-update guard test |

Registry git previously cost seconds per test, hidden by an already-populated real registry cache. Locality detection
and advisory Hub metadata also introduced repeated DNS, HTTP, and subprocess delays. Profile with
`.venv/bin/python -m pytest --durations=40` when investigating slow tests; suite runtime varies with the machine.

Consequences for writing tests:

- **Never assume a registry recipe exists.** Recipes must be created locally — a flat `*.yaml` in a `monkeypatch.chdir`
  target (needs `model` + `container` + a resolvable `runtime` to pass `is_recipe_file`), or a direct path passed to a
  command (`find_recipe` resolves paths before registries).
- Tests that assert on **git argv** take the `real_registry_git` fixture, which restores the real `_clone_or_pull`;
  they stay hermetic by mocking `subprocess.run` themselves.
- Tests that exercise **manifest discovery** supply their own URLs (`bootstrap_urls` in `test_registry.py`) and mock
  `_discover_manifest_entries`.
- Assert against `<module>.DEFAULT_CACHE_DIR` rather than an import-time copy, which would be the real path.
- `fast_locality_probes` treats only loopback names as local. Placement tests declare other local hosts explicitly.
  Tests of the production helper request `real_locality_probes` and mock socket/interface boundaries themselves.
- `offline_hub_metadata` makes `hf_hub_download`, `model_info`, and `list_repo_tree` report missing metadata unless a
  test provides a response. This keeps budget/cache/fallback behavior active without switching product offline policy.
  Model/revision tests supply their own public Hub-client mocks; weight downloads still need explicit mocks.
- Use `idle_occupancy` for tests that do not exercise scheduling admission. Occupancy tests supply their own snapshots.
- **Runtime-lease state is redirected by an environment variable, not a monkeypatch**, because daemon workers and
  `python -c` children must meet the test process in the same directory. `core/runtime_lease.py` resolves its root
  from the OS account database and ignores HOME/XDG/TMPDIR on purpose; the test variable is the one exception, and it
  is honored only while `PYTEST_VERSION` is also set (pytest exports it for the session), so a stray export is inert
  outside a test run. Under it the legacy temp roots are empty too. Tests of the production resolution request
  `real_runtime_state` and patch `_account_home` / `tempfile.gettempdir` themselves. A spawner that builds a child
  environment from scratch (the systemd worker path) must forward both variables.
- **Detached children are a test's to kill.** Daemon workers run in their own session by design, so stopping the test
  server leaves them running; the `binding` fixture in `test_daemon.py` kills whatever still names the binding's
  config path (and its descendants) at teardown, which also runs on failure and Ctrl-C. A test whose child ignores
  SIGTERM kills it in a `finally`. Only a SIGKILLed pytest still leaks, and then into its own temp dirs.
- Stub backoff or grace-period sleeps when asserting retry counts or termination escalation. Keep real elapsed-time
  checks in tests whose contract is concurrency, deadlines, or cancellation. Mock hardware/diagnostic probes and
  external-tool version detection in CLI wiring tests.

Test files cover: benchmarking, bootstrap, CLI commands, CLI recipe integration, cluster manager, config, distribution,
Docker command generation, GGUF handling, host resolution, InfiniBand, networking, orchestration primitives, recipes,
registry (including manifest discovery, fallback merging, shared clones, and reserved name enforcement), runtimes,
embedded scripts, SSH execution, kernel tuning, and VRAM estimation.

### Companion Packages

- **`sparkrun-cc-plugin/`** — Claude Code commands for run/stop/status/list, benchmark, monitor, proxy, and setup; shared CLI reference skills are `workloads`, `configuration`, `registry`, `recipes`, and `plugins`. Run `python3 scripts/sync-assistant-plugins.py` after editing skills or commands to regenerate the OpenClaw and oh-my-pi references with their tool-specific guidance. `tests/test_assistant_plugin_contracts.py` checks parity and parses examples without dispatching operations.
- **`sparkrun-omp-plugin/`** — oh-my-pi plugin: the same commands plus skills, generated from the Claude Code source by `scripts/sync-assistant-plugins.py` and installed through `.omp-plugin/marketplace.json`. It has no `package.json`; omp's `bash` tool runs the CLI directly.

## Key Dependencies

- **`scitrera-app-framework`** (SAF) — Plugin system, lifecycle, variables/config management
- **`vpd`** — YAML reading (`read_yaml`) and command template placeholder substitution (`arg_substitute`)
- **`click`** — CLI framework
- **`huggingface_hub`** — Model downloading (`snapshot_download`)
- **`pyyaml`** — YAML parsing for recipes, clusters, registries
