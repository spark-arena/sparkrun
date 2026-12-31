"""Unit tests for sparkrun.runtimes.infernix (InfernixRuntime)."""

from __future__ import annotations

import os
import shlex
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest

from sparkrun.core.hardware import AcceleratorSpec, HostHardware
from sparkrun.core.launcher import report_unmapped_config_keys
from sparkrun.core.prometheus_text import parse_prometheus_text
from sparkrun.core.readiness import (
    ANTHROPIC_MESSAGES_STREAM,
    OPENAI_CHAT_STREAM,
    OPENAI_RESPONSES_STREAM,
)
from sparkrun.core.recipe import Recipe, extract_served_model_name_from_command, resolve_runtime
from sparkrun.core.runtime_metrics import RuntimeMetricsContext, WellKnownMetrics as M
from sparkrun.models.runtime import validate_runtime_command
from sparkrun.runtimes.infernix import InfernixRuntime


def _recipe(model: str = "/models/qwen4.infernix", defaults: dict | None = None, **extra) -> Recipe:
    data: dict = {
        "recipe_version": "2",
        "name": "test-infernix",
        "model": model,
        "runtime": "infernix",
    }
    if defaults is not None:
        data["defaults"] = defaults
    data.update(extra)
    return Recipe.from_dict(data)


def _spark_hw() -> HostHardware:
    return HostHardware(accelerators=[AcceleratorSpec(vendor="nvidia", model="gb10")])


def _generic_hw() -> HostHardware:
    return HostHardware(accelerators=[AcceleratorSpec(vendor="nvidia", model="rtx-pro-6000")])


# --- identity, capabilities, readiness, container defaults ---


def test_infernix_identity_and_capabilities():
    rt = InfernixRuntime()
    assert rt.runtime_name == "infernix"
    assert rt.required_feature_flag == "runtime.infernix"
    assert rt.requires_capability == frozenset({"cuda"})
    assert rt.cluster_strategy() == "native"
    assert rt.replica_service_domains is True
    assert rt.supports_heterogeneous_images is True
    assert rt.native_rendezvous_port(_recipe()) is None


def test_infernix_readiness_and_native_apis():
    rt = InfernixRuntime()
    assert rt.readiness_health_path == "/health"
    assert rt.readiness_styles == (
        OPENAI_CHAT_STREAM,
        OPENAI_RESPONSES_STREAM,
        ANTHROPIC_MESSAGES_STREAM,
    )
    assert rt.native_api_options() == ["chat_completions", "responses", "messages"]
    assert rt.native_apis(_recipe()) == ["chat_completions", "responses", "messages"]

    narrowed = _recipe(metadata={"native_apis": ["chat_completions"]})
    assert rt.native_apis(narrowed) == ["chat_completions"]


def test_infernix_container_resolution():
    rt = InfernixRuntime()
    assert rt.resolve_container(_recipe(), host_hardware=_spark_hw()) == "ghcr.io/studie-tech/gameasset-infer:latest"
    # Generic NVIDIA hosts have no hardcoded image; recipes set upstream/custom images explicitly.
    assert rt.resolve_container(_recipe(), host_hardware=_generic_hw()) == ""
    # Explicit upstream or custom image always wins.
    upstream = _recipe(container="ghcr.io/example/upstream-infernix:v1")
    assert rt.resolve_container(upstream, host_hardware=_spark_hw()) == "ghcr.io/example/upstream-infernix:v1"


# --- direct .infernix file command construction ---


def test_infernix_direct_file_command_generation():
    rt = InfernixRuntime()
    recipe = _recipe(
        model="/models/qwen4.infernix",
        defaults={
            "host": "0.0.0.0",
            "port": 8080,
            "max_model_len": 262144,
            "max_num_seqs": 10,
            "kv_cache_dtype": "fp8",
            "kv_capacity": 1572864,
            "served_model_name": "qwen4-35b-a3b",
            "expert_a4_activations": True,
            "a8_activations": False,
            "fast_path": ["screened-lm-head", "hc-i8-residual", "fp16-gdn-state"],
            "ngram_volume": "/models/qwen4.infernix.ngram",
            "ngram_residency": "ram",
            "spec": "dflash2",
            "draft_model": "/models/dflash2.infernix",
            "draft_tokens": "auto",
        },
    )

    cmd = rt.generate_command(recipe, {}, is_cluster=False)
    tokens = shlex.split(cmd)
    assert tokens[:2] == ["infernix-serve", "/models/qwen4.infernix"]
    assert "--host" in tokens and tokens[tokens.index("--host") + 1] == "0.0.0.0"
    assert "--port" in tokens and tokens[tokens.index("--port") + 1] == "8080"
    assert "--max-context" in tokens and tokens[tokens.index("--max-context") + 1] == "262144"
    assert "--max-concurrency" in tokens and tokens[tokens.index("--max-concurrency") + 1] == "10"
    assert "--kv-dtype" in tokens and tokens[tokens.index("--kv-dtype") + 1] == "fp8"
    assert "--kv-capacity" in tokens and tokens[tokens.index("--kv-capacity") + 1] == "1572864"
    assert "--model-id" in tokens and tokens[tokens.index("--model-id") + 1] == "qwen4-35b-a3b"
    assert "--expert-a4-activations" in tokens
    assert "--a8-activations" not in tokens
    assert "--ngram-volume" in tokens and tokens[tokens.index("--ngram-volume") + 1] == "/models/qwen4.infernix.ngram"
    assert "--draft-model" in tokens and tokens[tokens.index("--draft-model") + 1] == "/models/dflash2.infernix"

    # Repeatable --fast-path emits one flag per entry.
    fp_vals = [tokens[i + 1] for i, t in enumerate(tokens) if t == "--fast-path"]
    assert fp_vals == ["screened-lm-head", "hc-i8-residual", "fp16-gdn-state"]


def test_infernix_native_key_aliases():
    rt = InfernixRuntime()
    recipe = _recipe(
        model="/models/m.infernix",
        defaults={
            "max_context": 65536,
            "max_concurrency": 4,
            "kv_dtype": "int8",
            "model_id": "custom-alias",
            "fast_path": "screened-lm-head",
        },
    )
    tokens = shlex.split(rt.generate_command(recipe, {}, is_cluster=False))
    assert tokens[tokens.index("--max-context") + 1] == "65536"
    assert tokens[tokens.index("--max-concurrency") + 1] == "4"
    assert tokens[tokens.index("--kv-dtype") + 1] == "int8"
    assert tokens[tokens.index("--model-id") + 1] == "custom-alias"
    assert tokens[tokens.index("--fast-path") + 1] == "screened-lm-head"


def test_infernix_command_template_and_skip_keys():
    rt = InfernixRuntime()
    recipe = _recipe(
        model="/models/m.infernix",
        defaults={"port": 9000, "served_model_name": "my-qwen", "expert_a4_activations": True},
        command="infernix-serve {model} --port {port} --expert-a4-activations",
    )
    cmd = rt.generate_command(recipe, {}, is_cluster=False)
    assert "infernix-serve /models/m.infernix --port 9000" in cmd
    assert "--model-id my-qwen" in cmd

    stripped = rt.generate_command(
        recipe,
        {},
        is_cluster=False,
        skip_keys={"served_model_name", "expert_a4_activations"},
    )
    assert "--model-id" not in stripped
    assert "--expert-a4-activations" not in stripped

    # Template without explicit served_model_name defaults --model-id to recipe.model.
    default_id_recipe = _recipe(
        model="GameAsset-dev/Qwen4-35B-A3B",
        command="infernix-serve /models/qwen4.infernix --port 8000",
    )
    default_cmd = rt.generate_command(default_id_recipe, {}, is_cluster=False)
    assert "--model-id GameAsset-dev/Qwen4-35B-A3B" in default_cmd

    # Template with inline --model-id keeps its inline value.
    inline_id_recipe = _recipe(
        model="GameAsset-dev/Qwen4-35B-A3B",
        command="infernix-serve /models/qwen4.infernix --model-id inline-alias --port 8000",
    )
    inline_cmd = rt.generate_command(inline_id_recipe, {}, is_cluster=False)
    assert inline_cmd.count("--model-id") == 1
    assert "--model-id inline-alias" in inline_cmd


def test_infernix_defaults_model_id_to_recipe_model():
    rt = InfernixRuntime()
    recipe = _recipe(model="/models/qwen4.infernix", defaults={"port": 8000})
    tokens = shlex.split(rt.generate_command(recipe, {}, is_cluster=False))
    assert tokens[tokens.index("--model-id") + 1] == "/models/qwen4.infernix"

    skipped = shlex.split(rt.generate_command(recipe, {}, is_cluster=False, skip_keys={"served_model_name"}))
    assert "--model-id" not in skipped


def test_infernix_command_binary_override():
    rt = InfernixRuntime()
    recipe = _recipe(
        model="/models/m.infernix",
        defaults={"command_binary": "/opt/infernix/bin/infernix-serve", "port": 8001},
    )
    tokens = shlex.split(rt.generate_command(recipe, {}, is_cluster=False))
    assert tokens[:2] == ["/opt/infernix/bin/infernix-serve", "/models/m.infernix"]
    assert "--command-binary" not in tokens


# --- Hugging Face / prepared snapshot resolution (executed via real /bin/sh) ---


def test_infernix_hf_resolver_finds_model_ngram_and_draft(tmp_path):
    """Execute the generated POSIX sh launcher against a simulated HF cache."""
    hub = tmp_path / "hf" / "hub"
    model_snap = hub / "models--GameAsset-dev--Qwen4-35B-A3B-NVFP4-QAT" / "snapshots" / "rev111"
    (model_snap / "infernix").mkdir(parents=True)
    main_file = model_snap / "infernix" / "Qwen4-35B-A3B-NVFP4-QAT.infernix"
    ngram_file = model_snap / "infernix" / "Qwen4-35B-A3B-NVFP4-QAT.infernix.ngram"
    main_file.write_bytes(b"INFX")
    ngram_file.write_bytes(b"NGRM")
    refs = hub / "models--GameAsset-dev--Qwen4-35B-A3B-NVFP4-QAT" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("rev111")

    draft_snap = hub / "models--GameAsset-dev--Qwen4-DFlash2" / "snapshots" / "rev222"
    draft_snap.mkdir(parents=True)
    draft_file = draft_snap / "dflash2.infernix"
    draft_file.write_bytes(b"DRFT")
    drefs = hub / "models--GameAsset-dev--Qwen4-DFlash2" / "refs"
    drefs.mkdir(parents=True)
    (drefs / "main").write_text("rev222")

    # Tiny fake binary that prints its argv line-by-line so we verify exact exec args.
    fake_bin = tmp_path / "fake-infernix-serve"
    fake_bin.write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
    fake_bin.chmod(0o755)

    rt = InfernixRuntime()
    recipe = _recipe(
        model="GameAsset-dev/Qwen4-35B-A3B-NVFP4-QAT",
        defaults={
            "command_binary": str(fake_bin),
            "port": 8000,
            "kv_dtype": "fp8",
            "spec": "dflash2",
            "draft_model": "GameAsset-dev/Qwen4-DFlash2",
        },
    )

    overrides = {
        "_prepared_model_path": str(model_snap),
        "_prepared_model_revision": "rev111",
        "_prepared_draft_model_path": str(draft_snap),
    }
    cmd = rt.generate_command(recipe, overrides, is_cluster=False)

    # Prepared snapshot path must pass sparkrun's validate_runtime_command check.
    validate_runtime_command(recipe, overrides, rt, cmd)

    env = {**os.environ, "HF_HUB_CACHE": str(hub)}
    proc = subprocess.run(shlex.split(cmd), capture_output=True, text=True, env=env, check=True)
    argv = proc.stdout.splitlines()
    assert argv[0] == str(main_file)
    assert "--model-id" in argv and argv[argv.index("--model-id") + 1] == "GameAsset-dev/Qwen4-35B-A3B-NVFP4-QAT"
    assert "--ngram-volume" in argv and argv[argv.index("--ngram-volume") + 1] == str(ngram_file)
    assert "--draft-model" in argv and argv[argv.index("--draft-model") + 1] == str(draft_file)
    assert "--kv-dtype" in argv and argv[argv.index("--kv-dtype") + 1] == "fp8"


def test_infernix_hf_resolver_picks_largest_artifact_across_symlinks_and_spaces(tmp_path):
    """When model_file is unset, pick the largest .infernix file (e.g. main over draft)."""
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    small_blob = blobs / "small_draft"
    small_blob.write_bytes(b"D" * 128)
    big_blob = blobs / "big_main"
    big_blob.write_bytes(b"M" * 4096)

    snap = tmp_path / "snap with spaces"
    snap.mkdir()
    # Alphabetically earlier smaller artifact (simulates a co-located DFlash2 draft).
    (snap / "A-DFlash2.infernix").symlink_to(small_blob)
    main_link = snap / "Z-Qwen4 Main.infernix"
    main_link.symlink_to(big_blob)

    fake_bin = tmp_path / "fake-infernix-serve"
    fake_bin.write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
    fake_bin.chmod(0o755)

    rt = InfernixRuntime()
    recipe = _recipe(
        model="org/combined-repo",
        defaults={"command_binary": str(fake_bin), "port": 8000},
    )
    cmd = rt.generate_command(recipe, {"_prepared_model_path": str(snap)}, is_cluster=False)
    proc = subprocess.run(shlex.split(cmd), capture_output=True, text=True, check=True)
    argv = proc.stdout.splitlines()
    assert argv[0] == str(main_link)
    assert argv[argv.index("--model-id") + 1] == "org/combined-repo"


def test_infernix_hf_resolver_honors_model_file_and_ngram_disable(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "alpha.infernix").write_bytes(b"A")
    target = snap / "beta-fast.infernix"
    target.write_bytes(b"B")
    (snap / "beta-fast.infernix.ngram").write_bytes(b"N")

    fake_bin = tmp_path / "fake-infernix-serve"
    fake_bin.write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
    fake_bin.chmod(0o755)

    rt = InfernixRuntime()
    recipe = _recipe(
        model="org/multi-artifact-repo",
        defaults={
            "command_binary": str(fake_bin),
            "model_file": "beta-fast.infernix",
            "ngram_volume": False,
        },
    )
    cmd = rt.generate_command(recipe, {"_prepared_model_path": str(snap)}, is_cluster=False)
    proc = subprocess.run(shlex.split(cmd), capture_output=True, text=True, check=True)
    argv = proc.stdout.splitlines()
    assert argv[0] == str(target)
    assert "--ngram-volume" not in argv


def test_infernix_hf_resolver_fails_loudly_when_missing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    rt = InfernixRuntime()
    recipe = _recipe(model="org/empty", defaults={"command_binary": "echo"})
    cmd = rt.generate_command(recipe, {"_prepared_model_path": str(empty)}, is_cluster=False)
    proc = subprocess.run(shlex.split(cmd), capture_output=True, text=True)
    assert proc.returncode != 0
    assert "could not locate .infernix artifact" in proc.stderr


# --- parallelism, validation, multi-node replicas ---


def test_infernix_world_size_and_validation():
    rt = InfernixRuntime()
    p_solo = SimpleNamespace(tensor_parallel=1, pipeline_parallel=1, expert_parallel=1, context_parallel=1, data_parallel=1)
    assert rt.world_size(p_solo, recipe=_recipe(), cluster=None) == 1

    p_dp = SimpleNamespace(tensor_parallel=1, pipeline_parallel=1, expert_parallel=1, context_parallel=1, data_parallel=4)
    assert rt.world_size(p_dp, recipe=_recipe(defaults={"data_parallel": 4}), cluster=None) == 4

    p_tp = SimpleNamespace(tensor_parallel=2, pipeline_parallel=1, expert_parallel=1, context_parallel=1, data_parallel=1)
    with pytest.raises(ValueError, match="one GPU per process"):
        rt.world_size(p_tp, recipe=_recipe(defaults={"tensor_parallel": 2}), cluster=None)

    assert rt.validate_recipe(_recipe()) == []
    assert rt.validate_recipe(_recipe(defaults={"data_parallel": 2})) == []
    issues = rt.validate_recipe(_recipe(defaults={"tensor_parallel": 2}))
    assert any("one GPU per process" in str(i) for i in issues)


def test_infernix_cluster_replicas_delegate_to_native_orchestrator():
    rt = InfernixRuntime()
    recipe = _recipe(model="/models/qwen4.infernix", defaults={"port": 8000, "data_parallel": 2})
    hosts = ["10.0.0.1", "10.0.0.2"]

    for rank in range(2):
        cmd = rt.generate_node_command(recipe, {}, head_ip="10.0.0.1", num_nodes=2, node_rank=rank, hosts=hosts)
        assert cmd.startswith("infernix-serve /models/qwen4.infernix")
        assert "--port 8000" in cmd

    with mock.patch.object(rt, "_run_native_cluster", return_value=0) as run_native:
        rc = rt._run_cluster(hosts, "ghcr.io/studie-tech/gameasset-infer:latest", recipe=recipe, cluster_id="inf0")
    assert rc == 0
    run_native.assert_called_once()

    with mock.patch.object(rt, "_stop_native_cluster", return_value=0) as stop_native:
        rc = rt._stop_cluster(hosts, "inf0")
    assert rc == 0
    stop_native.assert_called_once()


# --- prepare(), api_key, command-hint auto-detection, known keys, metrics ---


def test_infernix_prepare_adds_hf_draft_model_only():
    rt = InfernixRuntime()
    hf_recipe = _recipe(
        model="GameAsset-dev/Qwen4-35B-A3B-NVFP4-QAT",
        defaults={"draft_model": "GameAsset-dev/Qwen4-DFlash2", "draft_model_revision": "abc123"},
    )
    rt.prepare(hf_recipe, ["10.0.0.1"])
    models = [(e.name, e.revision) for e in hf_recipe.distribution_config.models.entries]
    assert ("GameAsset-dev/Qwen4-DFlash2", "abc123") in models

    local_recipe = _recipe(
        model="/models/m.infernix",
        defaults={"draft_model": "/models/dflash2.infernix"},
    )
    rt.prepare(local_recipe, ["10.0.0.1"])
    assert not any(e.name == "/models/dflash2.infernix" for e in local_recipe.distribution_config.models.entries)


def test_infernix_api_key_resolution():
    rt = InfernixRuntime()
    assert rt.resolve_api_key(_recipe(defaults={"api_key": "sk-default"})) == "sk-default"
    assert rt.resolve_api_key(_recipe(defaults={"api_key": "sk-default"}), {"api_key": "sk-cli"}) == "sk-cli"
    assert rt.resolve_api_key(_recipe(env={"INFERNIX_API_KEY": "sk-env"})) == "sk-env"
    assert rt.resolve_api_key(_recipe(command="infernix-serve /m.infernix --api-key sk-inline")) == "sk-inline"
    assert rt.resolve_api_key(_recipe()) is None


def test_infernix_command_hint_and_served_name_extraction():
    raw = {"name": "hint", "model": "org/m", "command": "infernix-serve /m.infernix --model-id my-qwen --kv-dtype fp8"}
    assert resolve_runtime(raw) == "infernix"
    assert extract_served_model_name_from_command(raw["command"]) == "my-qwen"

    abs_raw = {"name": "hint2", "model": "org/m", "command": "/usr/local/bin/infernix-serve /m.infernix --port 8000"}
    assert resolve_runtime(abs_raw) == "infernix"

    exec_raw = {"name": "hint3", "model": "org/m", "command": "exec /opt/infernix/bin/infernix-serve /m.infernix --port 8000"}
    assert resolve_runtime(exec_raw) == "infernix"


def test_infernix_known_config_keys_no_false_positives():
    rt = InfernixRuntime()
    recipe = _recipe(
        model="GameAsset-dev/Qwen4-35B-A3B-NVFP4-QAT",
        defaults={
            "port": 8000,
            "max_model_len": 262144,
            "kv_capacity": 1572864,
            "kv_dtype": "fp8",
            "max_concurrency": 10,
            "prefill_chunk": 4096,
            "host_context_mib": 16384,
            "expert_a4_activations": True,
            "fast_path": ["screened-lm-head", "fp16-gdn-state"],
            "spec": "dflash2",
            "draft_model": "GameAsset-dev/Qwen4-DFlash2",
            "draft_tokens": "auto",
            "ngram_residency": "ram",
            "ngram_draft_tokens": 63,
            "ngram_min_match": 8,
            "reasoning_effort": "high",
            "decode_share": 0.0,
        },
    )
    assert report_unmapped_config_keys(recipe, rt) == []

    bad = _recipe(defaults={"kv_dytpe": "fp8"})
    msgs = report_unmapped_config_keys(bad, rt)
    assert any("kv_dytpe" in m for m in msgs)


def test_infernix_metrics_and_version_commands():
    rt = InfernixRuntime()
    ctx = RuntimeMetricsContext("work", "infernix", ("localhost",), 8000, "serve", "test")
    spec = rt.runtime_metrics_spec(ctx)
    assert spec is not None
    assert spec.format == "prometheus"
    assert spec.path == "/metrics"
    assert {r.name for r in spec.ratios} == {"prefix_cache_hit_ratio"}

    sample = parse_prometheus_text(
        "# HELP infernix_requests_running Running requests\n"
        "# TYPE infernix_requests_running gauge\n"
        'infernix_requests_running{model="qwen4"} 2\n'
        'infernix_requests_waiting{model="qwen4"} 1\n'
        'infernix_prompt_tokens_total{model="qwen4"} 16384\n'
        'infernix_prompt_tokens_cached_total{model="qwen4"} 12288\n'
        'infernix_generation_tokens_total{model="qwen4"} 512\n'
        'vllm:request_success_total{model="qwen4",finished_reason="stop"} 7\n'
    )
    decoded = {m.name: m for m in spec.decode(sample)}
    assert decoded[M.ACTIVE_REQUESTS].value == 2.0
    assert decoded[M.PENDING_REQUESTS].value == 1.0
    assert decoded[M.PREFILL_TOKENS_TOTAL].value == 16384
    assert decoded[M.GENERATED_TOKENS_TOTAL].value == 512
    assert decoded[M.REQUESTS_COMPLETED_TOTAL].value == 7
    assert decoded[M.PREFIX_CACHE_HITS_TOTAL].value == 12288
    assert decoded[M.PREFIX_CACHE_QUERIES_TOTAL].value == 16384

    cmds = rt.version_commands()
    assert "infernix" in cmds
    vocab = rt.log_vocabulary()
    assert vocab is not None
