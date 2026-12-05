"""Prepared-core architecture lookups never replace the served artifact identity."""

from unittest.mock import Mock

import pytest

from sparkrun.core.recipe import Recipe


@pytest.fixture
def lookups(monkeypatch):
    config = Mock(
        return_value={
            "model_type": "deepseek_v41",
            "quantization_config": {"quant_method": "fp8"},
            "text_config": {
                "model_type": "deepseek_v41_text",
                "num_hidden_layers": 40,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
                "index_head_dim": 128,
                "max_position_embeddings": 1048576,
            },
        }
    )
    monkeypatch.setattr("sparkrun.models.vram.fetch_model_config", config)
    quant = Mock(return_value=None)
    monkeypatch.setattr("sparkrun.models.quantization.fetch_hf_quant_config", quant)
    for method in ("fetch_safetensors_size", "fetch_safetensors_params"):
        monkeypatch.setattr("sparkrun.models.vram." + method, Mock(side_effect=AssertionError("base/core storage is not GPU residency")))
    return config, quant


def recipe(**metadata):
    return Recipe.from_dict(
        {
            "model": "publisher/prepared-core",
            "model_revision": "a" * 40,
            "runtime": "vllm",
            "defaults": {"tensor_parallel": 4},
            "metadata": {"base_model": "org/original", "quantization": "mxfp4", "max_model_len": 65536, **metadata},
        }
    )


def test_base_architecture_has_independent_revision_and_preserves_core_identity(lookups):
    item = recipe(base_model_revision="b" * 40)
    estimate = item.estimate_vram(cache_dir="/hf/cache")
    lookups[0].assert_called_once_with("org/original", revision="b" * 40, cache_dir="/hf/cache")
    lookups[1].assert_called_once_with("publisher/prepared-core", revision="a" * 40, cache_dir="/hf/cache")
    assert (item.model, item.model_revision) == ("publisher/prepared-core", "a" * 40)
    assert estimate.num_layers == 40 and estimate.head_dim == 512
    assert estimate.model_max_len == 1048576
    assert estimate.max_model_len == 65536
    assert estimate.kv_cache_per_token_bytes > 0
    assert estimate.kv_cache_total_gb > 0
    assert estimate.kv_arch == "mla" and estimate.kv_cache_replicated
    assert estimate.model_dtype == "mxfp4"
    assert estimate.model_weights_gb == 0 and not estimate.memory_estimate_complete


def test_core_revision_is_not_used_for_unpinned_base(lookups):
    recipe().estimate_vram()
    assert lookups[0].call_args.kwargs["revision"] is None


def test_explicit_weight_metadata_and_architecture_take_precedence(lookups):
    item = recipe(model_vram=320, num_layers=12)
    estimate = item.estimate_vram({"max_model_len": 4096})
    assert estimate.model_weights_gb == 320
    assert estimate.num_layers == 12
    assert estimate.max_model_len == 4096


def test_disabled_detection_never_queries_the_base(lookups):
    recipe().estimate_vram(auto_detect=False)
    for lookup in lookups:
        lookup.assert_not_called()


def test_reference_and_estimation_context_roundtrip_without_becoming_serving_defaults():
    item = recipe(base_model_revision="b" * 40)
    restored = Recipe.from_dict(item.to_dict())
    assert restored.metadata == item.metadata
    assert "max_model_len" not in restored.defaults
    assert restored.model_revision == "a" * 40


@pytest.mark.parametrize("length", [0, -1, True, "not a number"])
def test_invalid_estimation_context_reports_metadata_warning(length):
    item = recipe(max_model_len=length)
    assert any("metadata.max_model_len" in issue for issue in item.validate_metadata())
    with pytest.raises(ValueError):
        item.estimate_vram(auto_detect=False)


@pytest.mark.parametrize("metadata", [{"base_model": "../invalid"}, {"base_model_revision": 123}, {"base_model_revision": ""}])
def test_invalid_metadata_reference_is_rejected(metadata):
    with pytest.raises(ValueError):
        recipe(**metadata).estimate_vram(auto_detect=False)
