"""Benchmark tokenizer choice for checkpoints whose root tokenizer is remote code (#352)."""

from __future__ import annotations

import json

import pytest

from sparkrun.benchmarking import _tokenizer
from sparkrun.benchmarking._tokenizer import choose_tokenizer, format_hf_uri, parse_hf_uri

REPO = "kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn"
REMOTE_CODE_CONFIG = {"tokenizer_class": "Qwen4Tokenizer", "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    """A local HF snapshot of *files*; cached_hub_file answers from it, the Hub is never asked."""
    root = tmp_path / "snapshot"

    def make(files: dict[str, object], *, cached=True):
        for name, content in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(content) if isinstance(content, dict) else str(content))

        def cached_hub_file(model, filename, revision=None, cache_dir=None):
            path = root / filename
            return str(path) if cached and path.is_file() else None

        monkeypatch.setattr("sparkrun.models.vram.cached_hub_file", cached_hub_file)
        return root

    def no_hub(*a, **kw):
        raise AssertionError("the Hub must not be asked when the snapshot answers")

    monkeypatch.setattr("sparkrun.models.hub.hub_metadata_call", no_hub)
    return make


def test_hf_uri_round_trip():
    assert parse_hf_uri(format_hf_uri(REPO, "tokenizer-compat/tokenizer.json")) == (REPO, "tokenizer-compat/tokenizer.json", None)
    assert parse_hf_uri(format_hf_uri(REPO, "a/b.json", "abc123")) == (REPO, "a/b.json", "abc123")
    assert parse_hf_uri("gpt2") is None and parse_hf_uri("hf://only-repo") is None


def test_remote_code_root_uses_the_standard_tokenizer_in_a_subfolder(snapshot):
    """The reporter's checkpoint: Qwen4Tokenizer at the root, tokenizer-compat/tokenizer.json beside it."""
    snapshot(
        {
            "config.json": {},
            "tokenizer_config.json": REMOTE_CODE_CONFIG,
            "tokenization_qwen4.py": "",
            "tokenizer-compat/tokenizer.json": {},
            "tokenizer-compat/tokenizer_config.json": {"tokenizer_class": "TokenizersBackend"},
        }
    )
    choice = choose_tokenizer(REPO)
    assert choice.argument == "hf://%s/tokenizer-compat/tokenizer.json" % REPO
    assert choice.warning is None


def test_root_tokenizer_json_needs_nothing(snapshot):
    snapshot({"config.json": {}, "tokenizer.json": {}, "tokenizer_config.json": REMOTE_CODE_CONFIG, "x/tokenizer.json": {}})
    assert choose_tokenizer(REPO) == _tokenizer.TokenizerChoice()


def test_plain_root_config_loads_without_remote_code(snapshot):
    """AutoTokenizer handles a root tokenizer.model; warning there would be noise."""
    snapshot({"config.json": {}, "tokenizer_config.json": {"tokenizer_class": "LlamaTokenizer"}, "tokenizer.model": "x"})
    assert choose_tokenizer(REPO) == _tokenizer.TokenizerChoice()


def test_remote_code_without_an_alternative_warns(snapshot):
    snapshot({"config.json": {}, "tokenizer_config.json": REMOTE_CODE_CONFIG})
    choice = choose_tokenizer(REPO)
    assert choice.argument is None
    assert "approximated" in choice.warning and "-b tokenizer=" in choice.warning


def test_uncached_alternative_offline_names_the_file_to_fetch(snapshot, monkeypatch):
    root = snapshot({"config.json": {}, "tokenizer_config.json": REMOTE_CODE_CONFIG, "tokenizer-compat/tokenizer.json": {}})
    real = _tokenizer.materialize

    def materialize(value, *, offline=False):
        return None if value.endswith("tokenizer-compat/tokenizer.json") else real(value, offline=offline)

    monkeypatch.setattr(_tokenizer, "materialize", materialize)
    choice = choose_tokenizer(REPO, offline=True)
    assert choice.argument is None
    assert "hf download %s tokenizer-compat/tokenizer.json" % REPO in choice.warning
    assert root.exists()


def test_unknown_files_change_nothing(monkeypatch):
    monkeypatch.setattr("sparkrun.models.vram.cached_hub_file", lambda *a, **kw: None)
    assert choose_tokenizer(REPO, offline=True) == _tokenizer.TokenizerChoice()


def test_hub_listing_when_not_cached(monkeypatch, tmp_path):
    """Nothing cached on this machine (a remote cluster's weights): the Hub listing decides."""
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps(REMOTE_CODE_CONFIG))
    monkeypatch.setattr("sparkrun.models.vram.cached_hub_file", lambda *a, **kw: None)
    listed = {"config.json", "tokenizer_config.json", "tokenizer-compat/tokenizer.json"}
    monkeypatch.setattr("sparkrun.models.hub.hub_metadata_call", lambda label, *a, **kw: listed if label == "repo files" else None)
    # Small files are fetched on demand; stand in for that download.
    monkeypatch.setattr(
        _tokenizer, "materialize", lambda value, *, offline=False: str(config) if value.endswith("_config.json") else "/cache/tok.json"
    )
    assert choose_tokenizer(REPO).argument == "hf://%s/tokenizer-compat/tokenizer.json" % REPO


# --------------------------------------------------------------------------
# llama-benchy wiring
# --------------------------------------------------------------------------


class _Recipe:
    model = REPO
    model_revision = None


@pytest.fixture
def framework():
    from sparkrun.benchmarking.llama_benchy import LlamaBenchyFramework

    return LlamaBenchyFramework()


def test_an_explicit_tokenizer_always_wins(framework, monkeypatch):
    monkeypatch.setattr(_tokenizer, "choose_tokenizer", lambda *a, **kw: pytest.fail("must not look anything up"))
    args = {"tokenizer": "my/tokenizer"}
    assert framework.finalize_benchmark_args(args, _Recipe()) == args


def test_gguf_models_are_left_alone(framework, monkeypatch):
    monkeypatch.setattr(_tokenizer, "choose_tokenizer", lambda *a, **kw: pytest.fail("must not look anything up"))
    recipe = _Recipe()
    recipe.model = "org/model-GGUF:Q4_K_M"
    assert framework.finalize_benchmark_args({}, recipe) == {}


def test_finalize_records_a_portable_reference(framework, monkeypatch, caplog):
    reference = "hf://%s/tokenizer-compat/tokenizer.json" % REPO
    monkeypatch.setattr(_tokenizer, "choose_tokenizer", lambda *a, **kw: _tokenizer.TokenizerChoice(argument=reference))
    assert framework.finalize_benchmark_args({"pp": [2048]}, _Recipe()) == {"pp": [2048], "tokenizer": reference}


def test_command_gets_the_cached_file_not_the_reference(framework, monkeypatch, tmp_path):
    local = tmp_path / "tokenizer.json"
    monkeypatch.setattr("sparkrun.benchmarking.llama_benchy.materialize_tokenizer", lambda value: str(local))
    cmd = framework.build_benchmark_command("http://h:8000/v1", REPO, {"tokenizer": "hf://%s/t/tokenizer.json" % REPO})
    assert cmd[cmd.index("--tokenizer") + 1] == str(local)


def test_unavailable_reference_drops_the_flag(framework, monkeypatch):
    """A reference llama-benchy cannot read would fail the run; its own default is better."""
    monkeypatch.setattr("sparkrun.benchmarking.llama_benchy.materialize_tokenizer", lambda value: None)
    cmd = framework.build_benchmark_command("http://h:8000/v1", REPO, {"tokenizer": "hf://%s/t/tokenizer.json" % REPO})
    assert "--tokenizer" not in cmd


def test_plain_tokenizer_values_pass_through(framework):
    cmd = framework.build_benchmark_command("http://h:8000/v1", REPO, {"tokenizer": "/opt/tok"})
    assert cmd[cmd.index("--tokenizer") + 1] == "/opt/tok"


def test_hub_errors_change_nothing(monkeypatch):
    """A gated, private or missing repo must not fail the benchmark."""
    from huggingface_hub.errors import GatedRepoError

    def gated(*a, **kw):
        raise GatedRepoError("gated")

    monkeypatch.setattr("sparkrun.models.vram.cached_hub_file", lambda *a, **kw: None)
    monkeypatch.setattr("huggingface_hub.list_repo_files", gated)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", gated)
    assert choose_tokenizer("org/gated-model") == _tokenizer.TokenizerChoice()
    assert _tokenizer.materialize("hf://org/gated-model/x/tokenizer.json") is None
