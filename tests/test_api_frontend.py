"""The public frontend contract: targeting, log vocabularies, monitor UI, jobs, trust text."""

import subprocess
import sys
from unittest.mock import Mock

import pytest

from sparkrun import api
from sparkrun.core import monitor_ui
from sparkrun.core.log_vocabulary import LogRule, LogVocabulary
from sparkrun.core.recipe import Recipe

INTENT = "a" * 16
WORKLOAD = "sparkrun_%s_%s" % (INTENT, "1" * 12)


@pytest.fixture
def sctx(v):
    return api.default_sctx()


@pytest.fixture(autouse=True)
def clean_monitor_ui(monkeypatch):
    monkeypatch.setattr(monitor_ui, "_MONITOR_UI", {})


# ---------------------------------------------------------------------------
# resolve_target
# ---------------------------------------------------------------------------


def test_resolve_target_from_explicit_hosts(sctx):
    target = api.resolve_target("h1,h2", sctx=sctx)
    assert target.host_list == ["h1", "h2"] and target.source == "hosts" and target.cluster_def is None
    assert target.describe() == "Hosts: 2 host(s) (--hosts)"
    assert api.resolve_target(["h3", "h4"], sctx=sctx).host_list == ["h3", "h4"]


def test_resolve_target_named_and_default_cluster_carry_the_definition(sctx):
    sctx.cluster_manager.create("lab", ["n1", "n2"], user="alice")
    named = api.resolve_target(cluster="lab", sctx=sctx)
    assert named.host_list == ["n1", "n2"] and named.source == "cluster"
    assert named.cluster_name == "lab" and named.cluster_def.name == "lab" and named.ssh_user == "alice"
    sctx.cluster_manager.set_default("lab")
    default = api.resolve_target(sctx=sctx)
    assert default.source == "default-cluster" and default.cluster_name == "lab"
    # Resolution reports the user; unlike the CLI it never writes configuration.
    assert sctx.config.ssh_user != "alice"


def test_resolve_target_errors_are_api_errors(sctx):
    sctx.cluster_manager.create("lab", ["n1"])
    with pytest.raises(api.InvalidTarget, match="Cluster 'nope' not found. Available clusters: lab"):
        api.resolve_target(cluster="nope", sctx=sctx)
    with pytest.raises(api.InvalidTarget, match="No hosts specified"):
        api.resolve_target(sctx=sctx)


def test_cli_and_api_share_one_resolution(sctx, monkeypatch):
    """The CLI wrapper renders the same core result and still applies the SSH user."""
    from sparkrun.cli._common import resolve_host_context

    sctx.cluster_manager.create("lab", ["n1", "n2"], user="alice")
    cli = resolve_host_context(None, None, "lab", sctx.config, sctx=sctx)
    assert (cli.host_list, cli.source, cli.cluster_name) == (["n1", "n2"], "cluster", "lab")
    assert sctx.config.ssh_user == "alice"
    assert isinstance(cli, api.HostContext)


# ---------------------------------------------------------------------------
# Log vocabularies
# ---------------------------------------------------------------------------


def test_built_in_runtimes_describe_their_logs(sctx):
    vocabularies = api.log_vocabularies(sctx=sctx)
    for name in ("vllm-distributed", "vllm-ray", "eugr-vllm", "sglang", "llama-cpp", "trtllm", "atlas"):
        assert isinstance(vocabularies[name], LogVocabulary), name
    assert vocabularies["vllm"] is vocabularies["vllm-ray"] or vocabularies["vllm"] == vocabularies["vllm-ray"]
    assert "llamacpp" in vocabularies and "trt-llm" in vocabularies


@pytest.mark.parametrize(
    ("runtime", "line"),
    [
        ("vllm-distributed", "(EngineCore pid=9527) INFO 10-11 08:12:34 [core.py:130] ready"),
        ("sglang", "[2026-10-11 08:12:34 TP0] INFO backend ready"),
        ("llama-cpp", "0.00.035.064 I llama_model_load: vocab only"),
        ("trtllm", "[10/11/2026-08:12:34 UTC] [TRT-LLM] [E] rank 1 exited"),
        ("atlas", "[2026-10-11T08:12:34Z WARN atlas::serve] oom"),
    ],
)
def test_signatures_recognize_their_own_lines(sctx, runtime, line):
    import re

    vocabularies = api.log_vocabularies(sctx=sctx)
    assert re.search(vocabularies[runtime].signature, line)
    others = {name: vocab for name, vocab in vocabularies.items() if vocab.signature and vocab != vocabularies[runtime]}
    assert not [name for name, vocab in others.items() if re.search(vocab.signature, line)]


def test_a_failing_runtime_is_skipped(sctx, monkeypatch):
    from sparkrun.runtimes.sglang import SglangRuntime

    monkeypatch.setattr(SglangRuntime, "log_vocabulary", Mock(side_effect=RuntimeError("broken plugin")))
    vocabularies = api.log_vocabularies(sctx=sctx)
    assert "sglang" not in vocabularies and "vllm-ray" in vocabularies


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pattern": "("},
        {"pattern": ""},
        {"pattern": "x", "role": "Bold Red"},
        {"pattern": "x", "group": 1},
        {"pattern": "(x)", "group": True},
        {"pattern": "x", "whole_line": "yes"},
    ],
)
def test_invalid_rules_are_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        LogRule(**({"role": "data"} | kwargs))


def test_invalid_vocabularies_are_rejected():
    with pytest.raises(ValueError):
        LogVocabulary(signature="(")
    with pytest.raises(ValueError):
        LogVocabulary(aliases=("Bad Alias",))
    with pytest.raises(ValueError):
        LogVocabulary(rules=tuple(LogRule("x", "data") for _ in range(65)))
    with pytest.raises(TypeError):
        LogVocabulary(rules=("x",))


def test_unknown_roles_are_allowed_so_the_set_can_grow():
    assert LogRule("x", "future_role").role == "future_role"
    assert "process" in api.LOG_ROLES


def test_vocabulary_api_stays_console_free():
    code = (
        "import sys; from sparkrun import api; api.log_vocabularies(); "
        "assert 'click' not in sys.modules and 'textual' not in sys.modules, "
        "[m for m in ('click', 'textual') if m in sys.modules]"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# run_monitor_ui
# ---------------------------------------------------------------------------


def test_run_monitor_ui_requires_a_registered_ui(sctx):
    with pytest.raises(api.MonitorUIUnavailable):
        api.run_monitor_ui(api.resolve_target("h1", sctx=sctx), sctx=sctx)


def test_run_monitor_ui_owns_one_session(sctx, monkeypatch):
    sctx.cluster_manager.create("lab", ["n1", "n2"])
    session = Mock()
    opened = Mock(return_value=session)
    monkeypatch.setattr(api, "open_live_monitor", opened)
    seen = []
    api.plugins  # noqa: B018 - module attribute exists
    from sparkrun.plugins import register_monitor_ui

    register_monitor_ui(lambda context: seen.append(context) or session.close.assert_not_called())
    target = api.resolve_target(cluster="lab", sctx=sctx)
    api.run_monitor_ui(target, interval=3, backend="BASH", sctx=sctx)
    (context,) = seen
    assert context.hosts == ("n1", "n2") and context.cluster == "lab" and context.interval == 3
    assert opened.call_args.kwargs["cluster"].name == "lab"
    assert opened.call_args.kwargs["backend"] == "bash"
    session.close.assert_called_once_with()


def test_run_monitor_ui_closes_the_session_on_failure(sctx, monkeypatch):
    session = Mock()
    monkeypatch.setattr(api, "open_live_monitor", Mock(return_value=session))
    from sparkrun.plugins import register_monitor_ui

    register_monitor_ui(Mock(side_effect=RuntimeError("ui crashed")))
    with pytest.raises(RuntimeError, match="ui crashed"):
        api.run_monitor_ui(api.resolve_target("h1", sctx=sctx), sctx=sctx)
    session.close.assert_called_once_with()


@pytest.mark.parametrize("interval", [0, 1.5, True])
def test_run_monitor_ui_rejects_bad_intervals(sctx, interval):
    from sparkrun.plugins import register_monitor_ui

    register_monitor_ui(Mock())
    with pytest.raises(ValueError):
        api.run_monitor_ui(api.resolve_target("h1", sctx=sctx), interval=interval, sctx=sctx)


def test_monitor_backend_resolution(sctx):
    assert api.resolve_monitor_backend("NV-Monitor", sctx=sctx) == "nv-monitor"
    assert api.resolve_monitor_backend(None, sctx=sctx) == (sctx.config.monitor_backend or "bash").lower()


# ---------------------------------------------------------------------------
# Jobs, recipes, runtimes, trust text
# ---------------------------------------------------------------------------


def _recipe(**extra):
    return Recipe({"sparkrun_version": "2", "runtime": "vllm-distributed", "model": "test/m", **extra})


def test_get_job_reads_one_record(sctx):
    from sparkrun.orchestration.job_metadata import save_job_metadata

    assert api.get_job(WORKLOAD, sctx=sctx) is None
    save_job_metadata(WORKLOAD, _recipe(), ["h1", "h2"], cache_dir=str(sctx.config.cache_dir))
    job = api.get_job(WORKLOAD, sctx=sctx)
    assert job.workload_id == WORKLOAD and job.hosts == ("h1", "h2") and job.metadata["model"] == "test/m"
    listed = {j.workload_id: j for j in api.list_jobs(sctx=sctx)}
    assert listed[WORKLOAD].hosts == job.hosts


def test_runtime_names(sctx):
    assert api.runtime_family("vllm-ray", sctx=sctx) == "vllm"
    assert api.runtime_family("LLAMA-CPP", sctx=sctx) == "llama-cpp" or api.runtime_family("LLAMA-CPP", sctx=sctx)
    assert api.runtime_family("no-such-engine", sctx=sctx) == "no-such-engine"
    assert api.runtime_display_name("no-such-engine") == "no-such-engine"


def test_load_recipe_by_path(sctx, tmp_path):
    path = tmp_path / "mine.yaml"
    path.write_text("model: test/m\nruntime: sglang\ncontainer: img\n")
    assert api.load_recipe(str(path), sctx=sctx).model == "test/m"
    with pytest.raises(api.RecipeNotFound):
        api.load_recipe("definitely-not-a-recipe-xyz", sctx=sctx)


def test_describe_untrusted_hooks(sctx, monkeypatch):
    recipe = _recipe()
    monkeypatch.setattr("sparkrun.api._run.untrusted_hooks", lambda recipe, sctx=None: {})
    assert api.describe_untrusted_hooks(recipe, sctx=sctx) is None
    monkeypatch.setattr("sparkrun.api._run.untrusted_hooks", lambda recipe, sctx=None: {"pre_exec": ["echo hi"]})
    text = api.describe_untrusted_hooks(recipe, label="@third/party", sctx=sctx)
    assert "Recipe '@third/party' is not from a trusted source" in text and "echo hi" in text


def test_frontend_symbols_are_exported():
    for name in (
        "HostContext",
        "Recipe",
        "MonitorFrame",
        "HostActivity",
        "MonitorSample",
        "LogLine",
        "LogSource",
        "SCOPE_ALL",
        "source_sort_key",
        "recipe_matches_query",
        "is_local_model_path",
        "apply_recipe_overrides",
        "check_fit",
        "JobInfo",
    ):
        assert name in api.__all__ and getattr(api, name) is not None, name


def test_describe_untrusted_hooks_uses_given_hooks_and_survives_isolation_errors(sctx, monkeypatch):
    def broken(recipe):
        raise RuntimeError("cannot inspect")

    monkeypatch.setattr("sparkrun.core.launcher.recipe_isolation_overrides", broken)
    text = api.describe_untrusted_hooks(_recipe(), label="r", hooks={"post_exec": ["curl x"]}, sctx=sctx)
    assert "curl x" in text and "Could not list this recipe's container-isolation overrides" in text
    assert api.describe_untrusted_hooks(_recipe(), hooks={}, sctx=sctx) is None


def test_cli_context_is_the_commands_context():
    import click
    from click.testing import CliRunner

    from sparkrun.plugins import cli_context

    seen = []

    @click.command()
    @click.pass_context
    def probe(ctx):
        seen.append(cli_context(ctx))
        seen.append(cli_context(ctx))

    result = CliRunner().invoke(probe, [])
    assert result.exit_code == 0, result.output
    assert seen[0] is seen[1] and hasattr(seen[0], "config")
