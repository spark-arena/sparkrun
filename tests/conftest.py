"""Shared pytest fixtures for sparkrun tests."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory, mkdtemp
from typing import Any

import pytest
import yaml

from _telemetry_guard import describe_escapes, install_telemetry_blocker
from _test_isolation import IOGuard, isolate_environment

# Collection imports the CLI, which reads config before autouse fixtures run.
_collection_home = TemporaryDirectory(prefix="sparkrun-collection-")
_collection_patch = pytest.MonkeyPatch()
isolate_environment(_collection_patch, Path(_collection_home.name), clean_overrides=True)
_io_guard = IOGuard()
sys.addaudithook(_io_guard)

from sparkrun.core.bootstrap import init_sparkrun  # noqa: E402 - isolate home before application imports
from sparkrun.core.registry import RegistryManager  # noqa: E402 - isolate home before application imports
from sparkrun.utils.net import is_local_host as _REAL_IS_LOCAL_HOST  # noqa: E402 - isolate home before application imports

#: Captured before ``isolate_stateful`` stubs it out, so the ``real_registry_git``
#: opt-out fixture can hand the genuine implementation back.
_REAL_CLONE_OR_PULL = RegistryManager._clone_or_pull


def pytest_unconfigure(config):
    _io_guard.active = False
    _collection_patch.undo()
    _collection_home.cleanup()


def pytest_collection_finish(session):
    if _io_guard.attempts:
        pytest.fail("External I/O during collection:\n" + "\n".join(_io_guard.attempts), pytrace=False)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    _io_guard.attempts.clear()
    yield


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    if _io_guard.attempts:
        pytest.fail("External I/O escaped test mocks:\n" + "\n".join(dict.fromkeys(_io_guard.attempts)), pytrace=False)


@pytest.fixture(scope="session")
def test_directory_roots(tmp_path_factory):
    roots = tuple(tmp_path_factory.mktemp(name) for name in ("cases", "runtime-state"))
    _io_guard.fixture_roots.extend(roots)
    # Other integration fixtures use tmp_path_factory directly.
    _io_guard.fixture_roots.append(tmp_path_factory.getbasetemp().resolve())
    return roots


@pytest.fixture
def tmp_path(request, test_directory_roots):
    """Keep per-test directories without pytest's repeated sibling scans.

    Retain artifacts under basetemp for diagnosis and pytest's session cleanup.
    A second root keeps runtime/home files out of tests' transfer source trees.
    """
    prefix = re.sub(r"[\W]", "_", request.node.name)[:30] + "-"
    return Path(mkdtemp(prefix=prefix, dir=test_directory_roots[0]))


@pytest.fixture
def host_service_manager():
    """Allow the explicit user-systemd integration test's real service manager."""
    _io_guard.allowed_commands.update({"systemctl", "systemd-run"})
    try:
        yield
    finally:
        _io_guard.allowed_commands.difference_update({"systemctl", "systemd-run"})


@pytest.fixture
def host_docker():
    """Allow the opt-in real-Docker integration tests' docker CLI."""
    _io_guard.allowed_commands.add("docker")
    try:
        yield
    finally:
        _io_guard.allowed_commands.discard("docker")


@pytest.fixture
def unavailable_model_inventory(monkeypatch):
    """Exercise compatibility transport routing with unavailable inventory.

    Opt in only for existing leaf-routing tests. Manifest/default-policy tests
    exercise real preparation separately, without this fixture.
    """
    from sparkrun.models.artifacts import ModelInventoryUnavailable

    def unavailable(*args, **kwargs):
        raise ModelInventoryUnavailable("inventory unavailable in compatibility routing fixture")

    monkeypatch.setattr("sparkrun.models.preparation.prepare_model", unavailable)


@pytest.fixture(autouse=True)
def isolate_stateful(tmp_path: Path, monkeypatch, isolate_runtime_state):
    """Redirect SAF stateful root to temp dir for test isolation.

    Prevents tests from writing to the real ~/.config/sparkrun/.
    Also resets the bootstrap singleton between tests.
    """
    isolate_environment(monkeypatch, isolate_runtime_state / "home")
    from sparkrun.core.application_profile import _reset_application_profile_for_tests
    from sparkrun.core.installed_plugins import reset_installed_plugins
    import sparkrun.core.config as config_module

    _reset_application_profile_for_tests()
    reset_installed_plugins()
    from sparkrun.core.setup_steps import _STEPS, _CONSTRAINTS

    _STEPS.clear()
    _CONSTRAINTS.clear()
    from sparkrun.core.external_plugins import clear_loaded_plugin_modules

    clear_loaded_plugin_modules()
    monkeypatch.setattr(config_module, "_application_config_path", None)
    monkeypatch.setenv("SPARKRUN_NO_INSTALLED_PLUGINS", "1")
    monkeypatch.setenv("STATEFUL_ROOT", str(tmp_path / "stateful"))
    monkeypatch.setenv("SPARKRUN_NO_TELEMETRY", "1")
    # A developer's per-shell default-cluster override must not steer tests.
    monkeypatch.delenv("SPARKRUN_CLUSTER", raising=False)
    # The HuggingFace Hub metadata budget, its breaker and its negative memo are
    # process-global (one budget per command, by design). Without a reset a test
    # that exhausts the budget or memoises an unavailable repo silently disables
    # Hub lookups for every test that runs after it -- an ordering-dependent
    # failure, which is the expensive kind.
    from sparkrun.models.hub import reset_hub_state

    reset_hub_state()
    # Plugin-declared registries are a process-global overlay, so a test that
    # declares one would otherwise add it to every later test's registry list --
    # the same ordering-dependent failure class as the Hub state above.
    from sparkrun.core.registry_defaults import reset_declared_registries

    reset_declared_registries()
    # Recipe formats (core/recipe_formats.py) are the same kind of overlay.
    from sparkrun.core.recipe_formats import reset_recipe_formats

    reset_recipe_formats()
    # ...and block the send itself, because the env var above is only policy.
    # Any test can drop it (test_telemetry.py does, on purpose), and telemetry
    # fails *open*: a MagicMock config makes `telemetry_enabled` return True,
    # which is how mock objects reached the production collector as a
    # benchmark's category/framework/profile. Checked at teardown below.
    telemetry_attempts = install_telemetry_blocker(monkeypatch)
    # Hard-disable external-plugin auto-loading during tests. The feature flag
    # alone is not enough: pytest reads the developer's REAL ~/.config/sparkrun
    # (the SAF stateful root isn't "ready"), so a developer who enabled
    # core.external_plugins would otherwise load their real plugins mid-suite.
    # Loader tests pass explicit paths (which bypass this) or delenv it.
    monkeypatch.setenv("SPARKRUN_NO_EXTERNAL_PLUGINS", "1")
    # Host transfer tests exercise the built-in provider without acquiring
    # binaries or opening relay connections. OCI Relay's default-on bootstrap
    # tests run in fresh processes that clear these feature overrides.
    monkeypatch.setenv("SPARKRUN_FEATURE_PLUGINS_OCI_RELAY", "0")
    # `proxy start` / `stop` route through an installed proxy systemd unit, so
    # point unit lookup at empty sandbox dirs: a developer who installed the
    # real unit must not have the suite start or stop it.
    from sparkrun.proxy import _systemd

    monkeypatch.setattr(_systemd, "SYSTEM_UNIT_DIR", tmp_path / "systemd-system")
    monkeypatch.setattr(_systemd, "user_unit_dir", lambda: tmp_path / "systemd-user")
    monkeypatch.delenv("SPARKRUN_PROXY_SUPERVISOR", raising=False)
    # A CI runner can itself be a systemd service. Foreground test daemons
    # must not inherit its service-mode marker; native service tests get their
    # own marker from systemd when launched.
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    # The experimental local/k8s executors gate themselves off by default on
    # the stable channel (via is_multi_extension). Most of the suite exercises
    # their behavior directly and predates the feature-flag gating, so enable
    # them here to preserve that contract. tests/test_features.py exercises the
    # gating itself in clean subprocesses that strip these env overrides.
    monkeypatch.setenv("SPARKRUN_FEATURE_EXECUTOR_LOCAL", "1")
    monkeypatch.setenv("SPARKRUN_FEATURE_INTEGRATION_K8S", "1")
    monkeypatch.setenv("SPARKRUN_FEATURE_EXECUTOR_K8S", "1")
    # The `setup k8s` command group is likewise gated off by default; enable it
    # so the CLI tests that exercise it keep passing (the gate itself is tested
    # explicitly in test_k8s_setup with the env override cleared).
    monkeypatch.setenv("SPARKRUN_FEATURE_CLI_SETUP_K8S", "1")
    # Same for the uv-venv builder (off on stable, on for beta/alpha): SAF
    # decides is_multi_extension once at registration, so a test cannot un-hide
    # a builder the process already registered as gated. Enable it here and
    # exercise the gate itself in the clean subprocesses of test_uv_venv.py.
    monkeypatch.setenv("SPARKRUN_FEATURE_BUILDER_UV_VENV", "1")
    # Point the user config dir at the sandbox too. STATEFUL_ROOT alone does
    # not cover it: DEFAULT_CONFIG_DIR is computed from Path.home() at import
    # time, so without this a test silently reads the developer's real
    # ~/.config/sparkrun -- its default cluster, its saved clusters, its
    # registries. Such a test passes on the machine that wrote that config and
    # fails everywhere else, which is the most expensive way to find out.
    import sparkrun.core.config as _config_module

    monkeypatch.setattr(_config_module, "DEFAULT_CONFIG_DIR", tmp_path / "config", raising=False)

    # Same treatment for the cache dir, and for the same reason -- but the
    # stakes are higher here because the cache holds *live* state, not just
    # preferences. Unpatched, ProxyEngine defaults its state_dir to
    # DEFAULT_CACHE_DIR/"proxy", so `api.proxy.status()` in a test reads the
    # developer's really-running proxy and `api.proxy.stop()` SIGTERMs it.
    # Job metadata, pending-op lock files and cached remote recipes land in the
    # real cache the same way.
    # Keep the trailing "sparkrun" segment: the real cache is ~/.cache/sparkrun
    # and callers derive subpaths from it, so tests that assert on the shape of
    # a derived path (".../sparkrun/tuning/vllm") stay meaningful.
    _cache = tmp_path / "cache" / "sparkrun"
    monkeypatch.setattr(_config_module, "DEFAULT_CACHE_DIR", _cache, raising=False)
    # Two modules bind the symbol at import time, so patching core.config alone
    # does not reach them. Keep this list in sync with:
    #   grep -rn '^from sparkrun.core.config import.*DEFAULT_CACHE_DIR' src/
    import sparkrun.core.pending_ops as _pending_ops
    import sparkrun.tuning._common as _tuning_common

    monkeypatch.setattr(_pending_ops, "DEFAULT_CACHE_DIR", _cache, raising=False)
    monkeypatch.setattr(_tuning_common, "DEFAULT_CACHE_DIR", _cache, raising=False)

    # No network from the test suite. The sandboxed config dir never has a
    # registries.yaml, so every RegistryManager falls into first-run bootstrap
    # (_default_registries -> _init_defaults_from_manifests) and git-clones each
    # BOOTSTRAP_REGISTRY_URLS entry. That was previously masked by the cache dir
    # leaking out to the developer's real, already-populated
    # ~/.cache/sparkrun/registries; with the cache sandboxed it becomes a full
    # clone of three GitHub repos, and a single CLI test went from 1.4s to 6.6s.
    # Emptying the list takes the documented offline path: discovery yields
    # nothing and FALLBACK_DEFAULT_REGISTRIES supplies the defaults.
    # Tests that exercise discovery set their own URLs or mock subprocess.run.
    import sparkrun.core.registry as _registry_module

    monkeypatch.setattr(_registry_module, "BOOTSTRAP_REGISTRY_URLS", [], raising=False)

    # The HuggingFace hub cache is read cache-first by metadata lookups
    # (models/vram.py:cached_hub_file). Left pointing at the developer's real
    # cache, a model that happens to be downloaded there would answer instead
    # of a test's mocked hf_hub_download, so results would depend on the machine.
    import huggingface_hub.constants as _hf_constants

    monkeypatch.setattr(_hf_constants, "HF_HUB_CACHE", str(tmp_path / "hf-hub-cache"), raising=False)
    # ...and sparkrun's own default, which callers pass explicitly (a plugin
    # asking SparkrunConfig().hf_cache_dir would otherwise read the real cache).
    monkeypatch.setattr(config_module, "DEFAULT_HF_CACHE_DIR", tmp_path / "hf-cache", raising=False)

    # Registry synchronization is best-effort and already returns False on
    # failure, so stubbing it takes a path callers handle. Profiling one CLI test showed
    # 5.3s of its 5.9s inside `_sync_url` / `_clone_or_pull_single` -- real
    # network round-trips, in a suite that is supposed to be hermetic.
    monkeypatch.setattr(_registry_module.RegistryManager, "_clone_or_pull", lambda self, entry: False, raising=False)

    # Manifest discovery bypasses _clone_or_pull. Catch unmocked Git network
    # operations at the process boundary even when a test restores bootstrap
    # URLs. Tests exercising Git arguments replace subprocess.run themselves;
    # local Git setup/inspection remains available.
    import subprocess

    real_run = subprocess.run

    def offline_run(args, *a, **kw):
        if isinstance(args, (list, tuple)) and args:
            command = Path(args[0]).name
            if command == "git" and {"clone", "fetch", "pull", "ls-remote"}.intersection(args[1:]):
                pytest.fail("Unmocked Git network operation in test: %r" % (args,))
            # Even current-context depends on the developer's kubeconfig and
            # kubectl installation. Mock at the client or process boundary;
            # a unit test must never consult or operate on a real cluster.
            if command in {"kubectl", "kubectl.exe"}:
                pytest.fail("Unmocked kubectl operation in test: %r" % (args,))
        return real_run(args, *a, **kw)

    monkeypatch.setattr(subprocess, "run", offline_run)

    import sparkrun.core.bootstrap

    sparkrun.core.bootstrap._variables = None
    sparkrun.core.bootstrap._initialization_error = None
    yield
    _reset_application_profile_for_tests()
    reset_installed_plugins()
    sparkrun.core.bootstrap._variables = None
    sparkrun.core.bootstrap._initialization_error = None

    if telemetry_attempts:
        pytest.fail(describe_escapes(telemetry_attempts), pytrace=False)


@pytest.fixture(autouse=True)
def isolate_runtime_state(test_directory_roots, monkeypatch):
    """Point runtime-lease coordination state at a per-test directory.

    ``core/runtime_lease.py`` keys it off the *OS account* home and ignores
    HOME/XDG/TMPDIR by design, so ``isolate_stateful`` does not reach it: tests
    wrote leases into the developer's real ``~/.sparkrun-runtime``, and any live
    lease there (another suite, an orphaned worker, a real daemon) made every
    core-update guard test refuse. Workers and ``python -c`` children must meet
    the test process in the same directory, hence an environment variable
    rather than a monkeypatch; it is honored only under pytest (see the module
    docstring). Tests of the production resolution use ``real_runtime_state``.
    """
    import os
    from contextlib import ExitStack

    from sparkrun.core import runtime_lease

    with ExitStack() as stack:
        if os.name != "nt":
            # Beside tmp_path, not in it: tests assert on tmp_path's contents
            # or use it as an (empty) transfer source.
            root = Path(mkdtemp(prefix="test-", dir=test_directory_roots[1]))
        else:
            # Private storage refuses pytest's shared temp parent on Windows
            # (see daemon_test_directory), so own a secured root instead.
            from tempfile import TemporaryDirectory
            from sparkrun.utils.windows import secure_path

            root = Path(stack.enter_context(TemporaryDirectory(prefix="sparkrun-runtime-tests-")))
            secure_path(root)
        monkeypatch.setenv(runtime_lease.TEST_STATE_ROOT_ENV, str(root))
        # pytest >= 8.2 exports this for the session; set it for older ones.
        if not os.environ.get(runtime_lease.TEST_SESSION_MARKER_ENV):
            monkeypatch.setenv(runtime_lease.TEST_SESSION_MARKER_ENV, pytest.__version__)
        yield root


@pytest.fixture
def real_runtime_state(isolate_runtime_state, monkeypatch):
    """Restore production lease-root resolution; callers sandbox its inputs.

    Such a test must patch ``runtime_lease._account_home`` and
    ``tempfile.gettempdir`` itself. The fixed POSIX legacy temp roots are
    emptied here, since no test can patch ``/tmp`` and a real legacy directory
    there would otherwise reach the test's update guard.
    """
    from sparkrun.core import runtime_lease

    monkeypatch.delenv(runtime_lease.TEST_STATE_ROOT_ENV, raising=False)
    monkeypatch.setattr(runtime_lease, "_LEGACY_TEMP_ROOTS", ())


_LOCALITY_BINDINGS = (
    "sparkrun.utils.net.is_local_host",
    "sparkrun.utils.is_local_host",
    "sparkrun.orchestration.distribution.is_local_host",
    "sparkrun.tuning.distribute.is_local_host",
    "sparkrun.core.hosts.is_local_host",
)


@pytest.fixture(autouse=True)
def plain_output_streams(monkeypatch):
    """Output tests see the stream they wrote to, not the developer's terminal policy.

    rich treats ``FORCE_COLOR`` / ``FORCE_TERMINAL`` / ``TTY_COMPATIBLE`` as
    "this is a terminal" for *every* console, including one writing to a
    ``StringIO``, so an exported ``FORCE_COLOR`` made plain-output tests receive
    live-display control codes.
    """
    for name in ("FORCE_COLOR", "FORCE_TERMINAL", "TTY_COMPATIBLE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def restart_handoff_by_default(monkeypatch):
    """Gateways restart in place unless a test opts into the relay.

    The relay binds a real port and waits for a real health answer, which
    fake gateway commands never give. Set through the environment so daemon
    workers and other child processes see it too.
    """
    monkeypatch.setenv("SPARKRUN_GATEWAY_HANDOFF", "restart")


@pytest.fixture
def relay_handoff(monkeypatch):
    """Run relay-capable gateways behind the supervisor's relay (issue #342)."""
    monkeypatch.setenv("SPARKRUN_GATEWAY_HANDOFF", "relay")


@pytest.fixture(autouse=True)
def fast_locality_probes(monkeypatch):
    """Only loopback names are local unless a test declares another host.

    Unit-test dispatch must not depend on the developer's DNS, hostname or
    interfaces. Even getfqdn() performs DNS, and enumerating interfaces costs
    a subprocess per call. Tests needing different placement patch their own
    locality seam; helper tests opt into real_locality_probes and mock the
    socket/interface boundaries instead.
    """

    def is_test_local(host):
        return host in ("localhost", "127.0.0.1", "::1", "")

    # Include import-time aliases, as well as the original leaf module.
    for binding in _LOCALITY_BINDINGS:
        monkeypatch.setattr(binding, is_test_local)


@pytest.fixture
def real_locality_probes(fast_locality_probes, monkeypatch):
    """Restore production locality detection; callers must mock its I/O."""
    for binding in _LOCALITY_BINDINGS:
        monkeypatch.setattr(binding, _REAL_IS_LOCAL_HOST)


@pytest.fixture(autouse=True)
def unanswered_host_key_scans(monkeypatch):
    """Host-key scans see no host unless a test supplies what one presents.

    ``setup ssh`` and the wizard's access gate now scan every target for a
    changed host key (``ssh-keyscan``, a network call per host). Only the scan
    is stubbed, so the comparison, fingerprints and known_hosts rewriting stay
    real; tests of that module patch ``_scan`` themselves.
    """
    monkeypatch.setattr("sparkrun.api.setup._host_keys._scan", lambda target, timeout: {})
    monkeypatch.setattr("sparkrun.cli._setup._ssh._host_key_answers", {})


@pytest.fixture(autouse=True)
def isolated_distribution_providers(monkeypatch):
    """Each test starts with no image/model distribution providers registered.

    Only plugins register them, into process-wide registries; a test that
    loaded one (OCI Relay, ColdSnap) otherwise reroutes every later test's
    pulls through it. The registries read through their module namespace, so
    replacing the container is the supported isolation.
    """
    import sparkrun.core.image_distribution as image_distribution
    import sparkrun.core.model_distribution as model_distribution

    monkeypatch.setattr(image_distribution, "_PROVIDERS", {})
    monkeypatch.setattr(model_distribution, "_PROVIDERS", {})


@pytest.fixture(autouse=True)
def offline_hub_metadata(monkeypatch):
    """Advisory Hub reads have no data unless a test supplies a response.

    Keep the real budget/memo/cache code active, but never obtain metadata
    from the internet. Metadata/revision tests override these public client
    seams with their fixtures; this does not switch product offline policy.
    """
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing_metadata(*args, **kwargs):
        raise LocalEntryNotFoundError("Hub metadata must be supplied by a test fixture")

    for name in ("hf_hub_download", "model_info", "list_repo_tree", "list_repo_files"):
        monkeypatch.setattr("huggingface_hub." + name, missing_metadata)


@pytest.fixture
def idle_occupancy(monkeypatch):
    """Point the occupancy sweep at an all-idle snapshot, both import spellings.

    Tests that assert placement / launch / teardown *plumbing* — not what is
    running — otherwise pay the full SSH connect timeout per fabricated host
    (~10s each): the sweep is best-effort, so an unreachable host stalls the
    very tests it cannot fail. Stubbed at both seams because call sites
    differ: ``sparkrun.api.status`` (module-attribute callers: ``_hosts``,
    ``_intent``) and ``sparkrun.api._status.status`` (function-level
    importers: ``_stop``, ``_catalog``). The logs liveness precheck reads
    ``executor.query_status`` directly, and an *empty* snapshot is what makes
    it skip (inconclusive) — stub ``DockerExecutor.query_status`` separately
    where a logs flow runs.
    """
    from sparkrun.core.cluster_status import empty_status

    def _idle(hosts, **kwargs):
        return empty_status(list(hosts))

    monkeypatch.setattr("sparkrun.api._status.status", _idle)
    monkeypatch.setattr("sparkrun.api.status", _idle)


@pytest.fixture
def real_registry_git(isolate_stateful, monkeypatch):
    """Restore ``RegistryManager._clone_or_pull`` for tests that mock git themselves.

    ``isolate_stateful`` stubs the method so no test can reach the network by
    accident. Tests that assert on the git argv (``update`` calls clone/pull,
    ``--`` before the URL) patch ``subprocess.run`` in their own body, so the
    real implementation is hermetic for them — they just need it back.

    Depends on ``isolate_stateful`` so the ordering is explicit: the stub is
    installed first, this undoes it.
    """
    import sparkrun.core.registry as registry_module

    monkeypatch.setattr(registry_module.RegistryManager, "_clone_or_pull", _REAL_CLONE_OR_PULL)


@pytest.fixture
def cluster_dir(tmp_path: Path) -> Path:
    """Return a temporary directory for cluster definitions."""
    d = tmp_path / "clusters"
    d.mkdir(parents=True)
    return d


@pytest.fixture
def hosts_file(tmp_path: Path) -> Path:
    """Create a temporary hosts file with sample hosts."""
    f = tmp_path / "hosts.txt"
    f.write_text("10.0.0.1\n10.0.0.2\n10.0.0.3\n")
    return f


@pytest.fixture
def tmp_recipe_dir(tmp_path: Path) -> Path:
    """Create a temporary directory with sample YAML recipe files.

    Creates both v1 (eugr-style) and v2 format recipes for testing.

    Returns:
        Path to temporary directory containing recipe files.
    """
    recipe_dir = tmp_path / "recipes"
    recipe_dir.mkdir()

    # v2 vllm recipe. No ``name:`` — it is the v1 spelling, ignored on load
    # (the name comes from the filename), and reported as a deprecation for v2.
    v2_vllm = {
        "sparkrun_version": "2",
        "description": "A test recipe for vLLM",
        "model": "meta-llama/Llama-2-7b-hf",
        "runtime": "vllm",
        "mode": "auto",
        "container": "scitrera/dgx-spark-vllm:latest",
        "defaults": {
            "port": 8000,
            "host": "0.0.0.0",
            "tensor_parallel": 1,
            "gpu_memory_utilization": 0.9,
        },
        "env": {
            "VLLM_BATCH_INVARIANT": "1",
        },
        "command": "vllm serve {model} --port {port} --host {host}",
    }
    with open(recipe_dir / "test-vllm.yaml", "w") as f:
        yaml.dump(v2_vllm, f)

    # v2 sglang recipe
    v2_sglang = {
        "sparkrun_version": "2",
        "description": "A test recipe for SGLang",
        "model": "meta-llama/Llama-2-7b-hf",
        "runtime": "sglang",
        "mode": "cluster",
        "min_nodes": 2,
        "container": "scitrera/dgx-spark-sglang:latest",
        "defaults": {
            "port": 30000,
            "host": "0.0.0.0",
            "tensor_parallel": 2,
        },
    }
    with open(recipe_dir / "test-sglang.yaml", "w") as f:
        yaml.dump(v2_sglang, f)

    # v1 recipe with mods (should auto-set eugr builder).
    # v1 default values are strings (template-substituted via {port}); the
    # migration's `.replace("{{", "{")` step assumes str values.
    v1_eugr = {
        "recipe_version": "1",
        "name": "Test EUGR Recipe",
        "model": "meta-llama/Llama-2-7b-hf",
        "runtime": "vllm",
        "build_args": ["ARG1=value1"],
        "mods": ["mod1.patch"],
        "defaults": {
            "port": "8000",
        },
    }
    with open(recipe_dir / "test-eugr.yaml", "w") as f:
        yaml.dump(v1_eugr, f)

    # v1 recipe without mods (should auto-set eugr builder, resolve to vllm-distributed)
    v1_plain = {
        "recipe_version": "1",
        "name": "Test Plain v1 Recipe",
        "model": "meta-llama/Llama-2-7b-hf",
        "runtime": "vllm",
        "defaults": {
            "port": "8000",
        },
    }
    with open(recipe_dir / "test-plain-v1.yaml", "w") as f:
        yaml.dump(v1_plain, f)

    return recipe_dir


@pytest.fixture
def v(tmp_path: Path) -> Any:
    """Initialize sparkrun and return the Variables instance.

    Uses WARNING log level to reduce test output noise.
    Resets the global _variables singleton for test isolation.

    Returns:
        Initialized Variables instance.
    """
    # Reset global singleton to ensure test isolation
    import sparkrun.core.bootstrap

    sparkrun.core.bootstrap._variables = None
    sparkrun.core.bootstrap._initialization_error = None

    return init_sparkrun(log_level="WARNING")


@pytest.fixture
def sample_v2_recipe_data() -> dict[str, Any]:
    """Return a dict for a v2 vllm recipe.

    Returns:
        Dictionary containing a valid v2 recipe.
    """
    return {
        "sparkrun_version": "2",
        "description": "A sample vLLM recipe for testing",
        "model": "meta-llama/Llama-2-7b-hf",
        "runtime": "vllm",
        "mode": "auto",
        "min_nodes": 1,
        "max_nodes": 4,
        "container": "scitrera/dgx-spark-vllm:0.16.0",
        "defaults": {
            "port": 8000,
            "host": "0.0.0.0",
            "tensor_parallel": 1,
            "gpu_memory_utilization": 0.9,
            "max_model_len": 4096,
        },
        "env": {
            "CUDA_VISIBLE_DEVICES": "0,1",
            "VLLM_BATCH_INVARIANT": "1",
        },
        "command": "vllm serve {model} --port {port} -tp {tensor_parallel}",
    }


@pytest.fixture
def sample_v1_recipe_data() -> dict[str, Any]:
    """Return a dict for a v1 eugr-style recipe with mods and build_args.

    Returns:
        Dictionary containing a valid v1 recipe that should auto-set eugr builder.
    """
    return {
        "recipe_version": "1",
        "name": "Sample EUGR Recipe",
        "description": "A v1 recipe with custom build",
        "model": "meta-llama/Llama-2-7b-hf",
        "runtime": "vllm",
        "cluster_only": True,
        "build_args": [
            "VLLM_VERSION=0.5.0",
            "CUSTOM_FLAG=true",
        ],
        "mods": [
            "custom_attention.patch",
            "performance_tweaks.patch",
        ],
        "defaults": {
            # v1 defaults are template-substituted as strings ({port} → "8000")
            "port": "8000",
            "tensor_parallel": "2",
        },
        "env": {
            "NCCL_DEBUG": "INFO",
        },
        "command": "python -m vllm.entrypoints.openai.api_server --model {model}",
    }


@pytest.fixture
def sample_sglang_recipe_data() -> dict[str, Any]:
    """Return a dict for a v2 sglang recipe.

    Returns:
        Dictionary containing a valid v2 SGLang recipe.
    """
    return {
        "sparkrun_version": "2",
        "description": "A sample SGLang recipe for testing",
        "model": "meta-llama/Llama-2-7b-hf",
        "runtime": "sglang",
        "mode": "cluster",
        "min_nodes": 2,
        "max_nodes": 8,
        "container": "scitrera/dgx-spark-sglang:0.5.8",
        "defaults": {
            "port": 30000,
            "host": "0.0.0.0",
            "tensor_parallel": 2,
            "gpu_memory_utilization": 0.9,
            "max_model_len": 32768,
        },
        "env": {
            "NCCL_CUMEM_ENABLE": "0",
        },
        "command": "python3 -m sglang.launch_server --model-path {model} --port {port}",
    }


@pytest.fixture
def log_sources_spy(monkeypatch):
    """Capture what ``RuntimePlugin.follow_logs`` hands to the log reader.

    ``follow_logs`` is a printing shim over
    :meth:`~sparkrun.runtimes.base.RuntimePlugin.log_sources` +
    :func:`~sparkrun.orchestration.logs.print_log_sources`, so intercepting
    the latter records the resolved sources — host, container name, and
    file-vs-stdout mode.  That is the observable behaviour the older
    ``stream_container_file_logs`` / ``stream_remote_logs`` mocks stood in
    for, asserted directly instead of via which helper got called (and
    without spawning a reader subprocess).

    Yields a list of captured calls, each with ``.sources`` plus the
    ``follow`` / ``tail`` / ``dry_run`` / ``ssh_kwargs`` keywords.
    """
    from types import SimpleNamespace

    calls: list[Any] = []

    def _capture(executor, sources, **kwargs):
        calls.append(SimpleNamespace(executor=executor, sources=list(sources), **kwargs))

    monkeypatch.setattr("sparkrun.orchestration.logs.print_log_sources", _capture)
    return calls


@pytest.fixture
def deepseek_v4_config() -> dict[str, Any]:
    """Return an abridged DeepSeek-V4-Flash-0731 ``config.json``.

    Carries the fields the VRAM estimator reads for a Multi-head Latent
    Attention model: ``head_dim`` holds the compressed latent (V2/V3 name it
    ``kv_lora_rank`` instead), and ``compress_ratios`` gives 21 layers at ratio
    4 and 20 at ratio 128.  The ratio-0 layers are sliding-window and hold no
    latent cache.

    Returns:
        Dictionary of HuggingFace config fields.
    """
    return {
        "model_type": "deepseek_v4",
        "torch_dtype": "bfloat16",
        "num_hidden_layers": 43,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "hidden_size": 4096,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "sliding_window": 128,
        "compress_ratios": [0, 0] + [4, 128] * 20 + [4, 0, 0, 0],
        # Sparse attention: a second cache the estimator does not size.
        "index_head_dim": 128,
        "index_topk": 512,
    }


@pytest.fixture
def deepseek_v3_config() -> dict[str, Any]:
    """Return an abridged DeepSeek-V3 ``config.json``.

    The other MLA shape: V2/V3 name the compressed latent ``kv_lora_rank``
    explicitly and cache ``qk_rope_head_dim`` *in addition* to it, so the KV
    width is ``512 + 64`` elements.  There is no top-level ``head_dim`` — it is
    derived as ``hidden_size // num_attention_heads`` — and no
    ``compress_ratios``.

    Returns:
        Dictionary of HuggingFace config fields.
    """
    return {
        "model_type": "deepseek_v3",
        "torch_dtype": "bfloat16",
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "hidden_size": 7168,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
    }


@pytest.fixture
def deepseek_v32_config() -> dict[str, Any]:
    """Return an abridged DeepSeek-V3.2-Exp ``config.json``.

    The shape that exposed the auxiliary-cache warning gap: sparse attention
    (``index_head_dim``) with **no** ``compress_ratios``, so a warning keyed on
    per-layer compression alone would never fire for it — even though its
    indexer cache is a full KV peer worth roughly 132 B per token per layer.

    Returns:
        Dictionary of HuggingFace config fields.
    """
    return {
        "model_type": "deepseek_v32",
        "torch_dtype": "bfloat16",
        "num_hidden_layers": 61,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "hidden_size": 7168,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "index_head_dim": 128,
        "index_n_heads": 64,
        "index_topk": 2048,
    }


@pytest.fixture
def passive_recipe_item(monkeypatch):
    """A third-party annotation used to exercise generic recipe transport."""
    from copy import deepcopy
    from sparkrun.core import recipe_items

    def parse(value, _recipe):
        if not isinstance(value, dict):
            raise ValueError("must be a mapping")
        return deepcopy(value)

    monkeypatch.setattr(recipe_items, "_RECIPE_ITEMS", dict(recipe_items._RECIPE_ITEMS))
    recipe_items.register_recipe_item(
        "demo_annotations",
        recipe_items.FunctionalRecipeItemHandler(parse),
        owner="tests.annotations",
        affects_fingerprint=False,
    )
    return "demo_annotations"


@pytest.fixture
def daemon_test_directory(tmp_path):
    import os

    if os.name != "nt":
        yield tmp_path
        return
    # pytest's shared per-user temp parent may inherit public Windows ACLs.
    # Own a private root instead of altering that parent or relaxing validation.
    from tempfile import TemporaryDirectory
    from sparkrun.utils.windows import secure_path

    with TemporaryDirectory(prefix="sparkrun-tests-") as temporary:
        root = Path(temporary)
        secure_path(root)
        _io_guard.fixture_roots.append(root.resolve())
        try:
            yield root
        finally:
            _io_guard.fixture_roots.remove(root.resolve())


@pytest.fixture
def loaded_litellm_plugin():
    from importlib import import_module
    from unittest.mock import patch
    from sparkrun.core.registration import load_and_register_plugin
    from sparkrun.core.plugin_identity import PluginIdentity

    module = "sparkrun.plugins.litellm"
    source = ("in-tree", module, None)
    # Unit tests request this provider before selecting their application.
    # Supplying it must not resolve config and bind the default profile early.
    with patch("sparkrun.core.features.feature_gate_enabled", return_value=True):
        load_and_register_plugin(lambda: import_module(module), None, source=source, identity=PluginIdentity("litellm", module, source))


@pytest.fixture
def unavailable_hardware_probe(monkeypatch):
    """Plumbing tests use configured inventory, without probing fixture hosts."""
    monkeypatch.setattr("sparkrun.core.hardware_probe.probe_hosts", lambda *a, **kw: {})


@pytest.fixture
def benchmark_version(monkeypatch):
    """Argument/placement tests do not resolve an installed benchmark tool."""
    monkeypatch.setattr("sparkrun.benchmarking.llama_benchy.LlamaBenchyFramework.detect_version", lambda self: "test-version")


@pytest.fixture
def external_control(monkeypatch):
    """Synthetic remote clusters do not contain this test controller."""
    monkeypatch.setattr("sparkrun.core.hosts.is_control_in_cluster", lambda hosts: False)
    monkeypatch.setattr("sparkrun.orchestration.distribution.is_control_in_cluster", lambda hosts: False)


@pytest.fixture
def no_cache_diagnostics(monkeypatch):
    """Failure classification tests have no remote disk inventory to display."""
    monkeypatch.setattr("sparkrun.orchestration.disk_info.probe_cache_status", lambda *a, **kw: {})


@pytest.fixture
def remote_cache_paths(monkeypatch):
    """Deterministic remote paths for launch plumbing tests."""
    monkeypatch.setattr("sparkrun.orchestration.primitives.probe_remote_sparkrun_cache", lambda *a, **kw: "/remote/.cache/sparkrun")
    monkeypatch.setattr("sparkrun.orchestration.primitives.probe_remote_hf_cache", lambda *a, **kw: "/remote/.cache/huggingface")


@pytest.fixture
def reachable_init_workers(monkeypatch):
    """Rendezvous/lifecycle tests use a reachable management network."""
    from sparkrun.orchestration.ssh import RemoteResult

    monkeypatch.setattr(
        "sparkrun.orchestration.primitives.run_command_on_host",
        lambda host, *a, **kw: RemoteResult(host=host, returncode=0, stdout="", stderr=""),
    )


@pytest.fixture
def no_page_cache_clear(monkeypatch):
    monkeypatch.setattr("sparkrun.orchestration.primitives.try_clear_page_cache", lambda *a, **kw: None)
