"""Plugin monitor routing, session ownership, and noninteractive modes."""

from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
import sys

from click.testing import CliRunner
import pytest

from sparkrun.cli import _cluster
from sparkrun.core import monitor_ui
from sparkrun.core.monitoring import HostActivity, MonitorFrame
from sparkrun.core.plugin_identity import PluginIdentity
from sparkrun.core.registration import PluginConflictError, load_and_register_plugin
from sparkrun.plugins import MonitorUIContext, register_monitor_ui


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch):
    monkeypatch.setattr(monitor_ui, "_MONITOR_UI", {})


@pytest.fixture
def monitor(monkeypatch, tmp_path):
    sctx = SimpleNamespace(config=SimpleNamespace(cache_dir=tmp_path, monitor_backend="nv-monitor"))
    target = SimpleNamespace(host_list=["h1", "h2"], cluster_name="lab", cluster_def=None)
    resolve = Mock(return_value=target)
    monkeypatch.setattr(_cluster, "_get_context", lambda ctx: sctx)
    monkeypatch.setattr(_cluster, "resolve_host_context", resolve)
    monkeypatch.setattr("sparkrun.orchestration.primitives.build_ssh_kwargs", lambda config: {"ssh_user": "tester"})
    session = Mock()
    opened = Mock(return_value=session)
    monkeypatch.setattr(_cluster.api, "open_live_monitor", opened)
    frames = Mock(return_value=iter([MonitorFrame(hosts=(HostActivity(host="h1"),))]))
    monkeypatch.setattr(_cluster.api, "live_monitor", frames)
    dry_run = Mock()
    monkeypatch.setattr("sparkrun.core.monitoring.stream_cluster_monitor", dry_run)
    app = Mock()
    monkeypatch.setitem(sys.modules, "sparkrun.cli._monitor_tui", SimpleNamespace(ClusterMonitorApp=app))
    return SimpleNamespace(
        sctx=sctx, target=target, resolve=resolve, session=session, opened=opened, frames=frames, dry_run=dry_run, app=app
    )


def invoke(*args):
    return CliRunner().invoke(_cluster.cluster_monitor, list(args))


def test_cli_initialization_can_register_ui_before_nested_command_dispatch(monitor, monkeypatch):
    from sparkrun.cli import _common, ext

    callback = Mock()
    initialized = Mock(side_effect=lambda ctx: register_monitor_ui(callback))
    monkeypatch.setattr(_common, "_initialize_application", initialized)
    monkeypatch.setattr(_common, "_bind_application_config", lambda ctx: None)
    root = ext.PluggableGroup("sparkrun")
    root.add_command(_cluster.cluster)
    result = CliRunner().invoke(root, ["cluster", "monitor", "--cluster", "lab"])
    assert result.exit_code == 0, result.output
    initialized.assert_called_once()
    callback.assert_called_once()
    monitor.session.close.assert_called_once_with()


def test_plugin_receives_resolved_context_and_core_closes_session(monitor):
    received = []

    def run(context):
        monitor.session.close.assert_not_called()
        received.append(context)

    register_monitor_ui(run)
    result = invoke("--cluster", "lab", "--interval", "5", "--backend", "bash")
    assert result.exit_code == 0, result.output
    assert received == [MonitorUIContext(monitor.session, ("h1", "h2"), 5, str(monitor.sctx.config.cache_dir), "lab", monitor.sctx)]
    monitor.resolve.assert_called_once_with(None, None, "lab", monitor.sctx.config)
    # The plugin path is api.run_monitor_ui: the cluster supplies its own SSH
    # settings, so the CLI's global defaults are not forwarded over them.
    monitor.opened.assert_called_once_with(["h1", "h2"], cluster="lab", interval=5, backend="bash", sctx=monitor.sctx)
    monitor.session.close.assert_called_once_with()
    monitor.app.assert_not_called()
    monitor.frames.assert_not_called()


def test_no_provider_uses_builtin_and_closes_session(monitor):
    result = invoke()
    assert result.exit_code == 0, result.output
    monitor.app.assert_called_once_with(
        monitor.session,
        ["h1", "h2"],
        interval=2,
        cache_dir=str(monitor.sctx.config.cache_dir),
        cluster="lab",
        sctx=monitor.sctx,
    )
    monitor.app.return_value.run.assert_called_once_with()
    monitor.session.close.assert_called_once_with()
    assert monitor.opened.call_args.kwargs["backend"] == "nv-monitor"


@pytest.mark.parametrize("error", [RuntimeError("UI failed"), ImportError("missing plugin dependency"), KeyboardInterrupt()])
def test_plugin_failure_closes_session_without_starting_fallback(monitor, error):
    def run(context):
        raise error

    register_monitor_ui(run)
    result = invoke()
    assert result.exit_code != 0
    monitor.session.close.assert_called_once_with()
    monitor.app.assert_not_called()
    monitor.frames.assert_not_called()
    assert "falling back" not in result.output
    if not isinstance(error, KeyboardInterrupt):
        assert result.exception is error


def test_builtin_failure_closes_session(monitor):
    monitor.app.return_value.run.side_effect = RuntimeError("builtin failed")
    result = invoke()
    assert result.exit_code != 0
    monitor.session.close.assert_called_once_with()


@pytest.mark.parametrize("args", [("--simple",), ("--json",), ("--dry-run",), ("--simple", "--json")])
def test_noninteractive_modes_bypass_plugin_and_interactive_session(monitor, args):
    callback = Mock(side_effect=AssertionError("interactive UI used"))
    register_monitor_ui(callback)
    result = invoke(*args)
    assert result.exit_code == 0, result.output
    callback.assert_not_called()
    monitor.opened.assert_not_called()
    monitor.app.assert_not_called()
    if "--dry-run" in args:
        assert "Would monitor 2 host(s)" in result.output
        monitor.dry_run.assert_called_once()
        monitor.frames.assert_not_called()
    elif "--json" in args:
        import json

        assert json.loads(result.stdout)["hosts"][0]["host"] == "h1"
        monitor.frames.assert_called_once()
    else:
        assert "Monitoring 2 host(s)" in result.output
        assert "Monitoring stopped." in result.output
        monitor.frames.assert_called_once()


def test_missing_textual_falls_back_to_simple_without_opening_ui_session(monitor, monkeypatch):
    monkeypatch.setitem(sys.modules, "sparkrun.cli._monitor_tui", None)
    result = invoke()
    assert result.exit_code == 0, result.output
    assert "Textual not installed" in result.stderr
    assert "Monitoring stopped." in result.stdout
    monitor.opened.assert_not_called()
    monitor.frames.assert_called_once()


def test_plugin_ui_does_not_require_builtin_textual(monitor, monkeypatch):
    monkeypatch.setitem(sys.modules, "sparkrun.cli._monitor_tui", None)
    callback = Mock()
    register_monitor_ui(callback)
    result = invoke()
    assert result.exit_code == 0, result.output
    callback.assert_called_once()
    monitor.session.close.assert_called_once_with()


def test_callback_is_idempotent_and_distinct_callbacks_conflict():
    def run(context):
        pass

    register_monitor_ui(run)
    register_monitor_ui(run)
    with pytest.raises(PluginConflictError, match="Monitor UI 'interactive'"):
        register_monitor_ui(lambda context: None)
    assert monitor_ui.registered_monitor_ui() is run


def test_registration_requires_callable():
    with pytest.raises(TypeError, match="callable"):
        register_monitor_ui(None)
    assert monitor_ui.registered_monitor_ui() is None


@pytest.mark.parametrize("fails", [False, True])
def test_plugin_loading_registers_or_rolls_back_monitor_ui(monitor, fails):
    plugin = ModuleType("monitor_fixture")
    plugin.SPARKRUN_PLUGIN_API_VERSION = 1

    callback = Mock()

    def register(v):
        register_monitor_ui(callback)
        if fails:
            raise RuntimeError("plugin failed")

    plugin.register = register
    identity = PluginIdentity("monitor-fixture", plugin.__name__, ("external", plugin.__name__, None))
    if fails:
        with pytest.raises(RuntimeError, match="plugin failed"):
            load_and_register_plugin(lambda: plugin, None, identity=identity, application_profile_api=None)
        assert monitor_ui.registered_monitor_ui() is None
    else:
        load_and_register_plugin(lambda: plugin, None, identity=identity, application_profile_api=None)
        assert monitor_ui.registered_monitor_ui() is callback

    result = invoke()
    assert result.exit_code == 0, result.output
    if fails:
        callback.assert_not_called()
        monitor.app.return_value.run.assert_called_once_with()
    else:
        callback.assert_called_once()
        monitor.app.assert_not_called()
    monitor.session.close.assert_called_once_with()
