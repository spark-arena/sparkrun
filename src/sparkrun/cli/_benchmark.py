"""sparkrun benchmark command — run benchmarks against inference recipes.

CLI presentation shell.  Orchestration lives in ``sparkrun.api._benchmark``.
"""

from __future__ import annotations

from sparkrun.benchmarking.run_state import DEFAULT_BENCHMARK_TIMEOUT

import logging
import sys
from typing import Callable, NoReturn, TYPE_CHECKING

import click

from .ext import ExtensibleCommand
from sparkrun.api._benchmark import _ProgressEmitter

from ._common import (
    PROFILE_NAME,
    RECIPE_NAME,
    _enter_offline_mode,
    _get_context,
    dry_run_option,
    host_options,
    recipe_override_options,
    with_host_context,
    HIDE_ADVANCED_OPTIONS,
)

from ._run_presentation import describe_host_source, echo_run_identity, planning_output, render_run_plan

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from sparkrun.api._benchmark_models import ResumeMode, BenchmarkDecision
    from ._common import HostContext


class _CliEmitter(_ProgressEmitter):
    """Shared terminal adapter for benchmark run, resume, and stop."""

    def __init__(self, *, show_recipe=False, host_source="localhost", verbose=False, decision_callback=None):
        super().__init__(decision_callback or _cli_decision)
        self.show_recipe = show_recipe
        self.host_source = host_source
        self.verbose = verbose

    def planning(self, recipe, runtime):
        if not self.show_recipe:
            return super().planning(recipe, runtime)
        echo_run_identity(recipe, runtime)
        return planning_output()

    def on_run_planned(self, plan, options) -> bool:
        if not self.show_recipe:
            return False
        return render_run_plan(plan, options, host_source=self.host_source, verbose=self.verbose)

    def benchmark_summary(self, *, recipe, runtime, fw, profile, host_list, is_solo, served_model_name, bench_args, skip_run):
        if not self.show_recipe:
            return super().benchmark_summary(
                recipe=recipe,
                runtime=runtime,
                fw=fw,
                profile=profile,
                host_list=host_list,
                is_solo=is_solo,
                served_model_name=served_model_name,
                bench_args=bench_args,
                skip_run=skip_run,
            )
        if skip_run:
            echo_run_identity(recipe, runtime)
            click.echo()
            click.echo("Target:    existing deployment (--skip-run)")
            click.echo("Hosts:     %s" % ", ".join(host_list))
            click.echo("Mode:      %s" % ("solo" if is_solo else "cluster (%d nodes)" % len(host_list)))
            click.echo()
        click.echo("Recipe:    %s" % recipe.qualified_name)
        if served_model_name != recipe.model:
            click.echo("Served as: %s" % served_model_name)
        click.echo("Benchmark: %s" % fw.framework_name)
        if profile:
            click.echo("Profile:   %s" % profile)
        click.echo()
        click.echo("Benchmark args:")
        for key, value in bench_args.items():
            display_value = "***REDACTED***" if "api_key" in key.lower() else value
            click.echo("  %-35s %s" % (key + ":", display_value))
        click.echo()

    def schedule_progress(self, **kwargs):
        from sparkrun.benchmarking.progress_ui import BenchmarkProgressUI

        return BenchmarkProgressUI(**kwargs)

    def banner(self, line: str) -> None:
        click.echo(line)

    def info(self, msg: str) -> None:
        click.echo(msg)

    def warning(self, msg: str) -> None:
        click.echo("Warning: %s" % msg, err=True)

    def error(self, msg: str) -> None:
        click.echo("Error: %s" % msg, err=True)


def _cli_decision(request: "BenchmarkDecision") -> bool:
    """CLI-only prompting policy; the API supplies the decision and its context."""
    if request.kind == "recipe_trust":
        # Same prompt as ``run``; a non-interactive session declines and the
        # benchmark fails naming --trust.
        from ._common import confirm_untrusted_hooks

        return confirm_untrusted_hooks(request.message)
    if not sys.stdin.isatty():
        if request.kind == "integration_confirmation":
            click.echo("Not running interactively — continuing without confirmation.")
            return True
        return request.default
    return click.confirm(request.message, default=True if request.kind == "remeasure_complete" else request.default)


class _BenchmarkGroup(click.Group):
    """Click group for ``sparkrun benchmark`` with:

    - Backwards-compat fallback so ``sparkrun benchmark <recipe>`` keeps
      working (routes to ``performance`` if registered, else ``run``).
    - Name aliases: ``perf`` → ``performance``.
    """

    _ALIASES: dict[str, str] = {"perf": "performance"}

    def get_command(self, ctx, cmd_name):
        cmd_name = self._ALIASES.get(cmd_name, cmd_name)
        # Lazy: re-register category commands if they aren't present yet.
        if cmd_name not in self.commands and cmd_name in self._categories_dynamic():
            _register_category_commands(self)
        return super().get_command(ctx, cmd_name)

    def resolve_command(self, ctx, args):
        if args and args[0] in self._ALIASES:
            args = list(args)
            args[0] = self._ALIASES[args[0]]
        return super().resolve_command(ctx, args)

    def _categories_dynamic(self) -> set[str]:
        try:
            from sparkrun.core.bootstrap import list_benchmark_categories

            return set(list_benchmark_categories())
        except Exception:
            return set()

    def parse_args(self, ctx, args):
        # Ensure category subcommands are registered before we use ``self.commands``
        # to decide what counts as a "known" subcommand vs. a fallback recipe name.
        # Lazy registration here keeps SAF bootstrapping out of module-import time
        # (which would pollute the autouse ``isolate_stateful`` test fixture).
        _register_category_commands(self)
        # If none of the known subcommand names (or known aliases) appears as a
        # standalone token in the argument list, prepend the fallback target so
        # legacy ``sparkrun benchmark <recipe>`` keeps working.
        # Updated target: ``performance`` when registered, else ``run``.
        if args:
            all_known = set(self.commands) | set(self._ALIASES)
            has_subcommand = any(a in all_known for a in args if not a.startswith("-"))
            if not has_subcommand:
                fallback = "performance" if "performance" in self.commands else "run"
                args = [fallback] + list(args)
        return super().parse_args(ctx, args)


@click.group(cls=_BenchmarkGroup)
@click.pass_context
def benchmark(ctx):
    """Benchmark an inference recipe.

    Runs the full benchmark flow: launch inference, run benchmark, stop
    inference.

    Manage benchmark profiles via the registry subcommands:

      {app_command} registry list-benchmark-profiles

      {app_command} registry show-benchmark-profile <name>

    Examples:

      {app_command} benchmark qwen3-1.7b-sglang --solo

      {app_command} benchmark qwen3-1.7b-sglang --tp 2 --profile spark-arena-v1

      {app_command} benchmark qwen3-1.7b-sglang -b depth=0,2048,4096 -b tg=32,128

      {app_command} benchmark qwen3-1.7b-sglang --skip-run --solo
    """
    pass


def _shared_run_options(f):
    """All Click options/arguments shared by ``benchmark run`` and the per-category
    subcommands.  Apply as a single decorator so the option stack stays in one place.
    """
    decorators = [
        click.argument("recipe_name", type=RECIPE_NAME),
        host_options,
        recipe_override_options,
        click.option("--solo", is_flag=True, help="Force single-node mode"),
        click.option(
            "--offline/--online",
            "offline",
            default=None,
            help="Launch from existing images and models only, with no internet access. The benchmark application runs with "
            "HF_HUB_OFFLINE=1 on this machine and fails if it needs the network: its tokenizer (the model's, or the "
            "app's fallback such as gpt2) must already be in this machine's Hugging Face cache, which the launch "
            "preflight does not check. --online overrides a cluster set to offline.",
        ),
        click.option("--port", type=int, default=None, help="Override serve port"),
        click.option("--profile", default=None, type=PROFILE_NAME, help="Benchmark profile name or file path"),
        click.option("--framework", default=None, help="benchmarking framework (default from config.default_benchmark_framework)"),
        click.option(
            "--output",
            "output_file",
            default=None,
            type=click.Path(),
            help="Exact filename for results YAML; JSON/CSV sidecars are named alongside it",
        ),
        click.option("-b", "--benchmark-option", "bench_options", multiple=True, help="Override benchmark arg: -b key=value (repeatable)"),
        click.option(
            "--api-key-env",
            default=None,
            help="Name of the environment variable to read the API key from (e.g. OPENAI_API_KEY).",
        ),
        click.option(
            "--exit-on-first-fail/--no-exit-on-first-fail",
            "exit_on_first_fail",
            default=True,
            # hide this option for now, added for historical reasons, landscape has changed; it needs reconsideration (relates to #266)
            hidden=True,
            help="Abort benchmark on first failure; scheduled task progress remains resumable (default: enabled)",
        ),
        click.option("--no-stop", is_flag=True, help="Don't stop inference after benchmarking"),
        click.option("--skip-run", is_flag=True, help="Skip launching inference (benchmark existing instance)"),
        click.option("--sync-tuning", is_flag=True, help="Sync tuning configs from registries before benchmarking"),
        click.option("--rootful", is_flag=True, help="Run with --privileged as root inside container (legacy behavior)"),
        click.option(
            "--trust",
            is_flag=True,
            default=False,
            hidden=HIDE_ADVANCED_OPTIONS,
            help="Run the recipe's hooks (pre_exec, mods, post_exec, post_commands) and host-path overrides without "
            "confirmation, even when the recipe comes from an untrusted registry or URL",
        ),
        click.option(
            "--timeout",
            "bench_timeout",
            type=int,
            default=None,
            help="Benchmark timeout in seconds (default: %d, or from profile)" % DEFAULT_BENCHMARK_TIMEOUT,
        ),
        click.option("--fresh", is_flag=True, default=False, help="Force fresh start, deleting prior state if any"),
        click.option(
            "--resume",
            "resume_flag",
            is_flag=True,
            default=False,
            help="Non-interactive resume: if existing state matches, resume from there; otherwise start fresh.",
        ),
        dry_run_option,
        click.option(
            "--scheduler",
            "scheduler_name",
            default=None,
            help="Registered scheduler name (e.g. 'greedy', 'occupancy-sparse', 'occupancy-dense'). Defaults to the recipe's scheduler field, then 'greedy'.",
            hidden=HIDE_ADVANCED_OPTIONS,
        ),
        click.option(
            "--executor-args",
            multiple=True,
            hidden=HIDE_ADVANCED_OPTIONS,
            help="Arguments passed directly to the container executor (e.g. docker run)",
        ),
        click.argument("extra_args", nargs=-1, type=click.UNPROCESSED),
    ]
    # Apply in reverse so the first item in the list ends up outermost (Click
    # applies decorators bottom-up; reversing preserves declaration order).
    for dec in reversed(decorators):
        f = dec(f)
    return f


def _invoke_benchmark(ctx, *, category, **kwargs):
    """Shared body for ``benchmark run`` / per-category subcommands.

    Resolves the ResumeMode from the ``resume_flag``/``fresh`` kwargs, then
    delegates to ``_run_benchmark`` with the pinned *category*.

    Plugin-contributed options are decoded into generic integration settings.
    """
    from sparkrun.api._benchmark_models import ResumeMode

    resume_flag = kwargs.pop("resume_flag", False)
    fresh = kwargs.pop("fresh", False)
    integrations = ctx.command.pop_extension_values(ctx, kwargs)

    if resume_flag and fresh:
        raise click.UsageError("--resume and --fresh are mutually exclusive")
    if resume_flag:
        _resume_mode = ResumeMode.IF_EXISTS
    elif fresh:
        _resume_mode = ResumeMode.FRESH
    else:
        _resume_mode = ResumeMode.AUTO

    bench_result = _run_benchmark(
        ctx,
        recipe_name=kwargs.pop("recipe_name"),
        hosts=kwargs.pop("hosts"),
        hosts_file=kwargs.pop("hosts_file"),
        cluster_name=kwargs.pop("cluster_name"),
        tensor_parallel=kwargs.pop("tensor_parallel"),
        pipeline_parallel=kwargs.pop("pipeline_parallel"),
        data_parallel=kwargs.pop("data_parallel"),
        gpu_mem=kwargs.pop("gpu_mem"),
        max_model_len=kwargs.pop("max_model_len"),
        options=kwargs.pop("options"),
        image=kwargs.pop("image"),
        solo=kwargs.pop("solo"),
        port=kwargs.pop("port"),
        profile=kwargs.pop("profile"),
        framework=kwargs.pop("framework"),
        output_file=kwargs.pop("output_file"),
        bench_options=kwargs.pop("bench_options"),
        api_key_env=kwargs.pop("api_key_env"),
        exit_on_first_fail=kwargs.pop("exit_on_first_fail"),
        no_stop=kwargs.pop("no_stop"),
        skip_run=kwargs.pop("skip_run"),
        sync_tuning=kwargs.pop("sync_tuning"),
        rootful=kwargs.pop("rootful"),
        trust=kwargs.pop("trust", False),
        bench_timeout=kwargs.pop("bench_timeout"),
        dry_run=kwargs.pop("dry_run"),
        executor_args=kwargs.pop("executor_args"),
        extra_args=kwargs.pop("extra_args"),
        resume_mode=_resume_mode,
        scheduler_name=kwargs.pop("scheduler_name"),
        host_list=kwargs.pop("host_list", None),
        cluster_mgr=kwargs.pop("cluster_mgr", None),
        host_context=kwargs.pop("host_context", None),
        category=category,
        integrations=integrations,
        offline=kwargs.pop("offline", None),
    )

    return bench_result


@benchmark.command("run", cls=ExtensibleCommand, extension_target="benchmark.run")
@_shared_run_options
@click.pass_context
@with_host_context
def benchmark_run(ctx, **kwargs):
    """Run a benchmark against an inference recipe."""
    return _invoke_benchmark(ctx, category=None, **kwargs)


def _make_category_command(category: str, *, doc: str | None = None):
    """Build a Click command bound to a specific benchmark category.

    The command shares the entire ``_shared_run_options`` stack with
    ``benchmark run`` and pins the *category* so framework defaulting /
    validation runs in ``_run_benchmark``.
    """

    @click.command(category, cls=ExtensibleCommand, extension_target="benchmark.run")
    @_shared_run_options
    @click.pass_context
    @with_host_context
    def _cmd(ctx, **kwargs):
        return _invoke_benchmark(ctx, category=category, **kwargs)

    _cmd.name = category
    _cmd.__doc__ = doc or "Run a %s benchmark." % category
    return _cmd


def _register_category_commands(group):
    """Register a subcommand for every registered benchmark category.

    Categories with no plugins are skipped; registration is idempotent.
    """
    try:
        from sparkrun.core.bootstrap import list_benchmark_categories

        cats = list_benchmark_categories()
    except Exception:
        return
    for cat in cats:
        if cat in group.commands:
            continue
        group.add_command(_make_category_command(cat), name=cat)


# Per-category subcommand registration happens lazily on the first
# ``benchmark`` invocation (see ``_BenchmarkGroup.parse_args`` and
# ``get_command``) so importing this module never bootstraps SAF — that
# would pollute test fixtures and double-init the plugin registry.


@benchmark.command("resume", cls=ExtensibleCommand, extension_target="benchmark.resume")
@click.argument("benchmark_id")
@dry_run_option
@click.pass_context
def benchmark_resume(ctx, benchmark_id, dry_run, **kwargs):
    """Resume a paused benchmark by id."""
    sctx = _get_context(ctx)
    _resume_benchmark_run(ctx, benchmark_id, dry_run, sctx=sctx, integrations=ctx.command.pop_extension_values(ctx, kwargs))


def _echo_benchmark_failure(e) -> "NoReturn":
    """Render a ``BenchmarkFailed`` and exit with its code.  Never returns.

    The single rendering point for both benchmark entry points (``_run_benchmark``
    and ``_resume_benchmark_run``), which previously disagreed: one printed the
    message, the other exited silently.

    A legacy ``exit_code=0`` is still rendered as ordinary output. Normal
    completed resumes return a result and are rendered by the resume adapter. The
    ``"Error: "`` prefix is stripped because most raise sites already embed one
    and we add our own.
    """
    msg = str(e).removeprefix("Error: ")
    if e.exit_code == 0:
        click.echo(msg)
        sys.exit(0)
    click.echo("Error: %s" % msg, err=True)
    sys.exit(e.exit_code if e.exit_code is not None else 1)


def _resume_benchmark_run(ctx, benchmark_id: str, dry_run: bool, *, sctx=None, integrations=None):
    """Thin CLI shell over ``sparkrun.api._benchmark.resume_benchmark``.

    Shared by ``benchmark resume`` and ``arena benchmark resume``.  Sets up
    the CLI progress emitter, delegates the orchestration to the API, and
    translates typed exceptions into ``click.echo`` + ``sys.exit``.  Returns
    public ``BenchmarkResult`` on success; otherwise ``sys.exit`` is called
    and this never returns.
    """
    from sparkrun.api._benchmark import _resume_benchmark
    from sparkrun.api._errors import BenchmarkFailed, NoResumableState, SparkrunError

    if sctx is None:
        sctx = _get_context(ctx)

    try:
        result = _resume_benchmark(benchmark_id, dry_run=dry_run, sctx=sctx, emitter=_CliEmitter(), integrations=integrations)
        if result.already_complete:
            click.echo("Benchmark %s is already complete. Nothing to resume." % benchmark_id)
        return result
    except KeyboardInterrupt:
        sys.exit(130)
    except BenchmarkFailed as e:
        _echo_benchmark_failure(e)
    except NoResumableState as e:
        click.echo("Error: %s" % e, err=True)
        sys.exit(1)
    except SparkrunError as e:
        click.echo("Error: %s" % e, err=True)
        sys.exit(1)


def _run_benchmark(
    ctx,
    recipe_name,
    hosts,
    hosts_file,
    cluster_name,
    tensor_parallel,
    pipeline_parallel,
    data_parallel,
    gpu_mem,
    max_model_len,
    options,
    image,
    solo,
    port,
    profile,
    framework,
    output_file,
    bench_options,
    api_key_env,
    exit_on_first_fail,
    no_stop,
    skip_run,
    sync_tuning,
    rootful,
    bench_timeout,
    dry_run,
    executor_args,
    extra_args,
    trust: bool = False,
    export_results_files=True,
    *,
    resume_mode: "ResumeMode",
    decision_callback: "Callable[[BenchmarkDecision], bool] | None" = None,
    integrations: dict[str, dict] | None = None,
    scheduler_name: str | None = None,
    host_list=None,
    cluster_mgr=None,
    host_context: "HostContext | None" = None,
    category: str | None = None,
    offline: bool | None = None,
):
    """Thin CLI presentation shell over ``sparkrun.api._benchmark._execute_benchmark``.

    Translates Click-shaped flags into ``BenchmarkOptions``, sets up the CLI
    progress emitter, calls the orchestration, and translates typed exceptions
    back into ``click.echo`` + ``sys.exit``.

    Returns the internal ``sparkrun.benchmarking.base.BenchmarkExecution`` so
    CLI callers can inspect the execution outcome.
    """
    from sparkrun.api._benchmark_models import BenchmarkOptions
    from sparkrun.api._benchmark import _execute_benchmark
    from sparkrun.api._errors import (
        BenchmarkFailed,
        NoResumableState,
        SparkrunError,
    )
    from sparkrun.core.hosts import parse_host_list

    sctx = _get_context(ctx)

    decision_callback = decision_callback or _cli_decision

    # Parse bench_options key=value strings into a dict for BenchmarkOptions.
    # Validation (insecure api_key, malformed) happens in _execute_benchmark.
    bench_args_dict: dict = {}
    for opt_str in bench_options or ():
        if "=" not in opt_str:
            click.echo("Error: --bench-option must be key=value, got: %s" % opt_str, err=True)
            sys.exit(1)
        key, _, val = opt_str.partition("=")
        stripped_key = key.strip()
        if "api_key" in stripped_key.lower():
            click.echo(
                "Error: Passing '%s' via --bench-option is insecure. "
                "Please use the --api-key-env flag to pass it via an environment variable instead." % stripped_key,
                err=True,
            )
            sys.exit(1)
        bench_args_dict[stripped_key] = val.strip()

    # Build overrides dict from CLI recipe-override flags so _execute_benchmark
    # receives them via options.overrides.
    _dummy_recipe = None
    _overrides_from_flags: dict = {}
    if image:
        _overrides_from_flags["image"] = image
    if port:
        _overrides_from_flags["port"] = port
    # Recipe loading is deferred to the API, so the recipe-override flags can't
    # be applied here.  Thread them through ``options.overrides`` instead; the
    # API feeds the whole dict to ``apply_recipe_overrides``, which is what maps
    # ``gpu_mem`` onto ``gpu_memory_utilization`` and resolves the runtime.
    if tensor_parallel is not None:
        _overrides_from_flags["tensor_parallel"] = tensor_parallel
    if pipeline_parallel is not None:
        _overrides_from_flags["pipeline_parallel"] = pipeline_parallel
    if data_parallel is not None:
        _overrides_from_flags["data_parallel"] = data_parallel
    if gpu_mem is not None:
        _overrides_from_flags["gpu_mem"] = gpu_mem
    if max_model_len is not None:
        _overrides_from_flags["max_model_len"] = max_model_len
    # Apply options tuple (list of key=value strings from --option/-o flags).
    # Values go through ``coerce_value`` and malformed entries are rejected —
    # both matching ``apply_recipe_overrides``, which parses this same form on
    # the ``sparkrun run`` path.
    from sparkrun.utils import coerce_value

    for opt_str in options or ():
        k2, sep, v2 = opt_str.partition("=")
        k2 = k2.strip()
        if not sep or not k2:
            click.echo("Error: --option must be key=value, got: %s" % opt_str, err=True)
            sys.exit(1)
        _overrides_from_flags[k2] = coerce_value(v2.strip())

    if host_context is None:
        # Direct callers that bypass ``with_host_context`` (tests, plugins).
        from ._common import resolve_host_context

        host_context = resolve_host_context(hosts, hosts_file, cluster_name, sctx.config, sctx=sctx)
    cluster_cfg = host_context.cluster
    _enter_offline_mode(offline, host_context.cluster_def, benchmark_apps=True)

    opts = BenchmarkOptions(
        recipe=recipe_name,
        category=category,
        framework=framework,
        profile=profile,
        bench_args=bench_args_dict,
        # ``host_list`` is the resolved list from ``with_host_context``; ``hosts``
        # is the raw ``--hosts`` value, which is a comma-separated *string*.
        # Both go through ``parse_host_list`` so neither form can reach
        # ``BenchmarkOptions.hosts`` (a ``tuple[str, ...]``) as a character split.
        hosts=tuple(parse_host_list(host_list or hosts)),
        cluster=cluster_cfg.name,
        overrides=_overrides_from_flags,
        resume=resume_mode,
        skip_run=skip_run,
        no_stop=no_stop,
        exit_on_first_fail=exit_on_first_fail,
        timeout=bench_timeout,
        api_key_env=api_key_env,
        integrations=integrations or {},
        output_file=output_file,
        export_files=export_results_files,
        solo=solo,
        dry_run=dry_run,
        scheduler=scheduler_name,
        rootful=rootful,
        trust=bool(trust),
        sync_tuning=bool(sync_tuning),
        extra_docker_opts=tuple(executor_args) if executor_args else None,
        progress_callback=None,
        decision_callback=decision_callback,
        offline=offline,
    )

    emitter = _CliEmitter(
        show_recipe=True,
        host_source=describe_host_source(
            hosts=hosts, hosts_file=hosts_file, cluster_name=cluster_name, cluster_mgr=cluster_mgr, config=sctx.config
        ),
        verbose=(ctx.find_root().obj or {}).get("verbose", 0) >= 1,
        decision_callback=decision_callback,
    )

    try:
        bench_result = _execute_benchmark(opts, sctx=sctx, emitter=emitter)
    except KeyboardInterrupt:
        click.echo("")
        click.echo("Interrupted.")
        sys.exit(130)
    except BenchmarkFailed as e:
        # Print before exiting.  This used to `sys.exit(e.exit_code)` without
        # rendering the message, so every failure carried up from the launch —
        # including the full "inference launch failed: <reason>" chain — exited
        # rc=1 with *no output at all*, on stdout, stderr or the log, at any -v
        # level.  Kept identical to the `_resume_benchmark_run` handler so the
        # two entry points can't diverge again.
        _echo_benchmark_failure(e)
    except NoResumableState as e:
        click.echo("Error: %s" % e, err=True)
        sys.exit(1)
    except SparkrunError as e:
        click.echo("Error: %s" % e, err=True)
        sys.exit(1)

    return bench_result
