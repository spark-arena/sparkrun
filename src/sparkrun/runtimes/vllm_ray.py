"""Native vLLM runtime for sparkrun."""

from __future__ import annotations

from sparkrun.core.operation import submit as _operation_submit

import logging
from typing import Any, TYPE_CHECKING

from scitrera_app_framework import ext_parse_bool

from sparkrun.runtimes.base import RuntimePlugin
from sparkrun.runtimes._vllm_common import VllmRuntimeBase, VLLM_FLAG_MAP, VLLM_BOOL_FLAGS
from sparkrun.utils.text import excerpt

if TYPE_CHECKING:
    from sparkrun.core.recipe import Recipe
    from sparkrun.core.validation import RecipeIssue
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.orchestration.comm_env import ClusterCommEnv

logger = logging.getLogger(__name__)


class VllmRayRuntime(VllmRuntimeBase):
    """vLLM runtime using Ray for multi-node clustering.

    Uses Ray head/worker orchestration for distributed inference.
    Registered as ``"vllm-ray"``; the virtual ``"vllm"`` alias
    routes here when the recipe hints at Ray usage.
    """

    runtime_name = "vllm-ray"
    default_image_prefix = "ghcr.io/spark-arena/dgx-vllm-eugr-nightly-tf5"

    def get_family(self) -> str:
        return "vllm"

    def validate_recipe(self, recipe: Recipe) -> list[str | RecipeIssue]:
        issues = super().validate_recipe(recipe)
        dp = recipe.defaults.get("data_parallel")
        if dp is not None and int(dp) > 1:
            # Declared as an error: the Ray backend cannot serve this, so the
            # launch would spend image + model distribution to fail at startup.
            issues.append(
                self.recipe_error(
                    "data_parallel > 1 is not yet supported with the Ray backend; "
                    "switch to the vllm-distributed runtime (unset distributed_executor_backend=ray) "
                    "or set data_parallel=1."
                )
            )
        return issues

    def prepare(
        self,
        recipe: Recipe,
        hosts: list[str],
        config: "SparkrunConfig | None" = None,
        dry_run: bool = False,
        transfer_mode: str = "auto",
        overrides: dict[str, Any] | None = None,
    ) -> None:
        """Detect and add a draft model to distribution config if needed"""
        draft_model, draft_revision = self.detect_spec_config_draft(recipe)
        if draft_model:
            recipe.distribution_config.add_model(draft_model, revision=draft_revision)

    def generate_command(
        self,
        recipe: Recipe,
        overrides: dict[str, Any],
        is_cluster: bool,
        num_nodes: int = 1,
        head_ip: str | None = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Generate the vllm serve command."""
        config = recipe.build_config_chain(overrides)

        # If recipe has an explicit command template, render it
        rendered = recipe.render_command(config)
        if rendered:
            # Honor a defaults/-o value for the backend over a literal in the
            # command template (e.g. -o distributed_executor_backend=ray).
            rendered = self._apply_distributed_backend(rendered, config, skip_keys)
            # Ensure --distributed-executor-backend ray is present for cluster mode
            if is_cluster and not self.command_has_flag(rendered, "--distributed-executor-backend"):
                rendered = self.append_args(rendered, "--distributed-executor-backend ray")
            rendered = self._augment_vllm_served_model_name(
                rendered,
                recipe,
                config,
                skip_keys,
            )
            if skip_keys:
                rendered = self.strip_flags_from_command(
                    rendered,
                    skip_keys,
                    VLLM_FLAG_MAP,
                    VLLM_BOOL_FLAGS,
                )
            return rendered

        # Otherwise, build command from structured defaults
        return self._build_command(
            recipe,
            config,
            is_cluster,
            num_nodes,
            skip_keys=skip_keys,
            cluster_backend="ray",
        )

    def get_cluster_env(self, head_ip: str, num_nodes: int) -> dict[str, str]:
        """Return ray vLLM-specific cluster environment variables."""
        return {
            **RuntimePlugin.get_cluster_env(self, head_ip, num_nodes),
            "RAY_memory_monitor_refresh_ms": "0",
            "RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0",
        }

    # --- Ray env propagation fix (issue #135) ---

    @staticmethod
    def _write_ray_non_carry_over(
        head_host: str,
        head_container: str,
        comm_env: "ClusterCommEnv",
        ssh_kwargs: dict,
        dry_run: bool,
        *,
        executor=None,
    ) -> None:
        """Write ``ray_non_carry_over_env_vars.json`` in the head container.

        vLLM's Ray executor copies ``NCCL_*`` / ``UCX_*`` env vars from
        the head process to worker Ray actors.  When hosts have different
        IB configurations (e.g. cables on different CX-7 ports), this
        overwrites the workers' correct per-host values and causes NCCL
        initialization failures.

        vLLM reads ``/tmp/.config/vllm/ray_non_carry_over_env_vars.json``
        (a JSON array of env-var names) and skips those vars during
        propagation — so each worker keeps its own Docker-level env.

        Only called when ``comm_env`` has per-host overrides; when all
        hosts share identical IB config the file is unnecessary.
        """
        import json
        from sparkrun.orchestration.ssh import run_remote_script

        exclude_vars = sorted(comm_env.per_host_keys())
        if not exclude_vars:
            return

        json_content = json.dumps(exclude_vars)

        inner_cmd = (
            "mkdir -p /tmp/.config/vllm && "
            "printf '%%s\\n' '%s' > /tmp/.config/vllm/ray_non_carry_over_env_vars.json" % json_content.replace("'", "'\\''")
        )
        # Through the head's executor, like every other exec into a workload.
        if executor is None:
            from sparkrun.orchestration.executors.docker import DockerExecutor

            executor = DockerExecutor()
        script = executor.for_host(head_host).exec_cmd(head_container, inner_cmd)

        logger.info(
            "Excluding %d per-host env var(s) from Ray propagation: %s",
            len(exclude_vars),
            ", ".join(exclude_vars),
        )

        result = run_remote_script(
            head_host,
            script,
            timeout=30,
            dry_run=dry_run,
            **ssh_kwargs,
        )
        if not dry_run and not result.success:
            logger.warning(
                "Failed to write ray_non_carry_over_env_vars.json: %s",
                excerpt(result.stderr, 200),
            )

    # --- Log following hooks ---

    def _cluster_log_mode(self) -> str:
        """vLLM uses sleep-infinity + exec, so tail the serve log file."""
        return "file"

    def _worker_log_source(self, cluster_id, host, rank, *, ranked: bool, head_mode: str):
        """Ray workers log to container stdout, not to a serve log.

        The one runtime where workers don't share the head's log mode: only
        the head execs ``vllm serve`` (into ``/tmp/sparkrun_serve.log``),
        while a worker container's PID 1 *is* ``ray start --block``, so its
        output is the container's own stdout and ``docker logs`` is the
        right reader.  Ranks live inside the Ray cluster rather than mapping
        to containers, so worker sources carry no rank.
        """
        from sparkrun.core.log_source import MODE_STDOUT, LogSource

        return LogSource(
            host=host,
            container=self._resolve_executor().container_name(cluster_id, "worker"),
            role="worker",
            rank=None,
            mode=MODE_STDOUT,
            path=None,
        )

    # --- Cluster launch / stop ---

    def _stop_cluster(
        self,
        hosts: list[str],
        cluster_id: str,
        config=None,
        dry_run: bool = False,
    ) -> int:
        """Stop a vLLM Ray cluster."""
        from sparkrun.orchestration.primitives import build_ssh_kwargs, cleanup_containers

        executor = self._resolve_executor()
        head_container = executor.container_name(cluster_id, "head")
        worker_container = executor.container_name(cluster_id, "worker")
        ssh_kwargs = build_ssh_kwargs(config)

        cleanup_containers(
            hosts,
            [head_container, worker_container],
            ssh_kwargs=ssh_kwargs,
            dry_run=dry_run,
            executor=executor,
        )
        logger.info("Cluster '%s' stopped on %d host(s)", cluster_id, len(hosts))
        return 0

    @staticmethod
    def _resolve_dashboard(dashboard: bool | None, recipe) -> bool:
        """Resolve the tri-state Ray dashboard toggle to a concrete bool.

        Precedence: an explicit ``True``/``False`` (from ``--dashboard`` /
        ``--no-dashboard`` or the API) wins; otherwise the recipe's
        ``runtime_config.dashboard`` (a YAML bool or ``"true"``/``"on"`` string,
        coerced via SAF's ``ext_parse_bool``) applies; failing that, the
        dashboard defaults on (Ray starts it when ``--include-dashboard`` is
        absent).
        """
        if dashboard is not None:
            return dashboard
        value = (getattr(recipe, "runtime_config", None) or {}).get("dashboard")
        if value is None:
            return True
        return ext_parse_bool(value)

    def _run_cluster(
        self,
        hosts: list[str],
        image: str,
        serve_command: str,
        recipe=None,
        overrides=None,
        *,
        cluster_id: str = "sparkrun0",
        env: dict[str, str] | None = None,
        cache_dir: str | None = None,
        config=None,
        dry_run: bool = False,
        detached: bool = True,
        comm_env: "ClusterCommEnv | None" = None,
        ray_port: int = 46379,
        dashboard_port: int = 8265,
        dashboard: bool | None = None,
        extra_docker_opts: list[str] | None = None,
        **kwargs,
    ) -> int:
        """Orchestrate a multi-node Ray cluster for vLLM.

        Steps:
        1. Clean up existing containers on all hosts.
        2. Detect InfiniBand on all hosts (parallel).
        3. Launch Ray head on first host.
        4. Launch Ray workers on remaining hosts (parallel).
        5. Execute serve command on head node.
        """
        import time
        from sparkrun.runtimes._cluster_ops import (
            ClusterContext,
            cleanup_after_failure,
            cleanup_named_containers,
            dump_serve_log,
            resolve_comm_env,
            find_port,
            run_pre_serve_hooks,
        )
        from sparkrun.orchestration.primitives import is_valid_ip, wait_for_port
        from sparkrun.orchestration.ssh import run_remote_script

        progress = kwargs.pop("progress", None)
        cluster = kwargs.pop("cluster", None)
        backends = kwargs.pop("backends", None)
        trust = kwargs.pop("trust", False)
        placement = kwargs.pop("placement", None)
        runtime_cache = kwargs.pop("runtime_cache", None)
        platform_env_by_host = kwargs.pop("platform_env_by_host", None)
        combined_docker_opts = (self.get_extra_docker_opts() or []) + (extra_docker_opts or [])

        # Resolve the tri-state dashboard toggle now so the rest of the cluster
        # launch works with a concrete bool.
        dashboard = self._resolve_dashboard(dashboard, recipe)

        ctx = ClusterContext.build(
            self,
            hosts,
            image,
            cluster_id,
            env,
            cache_dir,
            config,
            dry_run,
            cluster=cluster,
            recipe=recipe,
            placement=placement,
            runtime_cache=runtime_cache,
            platform_env_by_host=platform_env_by_host,
        )
        head_container = self._resolve_executor().container_name(cluster_id, "head")
        worker_container = self._resolve_executor().container_name(cluster_id, "worker")

        if progress:
            progress.begin_runtime_steps(5)

        # Step 1: Cleanup
        t0 = time.monotonic()
        if progress:
            progress.step("Cleaning up existing containers")
        else:
            logger.info("Step 1/5: Cleaning up existing containers for cluster '%s'...", cluster_id)
        cleanup_named_containers(ctx, [head_container, worker_container], self._resolve_executor())
        logger.info("Step 1/5: Cleanup done (%.1fs)", time.monotonic() - t0)

        # Step 2: InfiniBand detection (skip if pre-detected nccl_env provided)
        t0 = time.monotonic()
        if progress:
            progress.step("Detecting InfiniBand")
        else:
            logger.info("Step 2/5: InfiniBand detection...")
        # When the launcher resolved per-host backends, route through
        # CollectiveBackend.env_for_host via resolve_comm_env; otherwise
        # fall through to the deprecated legacy resolver for callers
        # that haven't threaded backends yet.
        if backends is None:
            raise RuntimeError("backends is None; legacy IB env resolution is deprecated and no backends were provided.")
        comm_env = resolve_comm_env(ctx, comm_env, backends=backends)
        logger.info("Step 2/5: IB step done (%.1fs)", time.monotonic() - t0)

        # Auto-detect available ports to avoid collisions with running instances
        ray_port = find_port(ctx, ctx.head_host, ray_port)
        if dashboard:
            dashboard_port = find_port(ctx, ctx.head_host, dashboard_port)

        # print banner AFTER finalizing ports
        self._print_cluster_banner(
            "Ray Cluster Launcher",
            hosts,
            image,
            cluster_id,
            {"Ray Port": ray_port, "Dashboard Port": dashboard_port, "Command": serve_command[:80]},
            dry_run,
        )

        # Step 3: Launch Ray head
        t0 = time.monotonic()
        if progress:
            progress.step("Launching Ray head")
        else:
            logger.info("Step 3/5: Launching Ray head on %s...", ctx.head_host)
        head_nccl_env = comm_env.get_env(ctx.head_host) if comm_env else None
        executor = self._resolve_executor()
        head_labels = executor.workload_labels_for_cluster(
            cluster_id=cluster_id,
            recipe=recipe,
            runtime=self,
            placement=ctx.placement,
            host=ctx.head_host,
        )
        head_script = executor.generate_ray_head_script(
            image=image,
            container_name=head_container,
            ray_port=ray_port,
            dashboard_port=dashboard_port,
            dashboard=dashboard,
            env=ctx.env_for_host(ctx.head_host),
            volumes=ctx.volumes,
            nccl_env=head_nccl_env,
            extra_docker_opts=combined_docker_opts or None,
            sparkrun_labels=head_labels or None,
            mgmt_interface=ctx.mgmt_interface,
            peers=ctx.hosts,
        )
        head_result = run_remote_script(
            ctx.head_host,
            head_script,
            timeout=120,
            dry_run=dry_run,
            **ctx.ssh_kwargs,
        )
        if not head_result.success and not dry_run:
            logger.error("Failed to launch Ray head on %s (rc=%d):", ctx.head_host, head_result.returncode)
            for line in (head_result.stderr or "").rstrip().splitlines():
                logger.error("  %s", line)
            cleanup_after_failure(
                ctx,
                executor,
                container_names=[head_container],
                hosts=[ctx.head_host],
                reason="Ray head launch failed",
            )
            return 1

        head_ip = head_result.last_line if not dry_run else "<HEAD_IP>"
        if not dry_run and not is_valid_ip(head_ip):
            logger.error(
                "Could not determine head IP from output: %s",
                head_result.stdout[-200:],
            )
            cleanup_after_failure(
                ctx,
                executor,
                container_names=[head_container],
                hosts=[ctx.head_host],
                reason="Ray head IP not parseable",
            )
            return 1
        logger.info("  Ray head launched. HEAD_IP=%s", head_ip)

        if not dry_run:
            logger.info("  Waiting for Ray head port %s:%d...", ctx.head_host, ray_port)
            ready = wait_for_port(
                ctx.head_host,
                ray_port,
                max_retries=30,
                retry_interval=2,
                ssh_kwargs=ctx.ssh_kwargs,
                container_name=head_container,
            )
            if not ready:
                logger.error(
                    "Ray head failed to become ready. Check logs: ssh %s 'docker logs %s'",
                    ctx.head_host,
                    head_container,
                )
                cleanup_after_failure(
                    ctx,
                    executor,
                    container_names=[head_container],
                    hosts=[ctx.head_host],
                    reason="Ray head port did not open",
                )
                return 1
        logger.info("Step 3/5: Ray head ready (%.1fs)", time.monotonic() - t0)

        # Step 4: Launch Ray workers (parallel)
        t0 = time.monotonic()
        if ctx.worker_hosts:
            if progress:
                progress.step("Launching Ray workers")
            else:
                logger.info(
                    "Step 4/5: Launching %d Ray worker(s) on %s...",
                    len(ctx.worker_hosts),
                    ", ".join(ctx.worker_hosts),
                )
            # Generate per-host worker scripts so heterogeneous management
            # interfaces (e.g. wired on head, wifi on a worker) get the
            # right GLOO_SOCKET_IFNAME / NCCL_SOCKET_IFNAME / etc.
            from concurrent.futures import ThreadPoolExecutor, as_completed
            from sparkrun.orchestration.ssh import resolve_parallel_cap
            from sparkrun.runtimes._cluster_ops import _config_ssh_cap

            # Ray manages per-actor ranks internally; each host runs one
            # ``{cluster_id}_worker`` container, so we omit the rank label.
            with ThreadPoolExecutor(max_workers=resolve_parallel_cap(len(ctx.worker_hosts), _config_ssh_cap(ctx.config))) as _wpool:
                _wfutures = {}
                for _whost in ctx.worker_hosts:
                    _worker_labels = executor.workload_labels_for_cluster(
                        cluster_id=cluster_id, recipe=recipe, runtime=self, placement=ctx.placement, host=_whost
                    )
                    _whost_env = comm_env.get_env(_whost) if comm_env else None
                    _wscript = executor.for_host(_whost).generate_ray_worker_script(
                        image=image,
                        container_name=worker_container,
                        head_ip=head_ip,
                        ray_port=ray_port,
                        env=ctx.env_for_host(_whost),
                        volumes=ctx.volumes,
                        nccl_env=_whost_env,
                        extra_docker_opts=combined_docker_opts or None,
                        sparkrun_labels=_worker_labels or None,
                        mgmt_interface=ctx.mgmt_interface,
                        peers=ctx.hosts,
                    )
                    _wfutures[
                        _operation_submit(
                            _wpool,
                            run_remote_script,
                            _whost,
                            _wscript,
                            timeout=120,
                            dry_run=dry_run,
                            **ctx.ssh_kwargs,
                        )
                    ] = _whost
                worker_results = [f.result() for f in as_completed(_wfutures)]
            failed = [r for r in worker_results if not r.success and not dry_run]
            if failed:
                for r in failed:
                    logger.error("Ray worker launch failed on %s (rc=%d):", r.host, r.returncode)
                    for line in (r.stderr or "").rstrip().splitlines():
                        logger.error("  %s", line)
                cleanup_after_failure(
                    ctx,
                    executor,
                    container_names=[head_container, worker_container],
                    reason=f"{len(failed)} Ray worker(s) failed to launch",
                )
                return 1
            if not dry_run:
                logger.info(
                    "  Waiting 3s for workers to connect to head at %s:%d...",
                    head_ip,
                    ray_port,
                )
                time.sleep(3)
            if not progress:
                logger.info("Step 4/5: Workers launched (%.1fs)", time.monotonic() - t0)
        else:
            if progress:
                progress.step("Launching Ray workers")
                progress.detail("  No worker hosts, skipping")
            else:
                logger.info("Step 4/5: No worker hosts, skipping")

        # Pre-serve hook (e.g., apply mods to containers, run pre_exec)
        all_containers = [(ctx.head_host, head_container)]
        for worker in ctx.worker_hosts:
            all_containers.append((worker, worker_container))
        run_pre_serve_hooks(self, ctx, all_containers, recipe, overrides, trust=trust, cache_dir=cache_dir)

        # Prevent vLLM Ray from propagating per-host NCCL/transport env
        # vars from head to workers (GitHub issue #135).  Must run BEFORE
        # the serve command so the exclusion file is in place when vLLM
        # initializes the Ray executor.
        if comm_env and comm_env.per_host:
            self._write_ray_non_carry_over(
                ctx.head_host,
                head_container,
                comm_env,
                ctx.ssh_kwargs,
                ctx.dry_run,
                executor=executor,
            )

        # Step 5: Execute serve command on head
        t0 = time.monotonic()
        if progress:
            progress.step("Executing serve command on head")
        else:
            logger.info(
                "Step 5/5: Executing serve command on head node %s (container: %s)...",
                ctx.head_host,
                head_container,
            )
        foreground = None
        serve_container = head_container
        if not detached and not dry_run:
            from sparkrun.orchestration.foreground import ForegroundInstances

            foreground = ForegroundInstances.capture(executor, all_containers, ctx.ssh_kwargs, config=config)
            serve_container = foreground.target(ctx.head_host, head_container)
        exec_script = executor.generate_exec_serve_script(
            container_name=serve_container,
            serve_command=serve_command,
            env=ctx.env_for_host(ctx.head_host),
            detached=detached,
            sparkrun_labels=head_labels or None,
        )

        self._print_connection_info(hosts, cluster_id, head_ip=head_ip, dashboard_port=dashboard_port, dashboard=dashboard)

        # Detached dispatch returns once the serve process is started, so a
        # wall-clock cap guards against a hung dispatch. Foreground exec *is*
        # the serve process: it blocks for the server's life and its exit
        # status is what a supervisor (``export systemd``'s
        # Restart=on-failure) reacts to, so it gets no cap, and the launch's
        # host reservation is released first rather than held for that life.
        if not detached:
            from sparkrun.core.coordination import release_reservations

            release_reservations()
        try:
            exec_result = run_remote_script(
                ctx.head_host,
                exec_script,
                timeout=60 if detached else None,
                dry_run=dry_run,
                **ctx.ssh_kwargs,
            )
        except BaseException:
            if foreground is not None:
                foreground.cleanup(failed=True)
            raise
        logger.info("Step 5/5: Serve command dispatched (%.1fs)", time.monotonic() - t0)

        if dry_run:
            return 0
        if not exec_result.success:
            logger.error("Failed to exec serve on Ray head %s (rc=%d):", ctx.head_host, exec_result.returncode)
            for line in (exec_result.stderr or "").rstrip().splitlines():
                logger.error("  %s", line)
            # `docker logs` is blind to the serve script's redirected output
            # file -- emit it explicitly so the user sees the real traceback.
            dump_serve_log(ctx.head_host, serve_container, ctx.ssh_kwargs, executor=executor)
            if foreground is not None:
                foreground.cleanup(failed=True)
            else:
                cleanup_after_failure(
                    ctx,
                    executor,
                    container_names=[head_container, worker_container],
                    reason="Ray serve exec failed",
                )
            return 1
        if foreground is not None:
            foreground.cleanup()
        return 0

    def _print_connection_info(self, hosts, cluster_id, head_ip=None, dashboard_port=8265, dashboard=True):
        """Print vLLM-specific connection info including Dashboard URL."""
        logger.info("=" * 60)
        logger.info("Cluster launched successfully. Nodes: %d", len(hosts))
        logger.info("")
        logger.info("To view logs:    sparkrun logs <recipe> --hosts %s", ",".join(hosts))
        logger.info("To stop cluster: sparkrun stop <recipe> --hosts %s", ",".join(hosts))
        if head_ip and dashboard:
            logger.info("Dashboard:       http://%s:%d", head_ip, dashboard_port)
        logger.info("=" * 60)
