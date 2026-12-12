"""TensorRT-LLM runtime for sparkrun.

Uses MPI (OpenMPI) for multi-node tensor parallelism.  Instead of
installing openssh-server inside containers, a custom mpirun rsh agent
routes through host-level SSH + ``docker exec`` into worker containers.

Solo mode (tp=1) uses the standard sleep-infinity + exec pattern.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from sparkrun.orchestration.mpi import DEFAULT_CONTAINER_SSH_KEY, build_rsh_wrapper
from sparkrun.runtimes._util import default_env_hf_offline, ptrace_executor_config
from sparkrun.core.validation import RecipeIssue
from sparkrun.utils.data import integer_setting, float_setting
from sparkrun.runtimes.base import RuntimePlugin

if TYPE_CHECKING:
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.core.recipe import Recipe
    from sparkrun.orchestration.comm_env import ClusterCommEnv

logger = logging.getLogger(__name__)

# TRT-LLM CLI flag mapping (trtllm-serve flags)
_TRTLLM_FLAG_MAP = {
    "port": "--port",
    "host": "--host",
    "tensor_parallel": "--tp_size",
    "pipeline_parallel": "--pp_size",
    "expert_parallel": "--ep_size",
    "max_num_tokens": "--max_num_tokens",
    "max_batch_size": "--max_batch_size",
    "max_model_len": "--max_seq_len",
    "backend": "--backend",
    "tokenizer": "--tokenizer",
    "kv_cache_free_gpu_memory_fraction": "--kv_cache_free_gpu_memory_fraction",
    "trust_remote_code": "--trust_remote_code",
}

_TRTLLM_BOOL_FLAGS = {"trust_remote_code"}

# Extra docker options required by TRT-LLM for large memory allocations
_TRTLLM_EXTRA_DOCKER_OPTS = ["--ulimit", "memlock=-1", "--ulimit", "stack=67108864"]

# Fixed container-internal path for the extra LLM API config YAML
_EXTRA_CONFIG_PATH = "/tmp/extra-llm-api-config.yml"
_EXTRA_CONFIG_FLAG = "--extra_llm_api_options"

# Keys in recipe defaults that map to extra-llm-api-config.yml
_EXTRA_CONFIG_KEYS = {
    "free_gpu_memory_fraction",
    "kv_cache_dtype",
    "kv_cache_enable_block_reuse",
    "cuda_graph_padding",
    "cuda_graph_max_batch_size",
    "moe_backend",
    "print_iter_log",
}


class TrtllmRuntime(RuntimePlugin):
    """TensorRT-LLM runtime using MPI for multi-node inference.

    Multi-node orchestration uses ``mpirun`` with a custom rsh wrapper
    script that routes through host-level SSH and ``docker exec``.
    This avoids installing openssh-server inside containers.

    Solo mode (single host) uses the standard sleep-infinity + exec
    pattern inherited from the base class.
    """

    required_feature_flag = "runtime.trtllm"

    runtime_name = "trtllm"
    default_image_prefix = "nvcr.io/nvidia/tensorrt-llm/release"
    # mpirun starts every rank from the head with one environment.
    supports_per_node_env = False

    def cluster_strategy(self) -> str:
        """TRT-LLM uses native clustering with MPI orchestration."""
        return "native"

    def known_config_keys(self) -> frozenset[str]:
        """Flag-map keys plus the keys that land in the extra-config YAML.

        TRT-LLM takes much of its tuning through
        ``--extra_llm_api_options`` rather than CLI flags, so those keys are
        consumed by ``_build_extra_config`` and are not in the flag map.  See
        :func:`sparkrun.core.launcher.report_unmapped_config_keys`.
        """
        return frozenset(_TRTLLM_FLAG_MAP) | {
            "backend",
            "cuda_graph_max_batch_size",
            "cuda_graph_padding",
            "free_gpu_memory_fraction",
            "kv_cache_enable_block_reuse",
            "moe_backend",
            "print_iter_log",
        }

    def serve_flag_map(self):
        return _TRTLLM_FLAG_MAP

    def _augment_extra_config_flag(self, command: str, recipe: Recipe, overrides: dict[str, Any] | None = None) -> str:
        """Append ``--extra_llm_api_options`` if extra config keys are present.

        When ``_build_extra_config`` produces YAML content but the flag
        is not already in the command string, append it so the config
        file written by ``_pre_serve`` (solo) or ``_run_cluster`` is
        actually consumed by ``trtllm-serve``.
        """
        if _EXTRA_CONFIG_FLAG in command:
            return command
        if self._build_extra_config(recipe, overrides) is None:
            return command
        return "%s %s %s" % (command.rstrip(), _EXTRA_CONFIG_FLAG, _EXTRA_CONFIG_PATH)

    def generate_command(
        self,
        recipe: Recipe,
        overrides: dict[str, Any],
        is_cluster: bool,
        num_nodes: int = 1,
        head_ip: str | None = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
    ) -> str:
        """Generate the trtllm-serve command.

        For cluster mode, the command is later wrapped by ``mpirun``
        via ``_build_mpirun_command``.  This method produces just the
        ``trtllm-serve`` invocation.
        """
        config = recipe.build_config_chain(overrides)

        # If recipe has an explicit command template, render it
        rendered = recipe.render_command(config)
        if rendered:
            rendered = self._augment_extra_config_flag(rendered, recipe, overrides)
            if skip_keys:
                rendered = self.strip_flags_from_command(
                    rendered,
                    skip_keys,
                    _TRTLLM_FLAG_MAP,
                    _TRTLLM_BOOL_FLAGS,
                )
            return rendered

        cmd = self._build_command(recipe, config, skip_keys=skip_keys)
        return self._augment_extra_config_flag(cmd, recipe, overrides)

    def _build_command(self, recipe: Recipe, config, skip_keys: set[str] | frozenset[str] = frozenset()) -> str:
        """Build the trtllm-serve command from structured config."""
        from sparkrun.utils.shell import quote

        prepared = config.get("_prepared_model_path")
        parts = ["trtllm-serve", quote(str(prepared)) if prepared else recipe.model]

        # Default to pytorch backend if not specified
        backend = config.get("backend")
        if not backend:
            parts.extend(["--backend", "pytorch"])

        parts.extend(
            self.build_flags_from_map(
                config,
                _TRTLLM_FLAG_MAP,
                bool_keys=_TRTLLM_BOOL_FLAGS,
                skip_keys=skip_keys,
            )
        )

        return " ".join(parts)

    def _build_mpirun_command(
        self,
        serve_cmd: str,
        host_ips: list[str],
        nccl_env: dict[str, str] | None = None,
        extra_env_keys: list[str] | None = None,
        ranks_per_node: int = 1,
    ) -> str:
        """Wrap a trtllm-serve command with mpirun for multi-node execution.

        Args:
            serve_cmd: The ``trtllm-serve`` command string.
            host_ips: Management IPs for all hosts (order = rank order).
            nccl_env: NCCL environment variables to propagate via ``-x``.
            extra_env_keys: Additional env var names to propagate.
            ranks_per_node: MPI ranks per host (1 on DGX Spark / 1-GPU
                hosts; derived from placement on multi-GPU hosts).

        Returns:
            Complete ``mpirun`` command string.
        """
        parts = [
            "mpirun",
            "--allow-run-as-root",
            "--mca",
            "plm_rsh_agent",
            "/tmp/sparkrun-rsh-wrapper.sh",
            "--mca",
            "rmaps_ppr_n_pernode",
            str(ranks_per_node),
            "-H",
            ",".join(host_ips),
        ]

        # Propagate NCCL env vars
        env_keys_to_pass = set()
        if nccl_env:
            env_keys_to_pass.update(nccl_env.keys())
        # Always propagate common keys
        env_keys_to_pass.update(
            [
                "NCCL_SOCKET_IFNAME",
                "UCX_NET_DEVICES",
                "OMPI_MCA_btl_tcp_if_include",
                "HF_TOKEN",
                "NCCL_CUMEM_ENABLE",
            ]
        )
        if extra_env_keys:
            env_keys_to_pass.update(extra_env_keys)

        for key in sorted(env_keys_to_pass):
            parts.extend(["-x", key])

        # Wrap serve command with trtllm-llmapi-launch
        parts.extend(["trtllm-llmapi-launch", serve_cmd])

        return " ".join(parts)

    @staticmethod
    def _generate_rsh_wrapper(
        host_ip_map: dict[str, str],
        cluster_id: str,
        ssh_key_path: str = DEFAULT_CONTAINER_SSH_KEY,
    ) -> str:
        """Generate the bash rsh wrapper script for mpirun.

        Thin shim over :func:`sparkrun.orchestration.mpi.build_rsh_wrapper`,
        which is shared with ``sparkrun setup rdma-test`` — the two are the
        same mechanism, and a second copy would drift into a multi-node hang.

        Args:
            host_ip_map: Mapping of management IP to container name.
            cluster_id: Cluster ID for container naming (unused here,
                names are in host_ip_map values).
            ssh_key_path: Path to SSH private key inside the container.

        Returns:
            Complete bash script as a string.
        """
        return build_rsh_wrapper(host_ip_map, ssh_key_path=ssh_key_path)

    @staticmethod
    def _build_extra_config(recipe: Recipe, overrides: dict[str, Any] | None = None, *, config: Any = None) -> str | None:
        """Generate extra-llm-api-config.yml YAML content from the config chain.

        *config* is an already-built ``recipe.build_config_chain(overrides)``
        (what ``_pre_serve`` receives); otherwise the chain is built here from
        *overrides*. Every caller must pass the launch's overrides one way or
        the other: ``generate_command`` adds ``--extra_llm_api_options`` from
        the same chain, so a file built from recipe defaults alone would be
        missing (flag, no file) or stale (CLI ``-o`` value dropped).

        Returns ``None`` if no extra config keys are present.
        """
        if config is None:
            config = recipe.build_config_chain(overrides)
        extra: dict[str, Any] = {}

        # print_iter_log
        print_log = config.get("print_iter_log")
        if print_log is not None:
            extra["print_iter_log"] = bool(print_log)

        # kv_cache_config
        kv_cache: dict[str, Any] = {}
        frac = config.get("free_gpu_memory_fraction")
        if frac is not None:
            kv_cache["free_gpu_memory_fraction"] = float_setting(frac, key="free_gpu_memory_fraction")
        kv_dtype = config.get("kv_cache_dtype")
        if kv_dtype is not None:
            kv_cache["dtype"] = str(kv_dtype)
        block_reuse = config.get("kv_cache_enable_block_reuse")
        if block_reuse is not None:
            kv_cache["enable_block_reuse"] = bool(block_reuse)
        if kv_cache:
            extra["kv_cache_config"] = kv_cache

        # cuda_graph_config
        cuda_graph: dict[str, Any] = {}
        padding = config.get("cuda_graph_padding")
        if padding is not None:
            cuda_graph["enable_padding"] = bool(padding)
        cg_max_batch = config.get("cuda_graph_max_batch_size")
        if cg_max_batch is not None:
            cuda_graph["max_batch_size"] = integer_setting(cg_max_batch, key="cuda_graph_max_batch_size")
        if cuda_graph:
            extra["cuda_graph_config"] = cuda_graph

        # moe_config
        moe: dict[str, Any] = {}
        moe_backend = config.get("moe_backend")
        if moe_backend is not None:
            moe["backend"] = str(moe_backend)
        if moe:
            extra["moe_config"] = moe

        if not extra:
            return None

        return yaml.safe_dump(extra, default_flow_style=False)

    def log_vocabulary(self):
        """TRT-LLM's ``[10/11/2026-08:12:34 UTC] [TRT-LLM] [E] …`` and glog ``E1011 08:12:34.123 …``."""
        from sparkrun.core.log_vocabulary import LogRule, LogVocabulary

        return LogVocabulary(
            rules=(LogRule(r"\[TRT-LLM\]", "process"),),
            signature=r"^\[\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2} UTC\]|^[IWEF]\d{4} \d{2}:\d{2}:\d{2}\.\d+",
            aliases=("trt-llm",),
        )

    def version_commands(self) -> dict[str, str]:
        cmds = super().version_commands()
        cmds["trtllm"] = "python3 -c 'import tensorrt_llm; print(tensorrt_llm.__version__)' 2>/dev/null || echo unknown"
        return cmds

    def get_common_env(self):
        return default_env_hf_offline()

    def get_cluster_env(self, head_ip: str, num_nodes: int) -> dict[str, str]:
        """Return TRT-LLM cluster environment variables."""
        return {
            **RuntimePlugin.get_cluster_env(self, head_ip, num_nodes),
            "OMPI_ALLOW_RUN_AS_ROOT": "1",  # TODO: only if rootful
            "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",  # TODO: only if rootful
            "NCCL_CUMEM_ENABLE": "0",
            "OMPI_MCA_rmaps_ppr_n_pernode": "1",
        }

    def get_extra_docker_opts(self) -> list[str]:
        """Return ulimit flags required by TRT-LLM."""
        return list(_TRTLLM_EXTRA_DOCKER_OPTS)

    def default_executor_config(self) -> dict[str, Any]:
        """Allow attaching a stack sampler to a stalled ``mpirun`` rank.

        A hung collective shows up as every rank sitting in the same wait, and
        the ranks are children of ``mpirun``, not of an operator's exec shell —
        so inspecting one needs ``CAP_SYS_PTRACE``.  See
        :func:`~sparkrun.runtimes._util.ptrace_executor_config`.
        """
        return {**super().default_executor_config(), **ptrace_executor_config()}

    def runtime_cache_paths(self, *, fingerprint: str = "") -> dict:
        """Persist the TRT-LLM autotuner output plus the torch-path JIT caches.

        The autotuner is the reason issue #256 exists: without
        ``TLLM_AUTOTUNER_CACHE_PATH`` the MoE tactic profiling is redone on
        every launch, minutes at a time on a large model.

        It is also the one cache in the codebase that cannot key itself.  The
        file records the TRT-LLM version and GPU but validates neither on load,
        and holds tactics for exactly one model/parallelism/dtype — so the
        recipe fingerprint goes in the *filename*, independent of whatever the
        directory key happens to be.  ``key_by_image`` (see
        :meth:`runtime_cache_defaults`) handles the version axis; this handles
        the configuration axis.
        """
        from sparkrun.core.runtime_cache import CachePath

        paths = {
            "TORCHINDUCTOR_CACHE_DIR": CachePath("inductor"),
            "TRITON_CACHE_DIR": CachePath("triton"),
        }
        if fingerprint:
            paths["TLLM_AUTOTUNER_CACHE_PATH"] = CachePath("autotune/%s.cache" % fingerprint, file=True)
        return paths

    def runtime_cache_defaults(self) -> dict[str, object]:
        """Opt TRT-LLM into image-keyed cache directories.

        The global default is off because the content-addressed caches that
        dominate (inductor / Triton / FlashInfer) do not need it.  TRT-LLM's
        autotuner does: it happily loads a file written by a different
        container image, which is precisely the staleness the issue reporter
        observed.  Declaring it here rather than in each recipe means every
        TRT-LLM recipe — including ones users write — is safe by default.
        """
        return {"key_by_image": True}

    def get_extra_volumes(self) -> dict[str, str]:
        """Mount SSH keys for mpirun inter-node communication."""
        ssh_dir = Path.home() / ".ssh"
        if ssh_dir.is_dir():
            return {str(ssh_dir): "/tmp/.ssh:ro"}
        return {}

    def _pre_serve(
        self,
        hosts_containers: list[tuple[str, str]],
        ssh_kwargs: dict,
        dry_run: bool,
        recipe: Recipe | None = None,
        config_chain=None,
        trust: bool = False,
        cache_dir: str | None = None,
    ) -> None:
        """Write extra-llm-api-config.yml into containers before serve.

        Extends the base ``_pre_serve`` to inject the extra LLM API config
        YAML (kv_cache_config, cuda_graph_config, moe_config, etc.) into
        every container.  This is the solo-mode counterpart of the config
        injection that ``_run_cluster`` performs in step 6.
        """
        super()._pre_serve(
            hosts_containers,
            ssh_kwargs,
            dry_run,
            recipe=recipe,
            config_chain=config_chain,
            trust=trust,
            cache_dir=cache_dir,
        )

        if recipe is None:
            return
        extra_yaml = self._build_extra_config(recipe, config=config_chain)
        if extra_yaml is None:
            return

        from sparkrun.orchestration.ssh import run_remote_command

        write_cmd = ("cat > %s << 'SPARKRUN_EOF'\n%sSPARKRUN_EOF") % (_EXTRA_CONFIG_PATH, extra_yaml)

        executor = self._resolve_executor()
        for host, container_name in hosts_containers:
            exec_cmd = executor.for_host(host).exec_cmd(container_name, write_cmd)
            result = run_remote_command(
                host,
                exec_cmd,
                timeout=30,
                dry_run=dry_run,
                **ssh_kwargs,
            )
            if not result.success and not dry_run:
                logger.warning(
                    "Failed to write extra-llm-api-config.yml on %s: %s",
                    host,
                    result.stderr[:100],
                )
            else:
                logger.info("Wrote extra-llm-api-config.yml into %s on %s", container_name, host)

    def validate_recipe(self, recipe: Recipe) -> list[str | RecipeIssue]:
        """Validate TRT-LLM-specific recipe fields."""
        issues = super().validate_recipe(recipe)

        # Deliberately left as a bare string (→ warning, not a launch blocker).
        # It inspects ``~/.ssh`` on the *control* machine, which need not be a
        # cluster member at all, so a missing directory is a hint that mpirun
        # may not have keys — not evidence that it doesn't.
        if recipe.min_nodes and recipe.min_nodes > 1:
            ssh_dir = Path.home() / ".ssh"
            if not ssh_dir.is_dir():
                issues.append(
                    "[trtllm] Multi-node requires SSH keys at ~/.ssh for mpirun inter-node communication. No ~/.ssh directory found."
                )

        return issues

    def _cluster_log_mode(self) -> str:
        """TRT-LLM cluster uses docker logs (mpirun output goes to stdout)."""
        return "docker"

    # --- Cluster stop ---

    def _stop_cluster(
        self,
        hosts: list[str],
        cluster_id: str,
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
    ) -> int:
        """Stop a TRT-LLM native cluster."""
        return self._stop_native_cluster(hosts, cluster_id, config=config, dry_run=dry_run)

    # --- Cluster launch ---

    def _run_cluster(
        self,
        hosts: list[str],
        image: str,
        serve_command: str = "",
        recipe: Recipe | None = None,
        overrides: dict[str, Any] | None = None,
        *,
        cluster_id: str = "sparkrun0",
        env: dict[str, str] | None = None,
        cache_dir: str | None = None,
        config: SparkrunConfig | None = None,
        dry_run: bool = False,
        detached: bool = True,
        comm_env: "ClusterCommEnv | None" = None,
        skip_keys: set[str] | frozenset[str] = frozenset(),
        extra_docker_opts: list[str] | None = None,
        **kwargs,
    ) -> int:
        """Orchestrate a multi-node TRT-LLM cluster using MPI.

        Steps:
        1. Clean up existing containers on all hosts.
        2. Detect InfiniBand (resolve_nccl_env).
        3. Detect management IPs on all hosts.
        4. Launch all containers with sleep infinity (parallel).
        5. Verify containers are running on all hosts.
        6. Write rsh wrapper + extra config into head container.
        7. Exec mpirun on head container.
        """
        import time

        from sparkrun.orchestration.primitives import (
            detect_host_ip,
            is_container_running,
        )
        from sparkrun.orchestration.ssh import run_remote_command
        from sparkrun.runtimes._cluster_ops import (
            ClusterContext,
            cleanup_after_failure,
            cleanup_ranked_containers,
            launch_containers_parallel,
            resolve_comm_env,
            run_pre_serve_hooks,
        )

        progress = kwargs.pop("progress", None)
        cluster = kwargs.pop("cluster", None)
        backends = kwargs.pop("backends", None)
        placement = kwargs.pop("placement", None)
        runtime_cache = kwargs.pop("runtime_cache", None)
        platform_env_by_host = kwargs.pop("platform_env_by_host", None)
        trust = kwargs.pop("trust", False)

        executor = self._resolve_executor()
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
        extra_docker_opts = self.get_extra_docker_opts()

        self._print_cluster_banner(
            "TRT-LLM MPI Cluster Launcher",
            hosts,
            image,
            cluster_id,
            {"Nodes": ctx.num_nodes},
            dry_run,
        )

        if progress:
            progress.begin_runtime_steps(7)

        # Step 1: Cleanup
        t0 = time.monotonic()
        if progress:
            progress.step("Cleaning up existing containers")
        else:
            logger.info("Step 1/7: Cleaning up existing containers for cluster '%s'...", cluster_id)
        cleanup_ranked_containers(ctx, executor)
        logger.info("Step 1/7: Cleanup done (%.1fs)", time.monotonic() - t0)

        # Step 2: InfiniBand detection
        t0 = time.monotonic()
        if progress:
            progress.step("Detecting InfiniBand")
        else:
            logger.info("Step 2/7: InfiniBand detection...")
        # New path uses CollectiveBackend.env_for_host via backends;
        # backends must be threaded through by the launcher (the legacy
        # backend-free IB env resolution has been removed).
        if backends is None:
            raise RuntimeError("backends is None; legacy IB env resolution is deprecated and no backends were provided.")
        comm_env = resolve_comm_env(ctx, comm_env, backends=backends)
        logger.info("Step 2/7: IB step done (%.1fs)", time.monotonic() - t0)

        # Step 3: Detect management IPs on all hosts
        t0 = time.monotonic()
        if progress:
            progress.step("Detecting management IPs")
        else:
            logger.info("Step 3/7: Detecting management IPs on %d host(s)...", ctx.num_nodes)
        host_ip_map: dict[str, str] = {}  # management_ip -> container_name
        host_ips: list[str] = []  # ordered by rank
        for rank, host in enumerate(hosts):
            try:
                ip = detect_host_ip(host, ssh_kwargs=ctx.ssh_kwargs, dry_run=dry_run, mgmt_interface=ctx.mgmt_interface, peers=hosts)
            except RuntimeError as e:
                logger.error("%s", e)
                return 1
            container_name = self._resolve_executor().node_container_name(cluster_id, rank)
            host_ip_map[ip] = container_name
            host_ips.append(ip)
            logger.info("  Rank %d: %s -> %s (IP: %s)", rank, host, container_name, ip)
        logger.info("Step 3/7: IP detection done (%.1fs)", time.monotonic() - t0)

        # Step 4: Launch all containers with sleep infinity (parallel)
        t0 = time.monotonic()
        if progress:
            progress.step("Launching containers")
        else:
            logger.info("Step 4/7: Launching %d container(s) with sleep infinity...", ctx.num_nodes)
        containers = [(host, self._resolve_executor().node_container_name(cluster_id, rank)) for rank, host in enumerate(hosts)]
        container_ranks = {self._resolve_executor().node_container_name(cluster_id, rank): rank for rank, _ in enumerate(hosts)}
        combined_docker_opts = (self.get_extra_docker_opts() or []) + (extra_docker_opts or [])
        rc = launch_containers_parallel(
            ctx,
            containers,
            executor,
            comm_env,
            extra_docker_opts=combined_docker_opts or None,
            runtime=self,
            recipe=recipe,
            container_ranks=container_ranks,
        )
        if rc != 0:
            return rc
        logger.info("Step 4/7: Containers launched (%.1fs)", time.monotonic() - t0)

        # Step 5: Verify containers are running
        t0 = time.monotonic()
        if progress:
            progress.step("Verifying containers")
        else:
            logger.info("Step 5/7: Verifying containers are running...")
        if not dry_run:
            for rank, host in enumerate(hosts):
                container_name = self._resolve_executor().node_container_name(cluster_id, rank)
                if not is_container_running(host, container_name, ssh_kwargs=ctx.ssh_kwargs):
                    logger.error(
                        "Container %s not running on %s (rank %d)",
                        container_name,
                        host,
                        rank,
                    )
                    cleanup_after_failure(
                        ctx,
                        executor,
                        reason=f"container {container_name} not running on {host}",
                    )
                    return 1
            logger.info("Step 5/7: All containers verified (%.1fs)", time.monotonic() - t0)
        else:
            logger.info("Step 5/7: [dry-run] Would verify containers")

        # Step 6: Write rsh wrapper + extra config into head container
        t0 = time.monotonic()
        head_host = hosts[0]
        head_container = self._resolve_executor().node_container_name(cluster_id, 0)
        if progress:
            progress.step("Writing rsh wrapper")
        else:
            logger.info("Step 6/7: Writing rsh wrapper into head container %s...", head_container)

        # Determine SSH key path inside container
        ssh_key_path = "/tmp/.ssh/id_ed25519"

        # Generate rsh wrapper
        rsh_wrapper = self._generate_rsh_wrapper(
            host_ip_map,
            cluster_id,
            ssh_key_path=ssh_key_path,
        )

        # Write wrapper into head container
        write_wrapper_cmd = (
            "cat > /tmp/sparkrun-rsh-wrapper.sh << 'SPARKRUN_EOF'\n%sSPARKRUN_EOF\nchmod +x /tmp/sparkrun-rsh-wrapper.sh"
        ) % rsh_wrapper

        exec_write = self._resolve_executor().exec_cmd(head_container, write_wrapper_cmd)
        result = run_remote_command(
            head_host,
            exec_write,
            timeout=30,
            dry_run=dry_run,
            **ctx.ssh_kwargs,
        )
        if not result.success and not dry_run:
            logger.error("Failed to write rsh wrapper (rc=%d):", result.returncode)
            for line in (result.stderr or "").rstrip().splitlines():
                logger.error("  %s", line)
            cleanup_after_failure(ctx, executor, reason="rsh wrapper write failed")
            return 1

        # Write extra-llm-api-config.yml if needed
        if recipe is not None:
            extra_config_yaml = self._build_extra_config(recipe, overrides)
            if extra_config_yaml:
                write_config_cmd = ("cat > %s << 'SPARKRUN_EOF'\n%sSPARKRUN_EOF") % (_EXTRA_CONFIG_PATH, extra_config_yaml)
                exec_config = self._resolve_executor().exec_cmd(head_container, write_config_cmd)
                result = run_remote_command(
                    head_host,
                    exec_config,
                    timeout=30,
                    dry_run=dry_run,
                    **ctx.ssh_kwargs,
                )
                if not result.success and not dry_run:
                    logger.error("Failed to write extra config (rc=%d):", result.returncode)
                    for line in (result.stderr or "").rstrip().splitlines():
                        logger.error("  %s", line)
                    cleanup_after_failure(ctx, executor, reason="extra LLM config write failed")
                    return 1
                logger.info("  Extra LLM API config written to %s", _EXTRA_CONFIG_PATH)

        logger.info("Step 6/7: Rsh wrapper written (%.1fs)", time.monotonic() - t0)

        # Cluster setup above already wrote the effective extra config (with
        # CLI overrides). Run generic recipe/mod hooks once on every node,
        # without repeating the solo override's config writer.
        run_pre_serve_hooks(
            self,
            ctx,
            containers,
            recipe,
            overrides,
            trust=trust,
            cache_dir=cache_dir,
            runtime_setup=False,
        )

        # Step 7: Exec mpirun on head container
        t0 = time.monotonic()
        if progress:
            progress.step("Executing mpirun on head")
        else:
            logger.info("Step 7/7: Executing mpirun on head container...")

        # Build the trtllm-serve command (generate_command auto-appends
        # --extra_llm_api_options when extra config keys are present)
        if serve_command:
            trtllm_cmd = serve_command
        elif recipe is not None:
            trtllm_cmd = self.generate_command(
                recipe,
                overrides or {},
                is_cluster=True,
                num_nodes=ctx.num_nodes,
                head_ip=host_ips[0],
                skip_keys=skip_keys,
            )
        else:
            logger.error("No serve command or recipe provided")
            return 1

        # Build mpirun command (head-host env since mpirun runs in head container).
        # When placement carries multi-GPU hosts, derive slot count from
        # the heaviest host so MPI doesn't cap every host to 1 rank.
        head_env = comm_env.get_env(ctx.head_host) if comm_env else None
        ranks_per_node = ctx.placement.max_ranks_per_host if ctx.placement else 1
        mpirun_cmd = self._build_mpirun_command(
            trtllm_cmd,
            host_ips,
            nccl_env=head_env,
            ranks_per_node=ranks_per_node or 1,
            extra_env_keys=list(getattr(recipe, "env_templates", None) or {}),
        )

        logger.info("mpirun command:")
        for line in mpirun_cmd.strip().splitlines():
            logger.info("  %s", line)

        # Exec mpirun on head container
        foreground = None
        serve_container = head_container
        if not detached and not dry_run:
            from sparkrun.orchestration.foreground import ForegroundInstances

            foreground = ForegroundInstances.capture(executor, containers, ctx.ssh_kwargs, config=config)
            serve_container = foreground.target(head_host, head_container)
        exec_mpirun = self._resolve_executor().exec_cmd(
            container_name=serve_container,
            command=mpirun_cmd,
            detach=detached,
        )
        # A detached exec returns once mpirun is started, so a wall-clock cap
        # guards against a hung dispatch. In the foreground mpirun *is* the
        # server: it blocks for the server's life and its exit status is what
        # a supervisor (``export systemd``'s Restart=on-failure) reacts to, so
        # it gets no cap, and the launch's host reservation is released first
        # rather than held for that life. Connection info goes out before the
        # wait, since afterwards the server is gone.
        if not detached:
            from sparkrun.core.coordination import release_reservations

            self._print_connection_info(hosts, cluster_id, per_node_logs=True)
            release_reservations()
        try:
            result = run_remote_command(
                head_host,
                exec_mpirun,
                timeout=60 if detached else None,
                dry_run=dry_run,
                **ctx.ssh_kwargs,
            )
        except BaseException:
            if foreground is not None:
                foreground.cleanup(failed=True)
            raise
        logger.info("Step 7/7: mpirun dispatched (%.1fs)", time.monotonic() - t0)

        if not dry_run and not result.success:
            logger.error("mpirun exec failed on %s (rc=%d):", head_host, result.returncode)
            for line in (result.stderr or "").rstrip().splitlines():
                logger.error("  %s", line)
            if result.stdout:
                logger.error("mpirun stdout:")
                for line in result.stdout.rstrip().splitlines():
                    logger.error("  %s", line)
            if foreground is not None:
                foreground.cleanup(failed=True)
            else:
                cleanup_after_failure(ctx, executor, reason="mpirun exec failed")
            return 1

        if foreground is not None:
            foreground.cleanup()
        if detached:
            self._print_connection_info(hosts, cluster_id, per_node_logs=True)
        return 0
