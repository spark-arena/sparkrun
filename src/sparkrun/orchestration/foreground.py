"""Capture workload instances before releasing a foreground launch's reservation."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sparkrun.core.config import SparkrunConfig
    from sparkrun.orchestration.executor import Executor

logger = logging.getLogger(__name__)


@dataclass
class ForegroundInstances:
    executor: Executor
    instances: dict[tuple[str, str], str]
    ssh_kwargs: dict
    config: SparkrunConfig | None = None

    @classmethod
    def capture(cls, executor, containers, ssh_kwargs, *, config=None):
        """Resolve immutable identities while startup still owns the hosts.

        Acquisition errors abort before releasing coordination. Never fall back
        to a mutable name when an instance could not be established.
        """
        from sparkrun.orchestration.primitives import run_script_on_host

        instances = {}
        for host, name in dict.fromkeys(containers):
            result = run_script_on_host(host, executor.for_host(host).capture_instance_cmd(name), ssh_kwargs=ssh_kwargs, timeout=30)
            identity = result.stdout.strip()
            if not result.success or not identity:
                raise RuntimeError("Cannot capture foreground workload instance %s on %s" % (name, host))
            instances[host, name] = identity
        return cls(executor, instances, ssh_kwargs, config)

    def target(self, host, name):
        """The immutable exec target (Docker ID) of the captured instance."""
        return self.executor.for_host(host).instance_exec_target(name, self.instances[host, name])

    def cleanup(self, *, failed=False):
        """Best-effort, coordinated teardown of these instances only.

        A completed relaunch may already have reused the names. An active
        relaunch may own the hosts now. Neither authorizes removing its work.
        """
        from sparkrun.core.coordination import ResourceBusy, reservation_keys, reserve_resources
        from sparkrun.orchestration.primitives import run_script_on_host

        if failed and not self.executor.config.auto_remove:
            logger.warning("Foreground workload failed; --no-rm preserves its instances for inspection")
            return
        hosts = list(dict.fromkeys(host for host, _ in self.instances))
        reservation = (
            reserve_resources(self.config.config_path.parent, reservation_keys(hosts)) if self.config is not None else nullcontext()
        )
        try:
            with reservation:
                for (host, name), identity in self.instances.items():
                    try:
                        command = self.executor.for_host(host).stop_instance_cmd(name, identity)
                        result = run_script_on_host(host, command, ssh_kwargs=self.ssh_kwargs, timeout=30)
                        if not result.success:
                            logger.warning("Foreground cleanup did not confirm for %s on %s", name, host)
                    except Exception:
                        logger.warning("Foreground cleanup failed for %s on %s", name, host, exc_info=True)
        except ResourceBusy:
            logger.warning("Skipping foreground cleanup: another operation owns the hosts; inspect the workload before stopping it")
        except Exception:
            logger.warning("Could not reserve hosts for foreground cleanup; inspect the workload before stopping it", exc_info=True)
