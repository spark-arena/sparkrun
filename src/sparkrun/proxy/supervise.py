"""Detached supervisor for a relay-fronted gateway started in the background.

``proxy start`` without ``--foreground`` used to spawn the gateway and exit,
which left nothing alive to own the public port across a restart.  For a
gateway that runs behind the relay (issue #342) it now spawns this module
instead, which rebuilds the engine from a spec file and runs exactly what
``proxy start --foreground`` runs: the relay, the gateway behind it, and the
supervision loop that replaces the gateway without closing the port.

Usage: ``python -m sparkrun.proxy.supervise <spec.json>`` (written by
:meth:`GatewaySupervisor.start_detached_supervisor`; deleted on read because
it holds the master key).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def run(spec_path: str) -> int:
    """Rebuild the engine described by *spec_path* and supervise it in the foreground."""
    path = Path(spec_path)
    try:
        spec = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        logger.error("Cannot read gateway supervisor spec %s: %s", spec_path, exc)
        return 1
    finally:
        path.unlink(missing_ok=True)

    from sparkrun.api._context import default_sctx
    from sparkrun.api.proxy._ops import _engine_class, _gateway_context_kwargs
    from sparkrun.proxy._supervisor import exit_status

    _interrupt_on_termination()
    sctx = default_sctx()
    engine_cls = _engine_class(spec["gateway"])
    kwargs = dict(spec["engine"])
    config_path = kwargs.pop("config_path", None)
    if kwargs.get("state_dir"):
        kwargs["state_dir"] = Path(kwargs["state_dir"])
    engine = engine_cls(**kwargs, **_gateway_context_kwargs(engine_cls, sctx))
    engine._gateway_log_files = True
    rc = engine.start(
        config_path=Path(config_path) if config_path else None,
        foreground=True,
        autodiscover_kwargs=spec.get("autodiscover") or None,
    )
    return exit_status(rc) if rc else 0


def _interrupt_on_termination() -> None:
    """Make SIGTERM / SIGHUP raise KeyboardInterrupt.

    supervise_foreground turns that into an orderly shutdown: the relay
    first, so nothing new is accepted, then the gateways.
    """
    import signal

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None:
            signal.signal(sig, interrupt)


def main() -> None:
    """Entry point for ``python -m sparkrun.proxy.supervise``."""
    if len(sys.argv) != 2:
        print("Usage: python -m sparkrun.proxy.supervise <spec.json>", file=sys.stderr)
        sys.exit(2)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [supervisor] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    sys.exit(run(sys.argv[1]))


if __name__ == "__main__":
    main()
