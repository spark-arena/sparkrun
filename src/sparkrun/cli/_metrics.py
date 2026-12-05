"""Thin terminal/JSON consumer of the public runtime metrics API."""

import json

import click

from sparkrun.cli._common import _get_context


@click.command("metrics")
@click.argument("workload_id")
@click.option("--cluster", default=None)
@click.option("--json", "output_json", is_flag=True)
@click.option("--watch", is_flag=True)
@click.option("--interval", default=2.0, type=click.FloatRange(min=0, min_open=True))
@click.pass_context
def metrics(ctx, workload_id, cluster, output_json, watch, interval):
    """Read runtime counters and gauges for WORKLOAD_ID; watch to derive rates."""
    from sparkrun import api
    from sparkrun.api._wire import to_wire

    with api.open_runtime_metrics_target(workload_id, cluster=cluster, sctx=_get_context(ctx)) as target:
        stream = target.watch(interval=interval) if watch else None
        frames = stream if stream is not None else (target.read(),)
        try:
            for frame in frames:
                if output_json:
                    click.echo(json.dumps(to_wire(frame)))
                elif frame.sample is None:
                    click.echo(f"{frame.state}: {frame.error_message}")
                else:
                    click.echo(f"{frame.sample.workload_id} ({frame.state})")
                    for metric in (*frame.sample.metrics, *frame.rates):
                        identity = " ".join(f"{k}={v}" for k, v in metric.labels)
                        click.echo(f"  {metric.name}: {metric.value:g} {metric.unit} {identity}".rstrip())
        finally:
            if stream is not None:
                stream.close()
