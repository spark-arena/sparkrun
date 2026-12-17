"""llama-benchy benchmarking framework plugin for sparkrun."""

from __future__ import annotations

from collections.abc import Mapping

import csv
import io
import json
import logging
import math
import shutil
from collections import defaultdict
from itertools import product
from logging import Logger
from typing import Any

from scitrera_app_framework import Variables

from sparkrun.benchmarking.base import (
    BenchmarkingPlugin,
    ProgressColumn,
    ProgressTableSpec,
)
from sparkrun.benchmarking._tokenizer import HF_URI_PREFIX, materialize as materialize_tokenizer
from sparkrun.benchmarking.scheduler import BenchTask
from sparkrun.core.benchmark_profiles import BenchmarkError

logger = logging.getLogger(__name__)

# llama-benchy args that accept multiple space-separated values on CLI,
# stored as comma-separated strings in profiles.
_LIST_ARGS = {"pp", "tg", "depth", "concurrency"}

# llama-benchy boolean flags (present = enabled, absent = disabled).
_BOOL_ARGS = {
    "no_cache",
    "enable_prefix_caching",
    "no_warmup",
    "skip_coherence",
    "adapt_prompt",
    "no_adapt_prompt",
    "save_total_throughput_timeseries",
    "save_all_throughput_timeseries",
    "exit_on_first_fail",
}

# Common shorthand aliases → canonical llama-benchy arg names.
# Profiles may use shorter key names for convenience.
_ARG_ALIASES: dict[str, str] = {
    "prefix_caching": "enable_prefix_caching",
}

_PASSTHROUGH_ARGS = {
    "tokenizer",  # tokenizer value configured in a recipe can pass-thru to benchmark profile definitions
}

# Runtime families whose OpenAI server rejects ``return_token_ids`` on a
# *streaming* request, which llama-benchy sends unconditionally on every
# measurement (``client.py:_build_generation_payload`` sets ``stream`` and
# ``return_token_ids`` together).  SGLang's
# ``entrypoints/openai/serving_chat.py`` raises for that pair:
#
#     return_token_ids is not supported with streaming on /v1/chat/completions.
#     Please set stream=false when using return_token_ids=true.
#
# Every measurement request 400s while the warmup and coherence probes — which
# set neither field — succeed, so the sweep looks healthy and reports nothing.
#
# This lives here rather than as a capability on ``RuntimePlugin`` because it is
# a workaround for one tool's payload, not a property sparkrun otherwise needs:
# nothing outside llama-benchy asks the question, and when llama-benchy moves to
# ``/v1/completions`` (which SGLang *does* serve token ids from while streaming)
# or SGLang implements it for chat, the fix is deleting this set.
_NO_STREAMING_TOKEN_IDS_FAMILIES = frozenset({"sglang"})


# ---------------------------------------------------------------------------
# Progress-table row generation (consumed by progress_ui via ProgressTableSpec)
# ---------------------------------------------------------------------------


def _safe_mean(values: list[float | None]) -> float | None:
    """Return arithmetic mean of non-None values, or None if list is empty."""
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _fmt_float(value: float | None, decimals: int = 1, missing: str = "…") -> str:
    """Format a float to *decimals* decimal places, or return *missing* if None."""
    if value is None:
        return missing
    return f"{value:.{decimals}f}"


def _mean_val(benchmark: dict[str, Any], field_name: str) -> float | None:
    """Read a llama-benchy metric field, unwrapping the ``{"mean": …}`` shape.

    llama-benchy reports a repeated measurement as a dict of summary statistics
    and a single measurement as a bare number, so both spellings reach here.
    """
    raw = benchmark.get(field_name)
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw.get("mean")
    return float(raw)


def _build_table_rows(consolidated: dict[str, Any]) -> list[tuple[int, int, float | None, float | None, float | None, int]]:
    """Aggregate consolidated llama-benchy JSON into ``(depth, conc, pp_ts, tg_ts, ttfr_ms, runs)`` rows.

    Groups benchmark entries by ``(context_size, concurrency)``.  Only
    non-context-prefill rows contribute to pp/tg/ttfr means (context-prefill
    entries measure cache warm-up and are intentionally excluded from the
    primary table columns).

    Returns rows sorted by (context_size, concurrency).
    """
    benchmarks: list[dict[str, Any]] = consolidated.get("benchmarks") or []

    pp_vals: dict[tuple[int, int], list[float | None]] = defaultdict(list)
    tg_vals: dict[tuple[int, int], list[float | None]] = defaultdict(list)
    ttfr_vals: dict[tuple[int, int], list[float | None]] = defaultdict(list)
    runs_count: dict[tuple[int, int], int] = defaultdict(int)
    seen_keys: set[tuple[int, int]] = set()

    for b in benchmarks:
        depth = int(b.get("context_size") or 0)
        conc = int(b.get("concurrency") or 1)
        key = (depth, conc)
        seen_keys.add(key)

        if bool(b.get("is_context_prefill_phase")):
            continue

        pp_vals[key].append(_mean_val(b, "pp_throughput"))
        tg_vals[key].append(_mean_val(b, "tg_throughput"))
        ttfr_vals[key].append(_mean_val(b, "ttfr"))

        # Number of measurement repetitions == len(values) on whichever
        # throughput dict carries it; prefer tg_throughput, then pp_throughput.
        run_repetitions = 0
        for field_name in ("tg_throughput", "pp_throughput"):
            metric = b.get(field_name)
            if isinstance(metric, dict):
                values = metric.get("values")
                if isinstance(values, list) and values:
                    run_repetitions = len(values)
                    break
        if run_repetitions == 0:
            run_repetitions = 1
        runs_count[key] += run_repetitions

    rows: list[tuple[int, int, float | None, float | None, float | None, int]] = []
    for key in sorted(seen_keys):
        depth, conc = key
        rows.append(
            (
                depth,
                conc,
                _safe_mean(pp_vals.get(key, [])),
                _safe_mean(tg_vals.get(key, [])),
                _safe_mean(ttfr_vals.get(key, [])),
                runs_count.get(key, 0),
            )
        )
    return rows


def _format_cell(value: Any, column: ProgressColumn) -> str:
    """Format a cell value for display in the progress table."""
    if column.name in ("pp t/s", "tg t/s", "ttfr ms"):
        return _fmt_float(value, missing="…")
    return str(value)


class LlamaBenchyFramework(BenchmarkingPlugin):
    """llama-benchy benchmarking framework.

    Uses ``uvx llama-benchy`` to run OpenAI-compatible inference benchmarks.
    Produces JSON output for machine-parseable results.
    """

    framework_name = "llama-benchy"
    # ``--model`` is the *weights* identity (llama-benchy tokenizes locally);
    # the request name is a separate ``--served-model-name``, injected by
    # ``prepare_benchmark_args`` below. See ``base.resolve_request_model``.
    model_argument_is_model_id = True
    default_args: dict[str, Any] = {
        "pp": [2048],
        "depth": [0],
        "prefix_caching": True,
    }
    passthrough_args = _PASSTHROUGH_ARGS

    def initialize(self, v: Variables, logger_arg: Logger) -> LlamaBenchyFramework:
        return self

    def prepare_benchmark_args(
        self,
        recipe,
        config_chain: Variables | Mapping[str, Any],
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Adapt llama-benchy's invocation to the server it will be pointed at.

        **``served_model_name``** — llama-benchy's ``--model`` is what sparkrun
        passes as ``recipe.model`` and is used for tokenization;
        ``--served-model-name`` is *the name sent in API calls*, defaulting to
        ``--model``.  So missing this makes every task request the model id from
        a server that only answers to the served name — HTTP 404, whole sweep
        fails (issue #257).  The config chain is blind to a name hardcoded in
        the recipe's ``command:``, hence the fallback.

        **``return_token_ids``** — suppressed for runtimes that reject it on a
        streaming request; see :data:`_NO_STREAMING_TOKEN_IDS_FAMILIES`.

        Both are merged by the caller with ``setdefault``, so anything the user
        passed with ``-b`` wins.
        """
        from sparkrun.core.recipe import extract_served_model_name_from_command

        extra: dict[str, Any] = {}
        served_model_name = config_chain.get("served_model_name") or extract_served_model_name_from_command(
            getattr(recipe, "command", None)
        )
        if served_model_name:
            extra["served_model_name"] = served_model_name

        if self._recipe_family(recipe) in _NO_STREAMING_TOKEN_IDS_FAMILIES:
            extra["extra_body"] = "return_token_ids=false"
            logger.warning(
                "%s rejects return_token_ids on streaming requests; benchmarking with "
                "return_token_ids=false. Token *totals* stay exact (read from the stream's "
                "usage), but token arrival times are interpolated — so peak throughput and "
                "the throughput timeseries are smoothed, which understates burstiness under "
                "speculative decoding. Override with '-b extra_body=return_token_ids=true'.",
                getattr(recipe, "runtime", "this runtime"),
            )
        return extra

    def finalize_benchmark_args(self, bench_args: dict[str, Any], recipe, *, offline: bool = False) -> dict[str, Any]:
        """Name a tokenizer llama-benchy can load when the model's root one needs remote code.

        Only when nobody set ``tokenizer`` (recipe, profile or ``-b`` win).
        Recorded as an ``hf://`` reference; see :mod:`sparkrun.benchmarking._tokenizer`.
        """
        if bench_args.get("tokenizer"):
            return bench_args
        from sparkrun.benchmarking._tokenizer import choose_tokenizer
        from sparkrun.models.download import is_gguf_model, parse_gguf_model_spec

        model = getattr(recipe, "model", None)
        if not model or is_gguf_model(model) or model.startswith(("/", "~", ".")):
            return bench_args
        model_id, _ = parse_gguf_model_spec(model)
        choice = choose_tokenizer(model_id, getattr(recipe, "model_revision", None), offline=offline)
        if choice.warning:
            logger.warning(choice.warning)
        if choice.argument:
            return {**bench_args, "tokenizer": choice.argument}
        return bench_args

    @staticmethod
    def _recipe_family(recipe) -> str:
        """Runtime family for *recipe*, or ``""`` when it can't be resolved.

        Family rather than runtime *name* so a variant (``eugr-vllm`` → ``vllm``)
        is covered without enumerating it.  Unresolvable → ``""``, which matches
        no entry: the workaround costs measurement fidelity, and paying that on a
        runtime we failed to identify would be the wrong default.
        """
        name = getattr(recipe, "runtime", None)
        if not name:
            return ""
        try:
            from sparkrun.core.bootstrap import get_runtime

            return get_runtime(name).get_family() or ""
        except Exception:
            logger.debug("could not resolve runtime %r for family lookup", name, exc_info=True)
            return ""

    def check_prerequisites(self) -> list[str]:
        """Check that uvx is available on PATH."""
        missing = []
        if shutil.which("uvx") is None:
            missing.append("uvx not found on PATH. Install uv: https://docs.astral.sh/uv/getting-started/installation/")
        return missing

    def apply_session_warmup_state(self, run_args: dict[str, Any], *, is_first_task: bool) -> dict[str, Any]:
        """llama-benchy: warmup + coherence checks run once per session on the
        first task; subsequent tasks suppress them via ``no_warmup`` /
        ``skip_coherence``.
        """
        out = dict(run_args)
        if not is_first_task:
            out.setdefault("no_warmup", True)
            out.setdefault("skip_coherence", True)
        return out

    def detect_version(self) -> str | None:
        """Resolve the llama-benchy version uvx will use for execution.

        Runs ``uvx llama-benchy --version`` once and parses the version
        token out of stdout.  Returns ``None`` on any failure — callers
        should treat ``None`` as "leave version floating".
        """
        import re
        import subprocess

        try:
            result = subprocess.run(
                ["uvx", "llama-benchy", "--version"],
                capture_output=True,
                text=True,
                timeout=300,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Could not detect llama-benchy version: %s", exc)
            return None

        if result.returncode != 0:
            logger.warning("`uvx llama-benchy --version` exited %d: %s", result.returncode, result.stderr.strip())
            return None

        text = (result.stdout or "") + "\n" + (result.stderr or "")
        match = re.search(r"\b(\d+\.\d+(?:\.\d+)?(?:[\w.+-]*)?)\b", text)
        if not match:
            logger.warning("Could not parse llama-benchy version from output: %s", text.strip()[:200])
            return None
        return match.group(1)

    def build_benchmark_command(
        self,
        target_url: str,
        model: str,
        args: dict[str, Any],
        result_file: str | None = None,
    ) -> list[str]:
        """Build the uvx llama-benchy command.

        Always uses ``--format json`` for machine-parseable output and
        ``--save-result`` to capture results to a file.

        If ``args`` carries a ``framework_pinned_version`` sentinel key, the
        package spec becomes ``llama-benchy@<version>`` so the same version
        is used on every call within a benchmark run (including resumes).
        """
        # Strip GGUF quant suffix (e.g. "repo/model-GGUF:Q4_K_M" → "repo/model-GGUF")
        # The colon syntax is a sparkrun convention; the served model uses the repo ID.
        from sparkrun.models.download import parse_gguf_model_spec

        model_id, _ = parse_gguf_model_spec(model)

        pinned_version = args.get("framework_pinned_version") if isinstance(args, dict) else None
        package_spec = "llama-benchy@%s" % pinned_version if pinned_version else "llama-benchy"

        cmd = [
            "uvx",
            package_spec,
            "--base-url",
            target_url,
            "--model",
            model_id,
            "--format",
            "json",
        ]

        if result_file:
            cmd.extend(["--save-result", result_file])

        # Render args as CLI flags
        for key, value in args.items():
            # Skip args we handle explicitly above
            if key in ("base_url", "model", "format", "save_result", "framework_pinned_version"):
                continue

            # Resolve shorthand aliases to canonical names
            key = _ARG_ALIASES.get(key, key)

            flag = "--" + key.replace("_", "-")

            if key == "tokenizer" and isinstance(value, str) and value.startswith(HF_URI_PREFIX):
                local = materialize_tokenizer(value)
                if local is None:
                    logger.warning("Tokenizer %s is not available locally; llama-benchy will choose its own", value)
                    continue
                value = local

            if key in _BOOL_ARGS or isinstance(value, bool):
                if value:
                    cmd.append(flag)
                continue

            if isinstance(value, list):
                # llama-benchy takes space-separated values after the flag
                cmd.append(flag)
                for item in value:
                    cmd.append(str(item))
                continue

            cmd.extend([flag, str(value)])

        return cmd

    def interpret_arg(self, key: str, value: str) -> Any:
        """Interpret a CLI string arg into the correct type.

        Known list args (pp, tg, depth, concurrency) become lists when
        comma-separated. Known booleans become bool. Others use coerce_value().
        """
        from sparkrun.utils import coerce_value

        # Resolve shorthand aliases
        key = _ARG_ALIASES.get(key, key)

        if key in _BOOL_ARGS:
            return coerce_value(value)

        if key in _LIST_ARGS or "," in value:
            return [coerce_value(v.strip()) for v in value.split(",")]

        return coerce_value(value)

    def estimate_test_count(self, args: dict[str, Any]) -> int | None:
        """Estimate total test combinations from benchmark args.

        llama-benchy runs the cartesian product of pp x tg x depth x concurrency,
        each repeated ``runs`` times.
        """
        pp = args.get("pp", [2048])
        tg = args.get("tg", [32])
        depth = args.get("depth", [0])
        concurrency = args.get("concurrency", [1])
        runs = args.get("runs", 3)

        def _len(v: Any) -> int:
            return len(v) if isinstance(v, list) else 1

        # noinspection PyBroadException
        try:
            combos = _len(pp) * _len(tg) * _len(depth) * _len(concurrency)
            return combos * int(runs) if combos > 0 else None
        except Exception:
            return None

    def build_task_list(
        self,
        base_args: dict[str, Any],
        schedule: list[dict[str, Any]] | None,
    ) -> list[BenchTask]:
        """Build a task list for llama-benchy, always returning a non-None list.

        If ``schedule`` is provided, each entry must contain ``depth`` (int) and
        ``concurrency`` (int). Other keys override ``base_args`` for that task.
        If ``schedule`` is None, builds the cartesian product of
        ``base_args["depth"]`` x ``base_args["concurrency"]``, depth-major.
        """
        import copy

        tasks: list[BenchTask] = []

        if schedule is not None:
            for idx, entry in enumerate(schedule):
                d = entry.get("depth")
                if not isinstance(d, int):
                    raise BenchmarkError("schedule entry %d missing/invalid 'depth' (must be int)" % idx)
                c = entry.get("concurrency")
                if not isinstance(c, int):
                    raise BenchmarkError("schedule entry %d missing/invalid 'concurrency' (must be int)" % idx)

                run_args = copy.deepcopy(base_args)
                for k, v in entry.items():
                    if k not in ("depth", "concurrency"):
                        run_args[k] = v
                run_args["depth"] = [d]
                run_args["concurrency"] = [c]

                tasks.append(
                    BenchTask(
                        index=idx,
                        label="d=%d c=%d" % (d, c),
                        run_args=run_args,
                        schedule_entry=dict(entry),
                    )
                )
        else:
            depths = base_args.get("depth", [0])
            if not isinstance(depths, list):
                depths = [depths]
            concurrencies = base_args.get("concurrency", [1])
            if not isinstance(concurrencies, list):
                concurrencies = [concurrencies]

            idx = 0
            for d in depths:
                for c in concurrencies:
                    run_args = dict(base_args)
                    run_args["depth"] = [d]
                    run_args["concurrency"] = [c]
                    tasks.append(
                        BenchTask(
                            index=idx,
                            label="d=%d c=%d" % (d, c),
                            run_args=run_args,
                            schedule_entry={"depth": d, "concurrency": c},
                        )
                    )
                    idx += 1

        return tasks

    # ------------------------------------------------------------------
    # Scheduler / aggregator / progress-UI integration
    # ------------------------------------------------------------------

    def result_filename_suffix(self, task: BenchTask) -> str:
        """Append ``_d{depth}_c{conc}`` to scheduler artifact filenames.

        Returns ``""`` if either depth or concurrency is missing from the
        task's run_args (e.g. malformed schedule entry).
        """
        run_args = task.run_args
        depth_list = run_args.get("depth") or []
        conc_list = run_args.get("concurrency") or []
        if not depth_list or not conc_list:
            return ""
        return "_d%d_c%d" % (int(depth_list[0]), int(conc_list[0]))

    def task_result_error(self, task: BenchTask, result: dict[str, Any]) -> str | None:
        """Require measured inference and every reported repetition, not just JSON."""
        args = task.run_args
        rows = result.get("benchmarks")
        if not isinstance(rows, list):
            return "missing benchmark measurements"
        repeats = args.get("runs", 3)
        if type(repeats) is not int or repeats < 1:
            return "invalid requested repetition count"

        def choices(key, default):
            value = args.get(key, [default])
            return value if isinstance(value, list) else [value]

        def finite(value):
            return type(value) in (int, float) and math.isfinite(value) and value >= 0

        for pp, tg, depth, concurrency in product(choices("pp", 2048), choices("tg", 32), choices("depth", 0), choices("concurrency", 1)):
            phases = (True, False) if depth > 0 and args.get("prefix_caching", True) else (False,)
            for prefill in phases:
                matches = [
                    row
                    for row in rows
                    if isinstance(row, dict)
                    and (row.get("prompt_size"), row.get("response_size"), row.get("context_size"), row.get("concurrency"))
                    == (pp, tg, depth, concurrency)
                    and bool(row.get("is_context_prefill_phase")) == prefill
                ]
                phase = "context prefill" if prefill else "inference"
                if len(matches) != 1:
                    return f"missing or duplicate {phase} measurement for pp={pp}, tg={tg}, depth={depth}, concurrency={concurrency}"
                required = (["pp_throughput"] if pp > 0 or prefill else []) + (["tg_throughput"] if tg > 0 and not prefill else [])
                if not required:
                    return "task contains no requested token measurements"
                for field in required:
                    metric = matches[0].get(field)
                    if not finite(metric.get("mean") if isinstance(metric, dict) else metric):
                        return f"missing or invalid {phase} {field} measurement"
                    # Older aggregate-only reports have no repetition inventory.
                    # When values are present, every requested run must be measured.
                    if isinstance(metric, dict) and "values" in metric:
                        values = metric["values"]
                        if not isinstance(values, list) or not all(finite(value) for value in values):
                            return f"invalid {phase} {field} repetitions"
                        if len(values) < repeats:
                            return f"incomplete {phase} {field}: {len(values)}/{repeats} measured repetitions"
        return None

    def consolidate_per_task_results(self, per_task_jsons: list[dict[str, Any]]) -> dict[str, Any]:
        """Merge per-task llama-benchy JSON dicts into one
        ``{model, max_concurrency, benchmarks: [...]}`` dict.

        ``model`` comes from the first non-empty entry; ``max_concurrency``
        is the running max of every observed ``concurrency`` value across
        every benchmark row.
        """
        model: str = ""
        max_concurrency: int = 0
        all_benchmarks: list[dict[str, Any]] = []
        first_seen = False

        for data in per_task_jsons:
            if not isinstance(data, dict):
                continue
            if not first_seen:
                model = data.get("model", "")
                first_seen = True

            benchmarks = data.get("benchmarks", [])
            if not isinstance(benchmarks, list):
                continue
            for entry in benchmarks:
                if not isinstance(entry, dict):
                    continue
                all_benchmarks.append(entry)
                concurrency = entry.get("concurrency", 0)
                if isinstance(concurrency, (int, float)) and concurrency > max_concurrency:
                    max_concurrency = int(concurrency)

        return {
            "model": model,
            "max_concurrency": max_concurrency,
            "benchmarks": all_benchmarks,
        }

    def task_coverage_key(self, task: BenchTask) -> tuple[Any, Any]:
        """Return ``(depth, concurrency)`` for gap-detection."""
        depth_list = task.run_args.get("depth") or []
        conc_list = task.run_args.get("concurrency") or []
        depth = depth_list[0] if depth_list else None
        concurrency = conc_list[0] if conc_list else None
        return (depth, concurrency)

    def consolidated_coverage_keys(self, consolidated: dict[str, Any]) -> set[tuple[Any, Any]]:
        """Return the set of ``(context_size, concurrency)`` pairs present in results."""
        keys: set[tuple[Any, Any]] = set()
        for entry in consolidated.get("benchmarks") or []:
            if not isinstance(entry, dict):
                continue
            depth = entry.get("context_size")
            concurrency = entry.get("concurrency")
            if depth is not None and concurrency is not None:
                keys.add((depth, concurrency))
        return keys

    def progress_table_spec(self) -> ProgressTableSpec:
        """Return the 6-column ``(depth, conc, pp, tg, ttfr, runs)`` spec."""
        return ProgressTableSpec(
            columns=[
                ProgressColumn(name="depth", justify="right", style="cyan"),
                ProgressColumn(name="conc", justify="right", style="cyan"),
                ProgressColumn(name="pp t/s", justify="right"),
                ProgressColumn(name="tg t/s", justify="right"),
                ProgressColumn(name="ttfr ms", justify="right"),
                ProgressColumn(name="runs", justify="right"),
            ],
            rows_from_consolidated=_build_table_rows,
            row_key=lambda row: (row[0], row[1]),
            format_cell=_format_cell,
        )

    def parse_results(self, stdout: str, stderr: str, result_file: str | None = None) -> dict[str, Any]:
        """Parse llama-benchy JSON output into structured results.

        Reads from the ``--save-result`` file if available (expected to be available)
        """
        json_data: dict[str, Any] = {}

        # Try reading from saved result file first
        json_text = None
        if result_file:
            try:
                from pathlib import Path

                json_text = Path(result_file).read_text(encoding="utf-8")
            except (OSError, FileNotFoundError):
                logger.debug("Could not read result file %s, falling back to stdout", result_file)

        # Parse JSON content
        if json_text is not None and json_text.strip():
            try:
                json_data = json.loads(json_text)
            except (json.JSONDecodeError, ValueError):
                logger.warning("Failed to parse JSON output from llama-benchy")

        # Build CSV from JSON when benchmark data is available
        csv_text = ""
        if json_data.get("benchmarks"):
            csv_text = json_to_csv(json_data)

        return {
            # "rows": rows,
            "json": json_data,
            "csv": csv_text,
            "stdout": stdout,
        }

    #: Metrics whose presence distinguishes a measured row from a placeholder.
    #: llama-benchy always writes a row per test — the request parameters are
    #: echoed even when every request failed — so a row's *existence* says
    #: nothing; only a non-null metric does.
    _MEASURED_KEYS = ("pp_throughput", "tg_throughput", "peak_throughput", "ttfr", "e2e_ttft")

    def measured_nothing(self, parsed: dict[str, Any]) -> bool:
        """True when no benchmark row carries a single non-null metric."""
        rows = (parsed or {}).get("json", {}).get("benchmarks") or []
        if not rows:
            return True
        return not any(isinstance(row, dict) and any(row.get(k) is not None for k in self._MEASURED_KEYS) for row in rows)


# -- CSV headers matching llama-benchy's save_report(format="csv") --
_CSV_HEADERS = [
    "model",
    "test_name",
    "t_s_mean",
    "t_s_std",
    "t_s_req_mean",
    "t_s_req_std",
    "peak_ts_mean",
    "peak_ts_std",
    "peak_ts_req_mean",
    "peak_ts_req_std",
    "ttfr_mean",
    "ttfr_std",
    "est_ppt_mean",
    "est_ppt_std",
    "e2e_ttft_mean",
    "e2e_ttft_std",
]


def json_to_csv(json_data: dict[str, Any]) -> str:
    """Convert llama-benchy JSON results to a CSV string.

    Replicates the exact row-generation and column layout that llama-benchy
    uses when invoked with ``--format csv``.

    Args:
        json_data: Parsed JSON dict from llama-benchy (the top-level object
            containing ``benchmarks``, ``model``, ``max_concurrency``, etc.).

    Returns:
        CSV string with header row and one data row per metric per benchmark run.
    """
    benchmarks = json_data.get("benchmarks", [])
    model_name = json_data.get("model", "Unknown")
    max_concurrency = json_data.get("max_concurrency", 1)

    rows = _generate_csv_rows(benchmarks, model_name, max_concurrency)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_CSV_HEADERS)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _generate_csv_rows(
    benchmarks: list[dict],
    model_name: str,
    max_concurrency: int,
) -> list[dict[str, Any]]:
    """Replicate llama-benchy's ``_generate_rows()`` → CSV row mapping.

    Each BenchmarkRun in the JSON produces up to two display rows:
    one for prompt-processing (PP) metrics and one for token-generation (TG).
    """
    rows: list[dict[str, Any]] = []

    def _mean(metric: dict | None) -> float | None:
        return metric["mean"] if metric else None

    def _std(metric: dict | None) -> float | None:
        return metric["std"] if metric else None

    def _csv_row(
        model: str,
        test_name: str,
        t_s: dict | None,
        t_s_req: dict | None,
        peak_ts: dict | None,
        peak_ts_req: dict | None,
        ttfr: dict | None,
        est_ppt: dict | None,
        e2e_ttft: dict | None,
    ) -> dict[str, Any]:
        return {
            "model": model,
            "test_name": test_name,
            "t_s_mean": _mean(t_s),
            "t_s_std": _std(t_s),
            "t_s_req_mean": _mean(t_s_req),
            "t_s_req_std": _std(t_s_req),
            "peak_ts_mean": _mean(peak_ts),
            "peak_ts_std": _std(peak_ts),
            "peak_ts_req_mean": _mean(peak_ts_req),
            "peak_ts_req_std": _std(peak_ts_req),
            "ttfr_mean": _mean(ttfr),
            "ttfr_std": _std(ttfr),
            "est_ppt_mean": _mean(est_ppt),
            "est_ppt_std": _std(est_ppt),
            "e2e_ttft_mean": _mean(e2e_ttft),
            "e2e_ttft_std": _std(e2e_ttft),
        }

    for run in benchmarks:
        concurrency = run.get("concurrency", 1)
        context_size = run.get("context_size", 0)
        prompt_size = run.get("prompt_size", 0)
        response_size = run.get("response_size", 0)
        is_context_phase = run.get("is_context_prefill_phase", False)

        c_suffix = " (c%d)" % concurrency if max_concurrency > 1 else ""

        pp_tp = run.get("pp_throughput")
        pp_req_tp = run.get("pp_req_throughput")
        tg_tp = run.get("tg_throughput")
        tg_req_tp = run.get("tg_req_throughput")
        peak_tp = run.get("peak_throughput")
        peak_req_tp = run.get("peak_req_throughput")
        ttfr = run.get("ttfr")
        est_ppt = run.get("est_ppt")
        e2e_ttft = run.get("e2e_ttft")

        if is_context_phase:
            # Context prefill — PP row
            if pp_tp:
                rows.append(
                    _csv_row(
                        model_name,
                        "ctx_pp @ d%d%s" % (context_size, c_suffix),
                        t_s=pp_tp,
                        t_s_req=pp_req_tp,
                        peak_ts=None,
                        peak_ts_req=None,
                        ttfr=ttfr,
                        est_ppt=est_ppt,
                        e2e_ttft=e2e_ttft,
                    )
                )
            # Context prefill — TG row
            if tg_tp:
                rows.append(
                    _csv_row(
                        model_name,
                        "ctx_tg @ d%d%s" % (context_size, c_suffix),
                        t_s=tg_tp,
                        t_s_req=tg_req_tp,
                        peak_ts=peak_tp,
                        peak_ts_req=peak_req_tp,
                        ttfr=None,
                        est_ppt=None,
                        e2e_ttft=None,
                    )
                )
        else:
            d_suffix = " @ d%d" % context_size if context_size > 0 else ""

            # Standard — PP row
            if pp_tp:
                rows.append(
                    _csv_row(
                        model_name,
                        "pp%d%s%s" % (prompt_size, d_suffix, c_suffix),
                        t_s=pp_tp,
                        t_s_req=pp_req_tp,
                        peak_ts=None,
                        peak_ts_req=None,
                        ttfr=ttfr,
                        est_ppt=est_ppt,
                        e2e_ttft=e2e_ttft,
                    )
                )
            # Standard — TG row
            if tg_tp:
                rows.append(
                    _csv_row(
                        model_name,
                        "tg%d%s%s" % (response_size, d_suffix, c_suffix),
                        t_s=tg_tp,
                        t_s_req=tg_req_tp,
                        peak_ts=peak_tp,
                        peak_ts_req=peak_req_tp,
                        ttfr=None,
                        est_ppt=None,
                        e2e_ttft=None,
                    )
                )

    return rows
