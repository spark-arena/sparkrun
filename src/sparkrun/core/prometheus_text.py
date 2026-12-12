"""Parse the Prometheus text exposition format into plain rows.

Runtime metrics decoders receive a :class:`PrometheusPayload` when their spec
declares ``format="prometheus"``. Parsing happens on the control machine, so
the host-side reader stays format-agnostic: it fetches bytes, enforces the
size and time bounds, and returns text.

Only what inference engines emit is supported: ``# HELP`` / ``# TYPE``
comments, label sets with escapes, optional timestamps (ignored), and
histogram/summary component series (``_bucket``, ``_sum``, ``_count``),
which are returned as ordinary rows. Non-finite values (``NaN``, ``+Inf``)
are dropped, because :class:`~sparkrun.core.runtime_metrics.RuntimeMetric`
only carries finite numbers; a histogram's ``le="+Inf"`` *label* is kept.
OpenMetrics exemplars and ``# EOF`` are tolerated and ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

__all__ = ["PromSample", "PrometheusPayload", "parse_prometheus_text"]

_NAME_RE = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
_LABEL_NAME_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_MAX_LINES = 200_000


@dataclass(frozen=True)
class PromSample:
    """One exposition line: series name, sorted label pairs, finite value."""

    name: str
    labels: tuple[tuple[str, str], ...]
    value: float

    def label(self, key: str) -> str | None:
        for name, value in self.labels:
            if name == key:
                return value
        return None


@dataclass(frozen=True)
class PrometheusPayload:
    """Parsed exposition, indexed by series name."""

    samples: tuple[PromSample, ...]
    types: tuple[tuple[str, str], ...] = ()

    def series(self, name: str) -> tuple[PromSample, ...]:
        """Every row named exactly *name* (all label sets)."""
        return tuple(sample for sample in self.samples if sample.name == name)

    def first(self, *names: str) -> PromSample | None:
        """The first row of the first name present, or None.

        Engines rename series between versions; callers list the spellings
        they accept, newest first.
        """
        for name in names:
            for sample in self.samples:
                if sample.name == name:
                    return sample
        return None

    def total(self, *names: str) -> float | None:
        """Sum of every row of the first name present, or None if none is.

        Engines label one logical series by model name or engine index; a
        single-model server has one row, so this is that row's value.
        Histogram ``_bucket`` rows must not be passed here.
        """
        for name in names:
            rows = self.series(name)
            if rows:
                return sum(row.value for row in rows)
        return None

    def type_of(self, name: str) -> str | None:
        for series, kind in self.types:
            if series == name:
                return kind
        return None


def _parse_labels(text: str, start: int) -> tuple[tuple[tuple[str, str], ...], int]:
    """Parse ``{a="b",c="d"}`` starting at the ``{``; return labels and the index after ``}``."""
    labels: list[tuple[str, str]] = []
    i = start + 1
    end = len(text)
    while True:
        while i < end and text[i] in " \t,":
            i += 1
        if i >= end:
            raise ValueError("Unterminated label set")
        if text[i] == "}":
            return tuple(sorted(labels)), i + 1
        match = _LABEL_NAME_RE.match(text, i)
        if match is None:
            raise ValueError("Invalid label name")
        name = match.group(0)
        i = match.end()
        while i < end and text[i] in " \t":
            i += 1
        if i >= end or text[i] != "=":
            raise ValueError("Expected '=' after label name")
        i += 1
        while i < end and text[i] in " \t":
            i += 1
        if i >= end or text[i] != '"':
            raise ValueError("Label value must be quoted")
        i += 1
        chars: list[str] = []
        while True:
            if i >= end:
                raise ValueError("Unterminated label value")
            ch = text[i]
            if ch == "\\":
                if i + 1 >= end:
                    raise ValueError("Dangling escape in label value")
                nxt = text[i + 1]
                chars.append("\n" if nxt == "n" else nxt)
                i += 2
                continue
            if ch == '"':
                i += 1
                break
            chars.append(ch)
            i += 1
        labels.append((name, "".join(chars)))


def _parse_value(token: str) -> float:
    lowered = token.lower()
    if lowered in {"nan", "+inf", "inf", "-inf"}:
        return math.nan
    return float(token)


def parse_prometheus_text(text: str) -> PrometheusPayload:
    """Parse exposition *text*; malformed lines raise ``ValueError``.

    A malformed line fails the whole reading (the target reports ``invalid``)
    rather than being skipped, because a partially parsed exposition would
    present missing series as absent and the frontend would chart a gap that
    is really a parser bug.
    """
    if not isinstance(text, str):
        raise TypeError("Prometheus payload must be text")
    samples: list[PromSample] = []
    types: dict[str, str] = {}
    for count, raw in enumerate(text.splitlines()):
        if count >= _MAX_LINES:
            raise ValueError("Prometheus payload has too many lines")
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line.split(None, 3)
            if len(parts) >= 4 and parts[1] == "TYPE":
                types[parts[2]] = parts[3].strip()
            continue
        match = _NAME_RE.match(line)
        if match is None:
            raise ValueError("Invalid series name")
        name = match.group(0)
        i = match.end()
        labels: tuple[tuple[str, str], ...] = ()
        if i < len(line) and line[i] == "{":
            labels, i = _parse_labels(line, i)
        rest = line[i:].split("#", 1)[0].split()
        if not rest:
            raise ValueError("Missing sample value")
        value = _parse_value(rest[0])
        if math.isfinite(value):
            samples.append(PromSample(name, labels, value))
    return PrometheusPayload(tuple(samples), tuple(sorted(types.items())))
