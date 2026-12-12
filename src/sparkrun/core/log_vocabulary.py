"""Runtime log vocabularies: what a runtime's log lines mean, not how they look.

A runtime describes the shapes in its logs (process tags, request ids, outcome
words) as regex rules tagged with a semantic *role*. A frontend owns the role
-> style mapping and the generic vocabulary every log shares (levels, numbers,
HTTP codes). That split is what lets a runtime plugin and the interactive
monitor plugin release independently: neither names the other's internals.

Everything here is plain data and regex strings: no Rich, Textual or Click, so
a plugin may build a vocabulary inside ``register(v)`` and the console-free
API path stays free of UI imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

__all__ = ["LOG_ROLES", "LOG_VOCABULARY_API_VERSION", "LogRule", "LogVocabulary"]

LOG_VOCABULARY_API_VERSION = 1

#: Semantic roles a rule may assign. A frontend that does not know a role
#: leaves the span unstyled, so this set can grow compatibly.
#:
#: ``process``  process/module/launcher tags (``(EngineCore pid=…)``, ``atlas::serve``)
#: ``id``       request/session/trace identifiers and hashes
#: ``ok``       successful outcomes (``engine ready``, ``finish=stop``)
#: ``warn``     degraded outcomes worth noticing (``finish=length``)
#: ``severe``   failures
#: ``data``     numbers and measured values
#: ``rate``     per-second quantities
#: ``path``     URL paths and file paths
#: ``url``      full URLs
#: ``prefill``  prompt-processing phase words
#: ``decode``   token-generation phase words
#: ``rank``     a rank number; the frontend picks a color per rank
#: ``muted``    expected noise (a normal client cancellation)
LOG_ROLES = ("process", "id", "ok", "warn", "severe", "data", "rate", "path", "url", "prefill", "decode", "rank", "muted")

_MAX_RULES = 64
_MAX_PATTERN = 1024


def _compile(pattern: str, what: str) -> re.Pattern[str]:
    if not isinstance(pattern, str) or not pattern or len(pattern) > _MAX_PATTERN:
        raise ValueError("%s must be a non-empty regex of at most %d characters" % (what, _MAX_PATTERN))
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValueError("%s is not a valid regex: %s" % (what, exc)) from exc


@dataclass(frozen=True)
class LogRule:
    """Assign *role* to every match of *pattern* (or its *group*).

    ``group`` selects a capture group for the span, because Python lookbehinds
    must be fixed-width: "the number after ``n_ctx:``" is written as a group.
    ``whole_line=True`` styles the entire line when the pattern matches
    anywhere in it (a fatal startup line). Use inline flags (``(?i)``) rather
    than compile flags, so the rule stays plain data.
    """

    pattern: str
    role: str
    group: int = 0
    whole_line: bool = False

    def __post_init__(self):
        compiled = _compile(self.pattern, "Log rule pattern")
        if not isinstance(self.role, str) or not re.fullmatch(r"[a-z][a-z_]{0,31}", self.role):
            raise ValueError("Log rule role must be a short lowercase identifier")
        if type(self.group) is not int or not 0 <= self.group <= compiled.groups:
            raise ValueError("Log rule group %r does not exist in %r" % (self.group, self.pattern))
        if type(self.whole_line) is not bool:
            raise TypeError("Log rule whole_line must be a boolean")

    def compiled(self) -> re.Pattern[str]:
        return re.compile(self.pattern)


@dataclass(frozen=True)
class LogVocabulary:
    """One runtime's log shapes.

    ``rules`` claim characters in order, before the frontend's generic
    vocabulary. ``signature`` recognizes the runtime's lines when the workload's
    runtime is not known (content sniffing); without one the vocabulary applies
    only when the runtime is named. ``aliases`` are extra runtime names that
    should resolve to this vocabulary.
    """

    rules: tuple[LogRule, ...] = ()
    signature: str | None = None
    aliases: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.rules, tuple) or len(self.rules) > _MAX_RULES:
            raise ValueError("Log vocabulary rules must be a tuple of at most %d rules" % _MAX_RULES)
        for rule in self.rules:
            if not isinstance(rule, LogRule):
                raise TypeError("Expected LogRule")
        if self.signature is not None:
            _compile(self.signature, "Log vocabulary signature")
        if not isinstance(self.aliases, tuple) or len(self.aliases) > 16:
            raise ValueError("Log vocabulary aliases must be a tuple of at most 16 names")
        for alias in self.aliases:
            if not isinstance(alias, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", alias):
                raise ValueError("Invalid log vocabulary alias: %r" % (alias,))
