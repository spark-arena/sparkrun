"""Pick a tokenizer the benchmark client can load without running repo code.

llama-benchy tokenizes prompts locally.  It loads a root ``tokenizer.json``
directly, else tries ``AutoTokenizer`` with ``trust_remote_code=False``, else
falls back to gpt2.  A checkpoint whose root tokenizer is custom code (Qwen4's
``Qwen4Tokenizer``) therefore gets gpt2: offline that fails late, and online
every prompt and generation length is counted in the wrong tokens (#352).
Such checkpoints often ship a standard ``tokenizer.json`` in a subfolder
(Qwen4: ``tokenizer-compat/``) for exactly these tools.

The choice is recorded as a portable ``hf://<repo>[@<revision>]/<path>``
reference, never a local path: the benchmark arguments are part of the run's
identity and of the published metadata, where a cache path would put a
username into a public artifact.  :func:`materialize` turns it into the cached
file only when the command line is built.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

HF_URI_PREFIX = "hf://"
TOKENIZER_FILE = "tokenizer.json"
TOKENIZER_CONFIG = "tokenizer_config.json"


@dataclass(frozen=True)
class TokenizerChoice:
    """What to pass as ``tokenizer`` (``None``: leave the client's default) and what to say."""

    argument: str | None = None
    warning: str | None = None


def format_hf_uri(repo: str, path: str, revision: str | None = None) -> str:
    return "%s%s%s/%s" % (HF_URI_PREFIX, repo, "@" + revision if revision else "", path)


def parse_hf_uri(value: str) -> tuple[str, str, str | None] | None:
    """``hf://org/name[@rev]/path`` → ``(repo, path, revision)``; ``None`` if not one."""
    if not isinstance(value, str) or not value.startswith(HF_URI_PREFIX):
        return None
    parts = value[len(HF_URI_PREFIX) :].split("/")
    if len(parts) < 3 or not all(parts):
        return None
    name, _, revision = parts[1].partition("@")
    return "%s/%s" % (parts[0], name), "/".join(parts[2:]), revision or None


def materialize(value: str, *, offline: bool = False) -> str | None:
    """Local file for an ``hf://`` tokenizer reference: the cache, else (online) a download."""
    parsed = parse_hf_uri(value)
    if parsed is None:
        return None
    repo, path, revision = parsed
    from sparkrun.models.vram import cached_hub_file

    cached = cached_hub_file(repo, path, revision=revision)
    if cached or offline:
        return cached
    from sparkrun.models.hub import hub_metadata_call

    def download():
        from huggingface_hub import hf_hub_download

        try:
            return hf_hub_download(repo, path, revision=revision)
        except Exception as exc:  # gated, private, missing, unreachable: the choice degrades, never the run
            logger.debug("Could not fetch %s from %s: %s", path, repo, exc)
            return None

    return hub_metadata_call("tokenizer file %s" % path, repo, revision, download)


def choose_tokenizer(model: str, revision: str | None = None, *, offline: bool = False) -> TokenizerChoice:
    """Decide the benchmark tokenizer for *model* when nobody named one.

    Never raises and never blocks: what cannot be determined leaves the
    client's own behavior in place.
    """
    files = _repo_files(model, revision, offline=offline)
    if files is None or TOKENIZER_FILE in files:
        return TokenizerChoice()
    if not _root_needs_remote_code(model, revision, files, offline=offline):
        return TokenizerChoice()

    nested = sorted(f for f in files if f.endswith("/" + TOKENIZER_FILE))
    if len(nested) == 1:
        reference = format_hf_uri(model, nested[0], revision)
        if materialize(reference, offline=offline):
            logger.info("Benchmark tokenizer: %s (the root tokenizer needs the repo's own code)", nested[0])
            return TokenizerChoice(argument=reference)
        return TokenizerChoice(
            warning="The benchmark needs %s from %s, which is not in this machine's Hugging Face cache%s; token "
            "counts will be approximated with another tokenizer. Fetch it with `hf download %s %s`, or set "
            "-b tokenizer=<path>." % (nested[0], model, " and cannot be fetched offline" if offline else "", model, nested[0])
        )
    return TokenizerChoice(
        warning="%s has no tokenizer the benchmark can load without running the repo's own code, so token "
        "counts will be approximated with another tokenizer (llama-benchy uses gpt2). Set -b tokenizer=<path to a "
        "tokenizer.json, or hf://<repo>/<path>/tokenizer.json> for exact counts." % model
    )


def _repo_files(model: str, revision: str | None, *, offline: bool) -> set[str] | None:
    """Files in the repo: the local snapshot when present, else the Hub listing."""
    from sparkrun.models.vram import cached_hub_file

    for anchor in ("config.json", TOKENIZER_CONFIG):
        cached = cached_hub_file(model, anchor, revision=revision)
        if cached:
            snapshot = Path(cached).parent
            return {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    if offline:
        return None
    from sparkrun.models.hub import hub_metadata_call

    def listing():
        from huggingface_hub import list_repo_files

        try:
            return set(list_repo_files(model, revision=revision))
        except Exception as exc:  # gated, private, missing, unreachable: decide nothing
            logger.debug("Could not list the files of %s: %s", model, exc)
            return None

    return hub_metadata_call("repo files", model, revision, listing)


def _root_needs_remote_code(model: str, revision: str | None, files: set[str], *, offline: bool) -> bool:
    """True when the root tokenizer cannot load without the repo's code (or there is none).

    A root ``tokenizer.model`` or plain ``tokenizer_config.json`` loads through
    ``AutoTokenizer`` without remote code, so nothing is chosen or reported for
    it: a false warning on a working checkpoint is how a warning gets ignored.
    """
    if TOKENIZER_CONFIG not in files:
        return not any(name in files for name in ("tokenizer.model", "vocab.json", "vocab.txt"))
    path = materialize(format_hf_uri(model, TOKENIZER_CONFIG, revision), offline=offline)
    if not path:
        return False
    try:
        config = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        logger.debug("Could not read %s for %s: %s", TOKENIZER_CONFIG, model, exc)
        return False
    auto_map = config.get("auto_map") if isinstance(config, dict) else None
    return isinstance(auto_map, dict) and "AutoTokenizer" in auto_map


__all__ = ["HF_URI_PREFIX", "TokenizerChoice", "choose_tokenizer", "format_hf_uri", "materialize", "parse_hf_uri"]
