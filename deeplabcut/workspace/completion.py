#
# FreeDLC workspace layer
#
"""Shell completion for ``fdlc``: ``fdlc completion zsh|bash|powershell`` print a script.

The engine is cli-lexicon's (``cli_lexicon.completion``, shared with fiber-kit's ``fk``,
neurosuite-3's ``ndm`` and mufasa): the script is generated from the command-line parser,
so it knows every command, alias, option and choice of the FreeDLC that generated it;
generate it again after an update.  This module says what each value completes to and
gives the shell helpers that list the project's videos, models and runs.
Completing runs no Python (starting ``fdlc`` takes too long for a key press): the script
finds the project as ``fdlc`` does -- ``-p/--project`` on the command line, else the
directory holding ``project.toml`` at or above the current one -- and lists from its
folders:

- videos (``fdlc annotate <tab>``, extract, propose, purge): the registered videos and
  those with an annotation folder, each with how many frames are extracted and whether
  labels are saved;
- models (``--model-id``, ``evaluate``, ``compare``): ``models/<id>/model.toml``;
- runs (``--run``, ``--from-run``, ``compare``): ``runs/<id>/``, and ``latest``;
- directories for ``--project`` and project arguments, files elsewhere.

``fdlc completion install`` (:func:`install`) puts the script where the user's shell
looks for it, making the folders, and adds a marked line to the shell's startup file
only when that shell would not find it otherwise:

- zsh (Linux and macOS): ``~/.zfunc/_fdlc``, and ``fpath=(~/.zfunc $fpath)`` in
  ``~/.zshrc`` (``$ZDOTDIR``'s if set) before compinit or oh-my-zsh is loaded;
- bash: ``~/.local/share/bash-completion/completions/fdlc`` (``$XDG_DATA_HOME``'s if
  set), which bash-completion 2 loads by itself; without it (or on macOS, whose
  bash-completion 1 does not look there) a line sourcing the file is added to
  ``~/.bashrc`` (``~/.bash_profile`` on macOS).

- PowerShell (Windows; pwsh on macOS and Linux): ``%LOCALAPPDATA%\\cli-lexicon\\completions\\fdlc.ps1``
  and a line loading it in the PowerShell profile.  PowerShell has no shell code for the
  project's names: its script runs the lookup in Python, with :func:`values` (light: it
  imports nothing of FreeDLC beyond this module) for videos, models and runs.

A startup file is copied to ``<file>.fdlc-backup`` before its first change. Installing
again rewrites the script (after updating FreeDLC) and leaves the startup file alone.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

try:
    from cli_lexicon import completion as lc
except ImportError as err:  # a dependency since the lexicon
    raise ImportError("fdlc completion needs cli-lexicon "
                      "(pip install 'cli-lexicon @ git+https://github.com/Gravios/cli-lexicon.git')") from err

__all__ = ["completion_script", "install", "SHELLS"]

SHELLS = lc.SHELLS

# what a value completes to: the helper functions in the scripts
VIDEOS, MODELS, RUNS, DIRS, FILES, NOTHING = "videos", "models", "runs", "dirs", "files", ""
_FILE_WORDS = ("file", "path", "dir", "out", "output", "bundle", "parquet", "video", "csv", "json", "root")


def _value_kind(dest: str, help_text: str, metavar) -> str:
    dest = (dest or "").lower()
    text = (help_text or "").lower()
    if dest == "project" or dest.endswith("_project"):
        return DIRS
    if dest in ("model_id", "model_ids"):
        return MODELS
    if dest in ("run", "runs", "from_run", "run_id"):
        return RUNS
    if dest in ("video", "videos") and "registered video" in text:
        return VIDEOS
    if dest in ("a", "b") and "model id" in text:
        return MODELS + "+" + RUNS
    if str(metavar or "").upper() in ("DIR", "DIRECTORY"):
        return DIRS
    if any(word in dest for word in _FILE_WORDS) or str(metavar or "").upper() in ("FILE", "PATH"):
        return FILES
    return NOTHING




def _kind_of(prog, dest, help_text, metavar, positional):
    return _value_kind(dest, help_text, metavar)


def _command(parser: argparse.ArgumentParser) -> lc.Command:
    command = lc.describe(parser, ["fdlc"], _kind_of, parser.description or "")

    # an optional project before another argument (`fdlc evaluate [project] model`): inside a
    # project the first word is that other argument, so offer both there
    def fix(c):
        for first, second in zip(c.positionals, c.positionals[1:], strict=False):
            if first.nargs == "?" and first.kind == DIRS and second.kind not in (DIRS, NOTHING):
                first.kind = DIRS + "+" + second.kind
        for _, sub in c.subcommands:
            fix(sub)
    fix(command)
    return command


def _version() -> str:
    try:
        from .util import code_version
        return code_version() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _root(words) -> Path | None:
    """The project the line is about: -p/--project on it, else project.toml at or above here."""
    given = ""
    for i, w in enumerate(words):
        if w in ("-p", "--project") and i + 1 < len(words) - 1:
            given = words[i + 1]
        elif w.startswith("--project="):
            given = w.split("=", 1)[1]
    if given:
        root = Path(os.path.expanduser(given.strip("'\"")))
        root = root.parent if root.is_file() else root
        return root if (root / "project.toml").is_file() else None
    here = Path.cwd()
    for folder in (here, *here.parents):
        if (folder / "project.toml").is_file():
            return folder
    return None


def values(kind: str, cur: str, words, cword, variables=None) -> list[str]:
    """The project's videos, models or runs (PowerShell's completion; bash and zsh use the shell helpers)."""
    root = _root(list(words)[:cword + 1])
    if root is None:
        return []
    if kind == VIDEOS:
        names = {p.stem for p in (root / "sources" / "videos" / "original").glob("*.toml")}
        names |= {p.parent.name for p in (root / "sources" / "videos" / "original").glob("*/video.toml")}
        names |= {p.name for p in (root / "sources" / "annotations").glob("*") if p.is_dir()}
        return sorted(names)
    if kind == MODELS:
        return sorted(p.parent.name for p in (root / "models").glob("*/model.toml"))
    if kind == RUNS:
        return ["latest"] + sorted(p.name for p in (root / "runs").glob("*") if p.is_dir())
    return []


def spec(parser: argparse.ArgumentParser) -> lc.Spec:
    return lc.Spec(tool="fdlc", display="FreeDLC", version=_version(), commands=[_command(parser)],
                   bash_helpers=_BASH_HELPERS, zsh_helpers=_ZSH_HELPERS,
                   values="deeplabcut.workspace.completion:values")


def completion_script(parser: argparse.ArgumentParser, shell: str) -> str:
    """The completion script for ``shell`` ("zsh", "bash" or "powershell") of ``parser`` (fdlc's)."""
    return lc.script(spec(parser), shell)


def detect_shell(environ=None) -> str | None:
    return lc.detect_shell(environ)


def install(parser: argparse.ArgumentParser, shell: str | None = None, *, home=None, environ=None,
            platform: str | None = None, dry_run: bool = False) -> list[str]:
    """Install the completion script for ``shell`` (default: the login shell); what was done, as lines
    (``cli_lexicon.completion.install``: ~/.zfunc/_fdlc with the fpath line before compinit, or
    bash-completion's per-user folder and a sourcing line only where it is needed)."""
    shell = shell or lc.detect_shell(environ, platform)
    text = completion_script(parser, shell) if shell in SHELLS else ""
    return lc.install("fdlc", text, ["fdlc"], shell, home=home, environ=environ, platform=platform,
                      dry_run=dry_run)


# ------------------------------------------------------------------------------- the shell helpers
_ZSH_HELPERS = r'''
# the project: --project on the line, else project.toml at or above the current directory
_fdlc_root() {
  local root="" i
  for (( i = 1; i < $#words; i++ )); do
    case $words[i] in
      --project|-p) root=${words[i+1]} ;;
      --project=*) root=${words[i]#--project=} ;;
    esac
  done
  root=${~root}
  [[ -n $root && -f $root ]] && root=${root:h}
  if [[ -z $root ]]; then
    root=$PWD
    while [[ $root != / && ! -f $root/project.toml ]]; do root=${root:h}; done
  fi
  [[ -f $root/project.toml ]] || return 1
  REPLY=$root
}

_fdlc_zkind_videos() {
  local REPLY root id note
  _fdlc_root || return 1
  root=$REPLY
  local -a ids frames described
  ids=( $root/sources/videos/original/*.toml(N:t:r) $root/sources/videos/original/*/video.toml(N:h:t)
        $root/sources/annotations/*(N/:t) )
  for id in ${(u)ids}; do
    frames=( $root/sources/annotations/$id/frames/original/*.(png|jpg|jpeg|PNG|JPG)(N) )
    if (( $#frames )); then note="$#frames frames extracted"; else note="no frames extracted yet"; fi
    [[ -f $root/sources/annotations/$id/labels.parquet ]] && note+=", labels saved"
    described+=( "${id//:/\\:}:$note" )
  done
  _describe -t videos 'video' described
}

_fdlc_zkind_models() {
  local REPLY
  _fdlc_root || return 1
  local -a ids
  ids=( $REPLY/models/*/model.toml(N:h:t) )
  _describe -t models 'model' ids
}

_fdlc_zkind_runs() {
  local REPLY
  _fdlc_root || return 1
  local -a ids
  ids=( 'latest:the newest run' $REPLY/runs/*(N/:t) )
  _describe -t runs 'run' ids
}

'''

_BASH_HELPERS = r'''
_fdlc_root() {
  local root="" i
  for (( i = 1; i < ${#COMP_WORDS[@]}; i++ )); do
    case ${COMP_WORDS[i]} in
      --project|-p) root=${COMP_WORDS[i+1]} ;;
      --project=*) root=${COMP_WORDS[i]#--project=} ;;
    esac
  done
  root=${root/#\~/$HOME}
  [[ -n $root && -f $root ]] && root=$(dirname "$root")
  if [[ -z $root ]]; then
    root=$PWD
    while [[ $root != / && ! -f $root/project.toml ]]; do root=$(dirname "$root"); done
  fi
  [[ -f $root/project.toml ]] && printf '%s' "$root"
}

_fdlc_values() {  # the names to offer for a kind of value (cli-lexicon's engine calls it)
  local root f
  root=$(_fdlc_root) || return
  [[ -n $root ]] || return
  shopt -s nullglob
  case $1 in
    videos)
      for f in "$root"/sources/videos/original/*.toml "$root"/sources/videos/original/*/video.toml \
               "$root"/sources/annotations/*/; do
        f=${f%/}; f=${f%/video.toml}; f=${f##*/}; printf '%s\n' "${f%.toml}"
      done | sort -u ;;
    models) for f in "$root"/models/*/model.toml; do f=${f%/model.toml}; printf '%s\n' "${f##*/}"; done ;;
    runs) printf 'latest\n'; for f in "$root"/runs/*/; do f=${f%/}; printf '%s\n' "${f##*/}"; done ;;
  esac
  shopt -u nullglob
}

'''
