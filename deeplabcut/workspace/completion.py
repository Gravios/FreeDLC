#
# FreeDLC workspace layer
#
"""Shell completion for ``fdlc``: ``fdlc completion zsh`` / ``fdlc completion bash`` print a script.

The script is generated from the command-line parser, so it knows every command, alias,
option and choice of the FreeDLC that generated it; generate it again after an update.
Completing runs no Python (starting ``fdlc`` takes too long for a key press): the script
finds the project as ``fdlc`` does -- ``--project`` on the command line, else the
directory holding ``project.toml`` at or above the current one -- and lists from its
folders:

- videos (``fdlc annotate <tab>``, extract, propose, purge): the registered videos and
  those with an annotation folder, each with how many frames are extracted and whether
  labels are saved;
- models (``--model-id``, ``evaluate``, ``compare``): ``models/<id>/model.toml``;
- runs (``--run``, ``--from-run``, ``compare``): ``runs/<id>/``, and ``latest``;
- directories for ``--project`` and project arguments, files elsewhere.

Install for zsh (once; it is read when a shell starts)::

    mkdir -p ~/.zfunc && fdlc completion zsh > ~/.zfunc/_fdlc
    # in ~/.zshrc, before compinit:  fpath=(~/.zfunc $fpath)

and for bash::

    fdlc completion bash > ~/.local/share/bash-completion/completions/fdlc
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field

__all__ = ["completion_script", "SHELLS"]

SHELLS = ("zsh", "bash")

# what a value completes to: the helper functions in the scripts
VIDEOS, MODELS, RUNS, DIRS, FILES, NOTHING = "videos", "models", "runs", "dirs", "files", ""
_FILE_WORDS = ("file", "path", "dir", "out", "output", "bundle", "parquet", "video", "csv", "json", "root")


@dataclass
class _Option:
    flags: list[str]
    help: str
    takes_value: bool
    repeat: bool
    choices: list[str] | None
    kind: str


@dataclass
class _Positional:
    name: str
    help: str
    nargs: object
    choices: list[str] | None
    kind: str


@dataclass
class _Command:
    path: list[str]  # ["fdlc"], ["fdlc", "import"], ...
    help: str = ""
    options: list[_Option] = field(default_factory=list)
    positionals: list[_Positional] = field(default_factory=list)
    subcommands: list[tuple[list[str], _Command]] = field(default_factory=list)  # (names, command)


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


def _describe(parser: argparse.ArgumentParser, path: list[str], help_text: str = "") -> _Command:
    command = _Command(path=path, help=help_text)
    for action in parser._actions:  # argparse keeps no public list of its arguments
        if isinstance(action, argparse._HelpAction):
            command.options.append(_Option(list(action.option_strings), "show the help", False, False, None, ""))
            continue
        if isinstance(action, argparse._SubParsersAction):
            helps = {choice.dest: choice.help or "" for choice in action._choices_actions}
            seen: dict[int, list[str]] = {}
            for name, sub in action.choices.items():
                seen.setdefault(id(sub), []).append(name)
            for names in seen.values():
                sub = action.choices[names[0]]
                command.subcommands.append((names, _describe(sub, path + [names[0]], helps.get(names[0], ""))))
            continue
        choices = [str(c) for c in action.choices] if action.choices else None
        kind = _value_kind(action.dest, action.help or "", action.metavar)
        if action.option_strings:
            takes_value = action.nargs != 0 and not isinstance(
                action, (argparse._StoreConstAction, argparse._CountAction, argparse.BooleanOptionalAction)
            )
            flags = list(action.option_strings)
            command.options.append(
                _Option(flags, action.help or "", takes_value, isinstance(action, argparse._AppendAction), choices,
                        kind)
            )
        else:
            name = action.metavar if isinstance(action.metavar, str) else action.dest
            command.positionals.append(_Positional(name, action.help or "", action.nargs, choices, kind))
    # an optional project before another argument (`fdlc evaluate [project] model`): inside a
    # project the first word is that other argument, so offer both there
    for first, second in zip(command.positionals, command.positionals[1:]):
        if first.nargs == "?" and first.kind == DIRS and second.kind not in (DIRS, NOTHING):
            first.kind = DIRS + "+" + second.kind
    return command


def _short(text: str, limit: int = 70) -> str:
    text = " ".join((text or "").replace("%(default)s", "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ------------------------------------------------------------------------------------------- zsh
_ZSH_HELPERS = r'''
# the project: --project on the line, else project.toml at or above the current directory
_fdlc_root() {
  local root="" i
  for (( i = 1; i < $#words; i++ )); do
    case $words[i] in
      --project) root=${words[i+1]} ;;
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

_fdlc_videos() {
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

_fdlc_models() {
  local REPLY
  _fdlc_root || return 1
  local -a ids
  ids=( $REPLY/models/*/model.toml(N:h:t) )
  _describe -t models 'model' ids
}

# several kinds at one place (`fdlc evaluate [project] model`): _fdlc_any dirs models
_fdlc_any() {
  local -a alts
  local kind
  for kind; do
    case $kind in
      dirs) alts+=( 'directories:directory:_files -/' ) ;;
      files) alts+=( 'files:file:_files' ) ;;
      videos) alts+=( 'videos:video:_fdlc_videos' ) ;;
      models) alts+=( 'models:model:_fdlc_models' ) ;;
      runs) alts+=( 'runs:run:_fdlc_runs' ) ;;
    esac
  done
  _alternative $alts
}

_fdlc_runs() {
  local REPLY
  _fdlc_root || return 1
  local -a ids
  ids=( 'latest:the newest run' $REPLY/runs/*(N/:t) )
  _describe -t runs 'run' ids
}

'''

_ZSH_ACTIONS = {VIDEOS: "_fdlc_videos", MODELS: "_fdlc_models", RUNS: "_fdlc_runs", DIRS: "_files -/",
                FILES: "_files", NOTHING: " "}


def _zsh_text(text: str) -> str:
    """``text`` inside a single-quoted ``_arguments`` spec description."""
    return re.sub(r"[\[\]:']", "", _short(text)).replace("\\", "")


_ZSH_TAGS = (VIDEOS, MODELS, RUNS, DIRS, FILES)


def _zsh_action(kind: str, choices: list[str] | None) -> str:
    if choices:
        return "(" + " ".join(c.replace(" ", r"\ ") for c in choices) + ")"
    if kind in _ZSH_ACTIONS:
        return _ZSH_ACTIONS[kind]
    return "_fdlc_any " + " ".join(part for part in kind.split("+") if part in _ZSH_TAGS)


def _zsh_name(command: _Command) -> str:
    """``_fdlc`` for fdlc itself, ``_fdlc_cmd_<path>`` for its commands (apart from the value helpers)."""
    if len(command.path) == 1:
        return "_fdlc"
    return "_fdlc_cmd_" + "_".join(re.sub(r"\W", "_", part) for part in command.path[1:])


def _zsh_function(command: _Command) -> list[str]:
    name = _zsh_name(command)
    specs = []
    for opt in command.options:
        value = f":{opt.flags[-1].lstrip('-')}:{_zsh_action(opt.kind, opt.choices)}" if opt.takes_value else ""
        text = f"[{_zsh_text(opt.help)}]"
        if len(opt.flags) == 1:
            prefix = "*" if opt.repeat else ""
            specs.append(f"'{prefix}{opt.flags[0]}{text}{value}'")
        else:
            group = "(" + " ".join(opt.flags) + ")"
            prefix = "*" if opt.repeat else ""
            specs.append(f"'{prefix if prefix else group}'{{{','.join(opt.flags)}}}'{text}{value}'")
    lines = [f"{name}() {{"]
    if command.subcommands:
        lines += ['  local curcontext="$curcontext" state line ret=1', "  typeset -A opt_args"]
        lines.append("  _arguments -C " + " ".join(specs + ["'1: :->command'", "'*:: :->args'"]) + " && ret=0")
        lines.append("  case $state in")
        lines.append("    command)")
        described = []
        for names, sub in command.subcommands:
            for alias in names:
                described.append(f"'{alias}:{_zsh_text(sub.help)}'")
        lines.append("      local -a commands; commands=(" + " ".join(described) + ")")
        lines.append(f"      _describe -t commands '{' '.join(command.path)} command' commands && ret=0 ;;")
        lines.append("    args)")
        lines.append("      case $line[1] in")
        for names, sub in command.subcommands:
            lines.append(f"        {'|'.join(names)}) {_zsh_name(sub)} && ret=0 ;;")
        lines.append("      esac ;;")
        lines.append("  esac")
        lines.append("  return ret")
    else:
        for pos in command.positionals:
            action = _zsh_action(pos.kind, pos.choices)
            text = _zsh_text(pos.help) or pos.name
            if pos.nargs in ("+", "*", argparse.REMAINDER):
                specs.append(f"'*:{text}:{action}'")
            elif pos.nargs == "?":
                specs.append(f"'::{text}:{action}'")
            else:
                specs.append(f"':{text}:{action}'")
        lines.append("  _arguments -s -S " + " ".join(specs))
    lines.append("}")
    out = ["\n".join(lines)]
    for _names, sub in command.subcommands:
        out += _zsh_function(sub)
    return out


def _zsh(command: _Command) -> str:
    body = "\n\n".join(_zsh_function(command))
    return (
        "#compdef fdlc\n"
        "# zsh completion for fdlc, made by `fdlc completion zsh`; make it again after updating FreeDLC\n"
        + _ZSH_HELPERS + "\n" + body + '\n\nif [[ $zsh_eval_context[-1] == loadautofunc ]]; then\n'
        '  _fdlc "$@"\nelse\n  compdef _fdlc fdlc\nfi\n'
    )


# ------------------------------------------------------------------------------------------- bash
_BASH_HELPERS = r'''
_fdlc_root() {
  local root="" i
  for (( i = 1; i < ${#COMP_WORDS[@]}; i++ )); do
    case ${COMP_WORDS[i]} in
      --project) root=${COMP_WORDS[i+1]} ;;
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

_fdlc_words() {  # the names to offer for a kind of value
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

_fdlc_complete_kind() {  # $1: kind, or kinds joined by +; $2: the word being completed
  local part
  COMPREPLY=()
  for part in ${1//+/ }; do
    case $part in
      dirs) COMPREPLY+=( $(compgen -d -- "$2") ) ;;
      files) COMPREPLY+=( $(compgen -f -- "$2") ) ;;
      videos|models|runs) COMPREPLY+=( $(compgen -W "$(_fdlc_words "$part")" -- "$2") ) ;;
    esac
  done
}
'''


def _bash_entries(command: _Command, out: list[str]) -> None:
    """``case`` entries keyed by the command path (``import labels``)."""
    key = " ".join(command.path[1:])
    options = " ".join(flag for opt in command.options for flag in opt.flags)
    value_kinds = []
    for opt in command.options:
        if not opt.takes_value:
            continue
        kind = "choices:" + ",".join(opt.choices) if opt.choices else (opt.kind or "none")
        for flag in opt.flags:
            value_kinds.append(f"{flag}) kind='{kind}' ;;")
    kinds = [("choices:" + ",".join(p.choices)) if p.choices else (p.kind or "none") for p in command.positionals]
    repeats = 1 if command.positionals and command.positionals[-1].nargs in ("+", "*") else 0
    takes = " ".join(flag for opt in command.options if opt.takes_value for flag in opt.flags)
    subs = " ".join(alias for names, _sub in command.subcommands for alias in names)
    out.append(f"    '{key}')")
    out.append(f"      opts='{options}'; subs='{subs}'; pos=({' '.join(kinds)}); repeats={repeats}; vals='{takes}'")
    if value_kinds:
        out.append('      case $prev in ' + " ".join(value_kinds) + " esac ;;")
    else:
        out.append("      ;;")
    for _names, sub in command.subcommands:
        _bash_entries(sub, out)


def _bash(command: _Command) -> str:
    aliases = {}
    for names, sub in command.subcommands:
        for alias in names:
            aliases[alias] = sub.path[1]
    entries: list[str] = []
    _bash_entries(command, entries)
    alias_cases = " ".join(f"{a}) w={c} ;;" for a, c in aliases.items() if a != c)
    return (
        "# bash completion for fdlc, made by `fdlc completion bash`; make it again after updating FreeDLC\n"
        + _BASH_HELPERS
        + r'''
_fdlc() {
  local cur=${COMP_WORDS[COMP_CWORD]} prev=${COMP_WORDS[COMP_CWORD-1]}
  local path="" w i opts subs kind="" repeats=0 vals=""
  local -a pos=()
  # the command path: the words naming commands, before the word being completed
  for (( i = 1; i < COMP_CWORD; i++ )); do
    w=${COMP_WORDS[i]}
    [[ $w == -* ]] && continue
    case $w in ''' + (alias_cases or ":") + r''' esac
    _fdlc_lookup "${path:+$path }$w" && path="${path:+$path }$w"
  done
  kind=""
  _fdlc_lookup "$path"
  if [[ -n $kind ]]; then
    case $kind in
      choices:*) COMPREPLY=( $(compgen -W "$(tr , ' ' <<<"${kind#choices:}")" -- "$cur") ) ;;
      none) COMPREPLY=() ;;
      *) _fdlc_complete_kind "$kind" "$cur" ;;
    esac
    return
  fi
  if [[ $cur == -* ]]; then COMPREPLY=( $(compgen -W "$opts" -- "$cur") ); return; fi
  if [[ -n $subs ]]; then COMPREPLY=( $(compgen -W "$subs" -- "$cur") ); return; fi
  # which positional argument: the plain words after the command path, option values left out
  local npath n=0 seen=0
  npath=$(wc -w <<<"$path")
  for (( i = 1; i < COMP_CWORD; i++ )); do
    w=${COMP_WORDS[i]}
    [[ $w == -* || " $vals " == *" ${COMP_WORDS[i-1]} "* ]] && continue
    if (( seen < npath )); then seen=$((seen + 1)); continue; fi
    n=$((n + 1))
  done
  if (( n >= ${#pos[@]} )); then
    (( repeats && ${#pos[@]} )) && n=$(( ${#pos[@]} - 1 )) || { COMPREPLY=( $(compgen -W "$opts" -- "$cur") ); return; }
  fi
  pos=${pos[n]}
  case $pos in
    choices:*) COMPREPLY=( $(compgen -W "$(tr , ' ' <<<"${pos#choices:}")" -- "$cur") ) ;;
    none|'') COMPREPLY=( $(compgen -W "$opts" -- "$cur") ) ;;
    *) _fdlc_complete_kind "$pos" "$cur" ;;
  esac
}

_fdlc_lookup() {  # sets opts, subs, pos and (for the option before the cursor) kind; false if no such command
  case $1 in
''' + "\n".join(entries) + r'''
    *) return 1 ;;
  esac
}

complete -o default -F _fdlc fdlc
'''
    )


def completion_script(parser: argparse.ArgumentParser, shell: str) -> str:
    """The completion script for ``shell`` ("zsh" or "bash") of ``parser`` (fdlc's)."""
    command = _describe(parser, ["fdlc"], parser.description or "")
    if shell == "zsh":
        return _zsh(command)
    if shell == "bash":
        return _bash(command)
    raise ValueError(f"no completion for {shell!r}: use one of {', '.join(SHELLS)}")
