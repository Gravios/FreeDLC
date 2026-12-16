#
# FreeDLC workspace layer -- shell completion tests
#
"""Tests for ``fdlc completion``. No torch; the bash checks need bash, the zsh check zsh (skipped without).

Standalone: ``python tests/workspace/test_completion.py`` -> ``completion: N/N checks passed``.
"""
from __future__ import annotations

import contextlib
import io
import shutil
import subprocess
import tempfile
from pathlib import Path

from deeplabcut.workspace import cli
from deeplabcut.workspace.completion import completion_script


def _script(shell: str) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli.main(["completion", shell]) == 0
    return buf.getvalue()


def _project(root: Path) -> Path:
    """A project folder as the completion scripts read it: two registered videos, one more with frames, a model."""
    (root / "project.toml").parent.mkdir(parents=True, exist_ok=True)
    (root / "project.toml").write_text('task = "t"\n')
    originals = root / "sources" / "videos" / "original"
    originals.mkdir(parents=True)
    (originals / "clip-01.toml").write_text('video_id = "clip-01"\n')
    (originals / "clip-02.toml").write_text('video_id = "clip-02"\n')
    frames = root / "sources" / "annotations" / "clip-01" / "frames" / "original"
    frames.mkdir(parents=True)
    for i in range(3):
        (frames / f"img{i:04d}.png").write_bytes(b"")
    (root / "sources" / "annotations" / "extra" / "frames" / "original").mkdir(parents=True)
    (root / "models" / "m-2026").mkdir(parents=True)
    (root / "models" / "m-2026" / "model.toml").write_text("")
    (root / "runs" / "r1").mkdir(parents=True)
    return root


def _bash_complete(script: str, cwd: Path, words: list[str]) -> list[str]:
    """What bash offers for the last of ``words`` (the word being completed), in ``cwd``."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fdlc.bash"
        path.write_text(script)
        quoted = " ".join("'" + w.replace("'", "'\\''") + "'" for w in words)
        probe = (
            f'source "{path}"; COMP_WORDS=({quoted}); COMP_CWORD=$(( ${{#COMP_WORDS[@]}} - 1 )); '
            'COMPREPLY=(); _fdlc; printf "%s\\n" "${COMPREPLY[@]}"'
        )
        out = subprocess.run(["bash", "-c", probe], cwd=cwd, capture_output=True, text=True, check=True).stdout
    return sorted(line for line in out.splitlines() if line)


def test_both_scripts_name_every_command_and_alias():
    parser = cli.build_parser()
    names = []
    for action in parser._actions:
        if action.__class__.__name__ == "_SubParsersAction":
            names = list(action.choices)
    assert "annotate" in names and "extract-frames" in names and "completion" in names
    for shell in ("zsh", "bash"):
        script = completion_script(parser, shell)
        for name in names:
            assert name in script, (shell, name)


def test_the_cli_prints_the_scripts_and_refuses_other_shells():
    assert _script("zsh").startswith("#compdef fdlc")
    assert "complete -o default -F _fdlc fdlc" in _script("bash")
    try:
        completion_script(cli.build_parser(), "fish")
    except ValueError as err:
        assert "fish" in str(err)
    else:
        raise AssertionError("fish was accepted")


def test_bash_script_parses():
    if shutil.which("bash") is None:
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fdlc.bash"
        path.write_text(_script("bash"))
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_zsh_script_parses():
    if shutil.which("zsh") is None:
        return  # no zsh here
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "_fdlc"
        path.write_text(_script("zsh"))
        subprocess.run(["zsh", "-n", str(path)], check=True)


def test_bash_completes_commands_videos_models_and_choices():
    if shutil.which("bash") is None:
        return
    script = _script("bash")
    with tempfile.TemporaryDirectory() as tmp:
        root = _project(Path(tmp) / "proj")
        inside = root / "sources"  # the project is found looking upwards
        assert _bash_complete(script, inside, ["fdlc", "ann"]) == ["annotate"]
        assert _bash_complete(script, inside, ["fdlc", "annotate", ""]) == ["clip-01", "clip-02", "extra"]
        assert _bash_complete(script, inside, ["fdlc", "extract-frames", "clip"]) == ["clip-01", "clip-02"]
        assert _bash_complete(script, inside, ["fdlc", "annotate", "--mode", ""]) == ["kmeans", "uniform"]
        assert _bash_complete(script, inside, ["fdlc", "import", ""]) == ["labels", "run"]
        assert _bash_complete(script, inside, ["fdlc", "evaluate", str(root), ""]) == ["m-2026"]
        assert "m-2026" in _bash_complete(script, root, ["fdlc", "evaluate", ""])  # the project left out
        assert "latest" in _bash_complete(script, inside, ["fdlc", "compare", ""])
        elsewhere = Path(tmp)
        assert _bash_complete(script, elsewhere, ["fdlc", "annotate", ""]) == []  # no project here
        assert _bash_complete(script, elsewhere, ["fdlc", "annotate", "--project", str(root), ""]) == [
            "clip-01", "clip-02", "extra"]


def _run_smoke() -> int:
    checks = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for chk in checks:
        chk()
    print(f"completion: {len(checks)}/{len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_smoke())
