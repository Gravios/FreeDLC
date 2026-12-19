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
            'COMPREPLY=(); _fdlc_complete; printf "%s\\n" "${COMPREPLY[@]}"'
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
    for shell in ("zsh", "bash", "powershell"):
        script = completion_script(parser, shell)
        for name in names:
            assert name in script, (shell, name)


def test_the_cli_prints_the_scripts_and_refuses_other_shells():
    assert _script("zsh").startswith("#compdef fdlc")
    assert "-F _fdlc_complete fdlc" in _script("bash")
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


def _install(home: Path, shell, *, environ=None, platform="linux", dry_run=False):
    from deeplabcut.workspace.completion import install

    env = {"SHELL": f"/bin/{shell}"} if environ is None else environ
    return install(cli.build_parser(), None, home=home, environ=env, platform=platform, dry_run=dry_run)


def test_install_zsh_puts_fpath_before_oh_my_zsh_once():
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        rc = home / ".zshrc"
        rc.write_text('export ZSH="$HOME/.oh-my-zsh"\nplugins=(git)\nsource $ZSH/oh-my-zsh.sh\nalias ll="ls -l"\n')
        before = rc.read_text()
        _install(home, "zsh")
        assert (home / ".zfunc" / "_fdlc").read_text().startswith("#compdef fdlc")
        text = rc.read_text()
        assert text.index("fpath=(~/.zfunc $fpath)") < text.index("source $ZSH/oh-my-zsh.sh")
        assert "compinit" not in text  # oh-my-zsh runs it
        assert (home / ".zshrc.fdlc-backup").read_text() == before
        _install(home, "zsh")  # again (after an update): the script is rewritten, the rc left alone
        assert rc.read_text() == text


def test_install_zsh_without_a_zshrc_loads_completion_itself():
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        _install(home, "zsh")
        text = (home / ".zshrc").read_text()
        assert text.index("fpath=(~/.zfunc $fpath)") < text.index("autoload -Uz compinit && compinit")
        assert not (home / ".zshrc.fdlc-backup").exists()


def test_install_zsh_follows_zdotdir():
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        (home / "zdot").mkdir()
        (home / "zdot" / ".zshrc").write_text("autoload -Uz compinit\ncompinit\n")
        _install(home, None, environ={"SHELL": "/usr/bin/zsh", "ZDOTDIR": str(home / "zdot")})
        text = (home / "zdot" / ".zshrc").read_text()
        assert text.startswith("# fdlc tab completion") and not (home / ".zshrc").exists()


def test_install_bash_with_and_without_bash_completion():
    from cli_lexicon import completion

    saved = completion._BASH_COMPLETION_V2
    try:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            loader = home / "bash_completion"
            loader.write_text("")
            completion._BASH_COMPLETION_V2 = (str(loader),)  # bash-completion 2: it finds the file itself
            lines = _install(home, "bash")
            assert (home / ".local/share/bash-completion/completions/fdlc").is_file()
            assert not (home / ".bashrc").exists() and any("by itself" in line for line in lines)

            completion._BASH_COMPLETION_V2 = ()  # without it: sourced from ~/.bashrc
            _install(home, "bash", environ={"SHELL": "/bin/bash", "XDG_DATA_HOME": str(home / "xdg")})
            assert (home / "xdg/bash-completion/completions/fdlc").is_file()
            assert "/xdg/bash-completion/completions/fdlc ] && ." in (home / ".bashrc").read_text()
    finally:
        completion._BASH_COMPLETION_V2 = saved


def test_install_bash_on_macos_uses_bash_profile():
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        _install(home, "bash", platform="darwin")
        assert "bash-completion/completions/fdlc" in (home / ".bash_profile").read_text()


def test_install_dry_run_changes_nothing_and_unknown_shells_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        lines = _install(home, "zsh", dry_run=True)
        assert any(line.startswith("would write") for line in lines) and not any(home.iterdir())
        try:
            _install(home, None, environ={"SHELL": "/usr/bin/fish"}, platform="linux")
        except ValueError:
            pass
        else:
            raise AssertionError("fish was accepted")


def test_install_completion_and_the_old_form():
    import os
    from unittest import mock

    with tempfile.TemporaryDirectory() as tmp:
        env = {"HOME": tmp, "XDG_DATA_HOME": str(Path(tmp) / "data"), "SHELL": "/bin/bash"}
        for argv, note in ((["install", "completion", "--shell", "bash", "-n"], False),
                           (["completion", "install", "--shell", "bash", "--dry-run"], True)):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                assert cli.main(argv) == 0, argv
            assert out.getvalue().startswith("would write") and "data" in out.getvalue(), argv
            assert ("is now `fdlc install completion`" in err.getvalue()) == note, (argv, err.getvalue())
        assert not (Path(tmp) / "data").exists()  # -n wrote nothing


def test_install_on_windows_sets_up_powershell():
    from deeplabcut.workspace.completion import install

    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        profile = home / "Documents" / "PowerShell" / "profile.ps1"
        env = {"LOCALAPPDATA": str(home / "AppData" / "Local"), "PATH": ""}
        install(cli.build_parser(), None, home=home, environ=env, platform="win32")
        script = home / "AppData" / "Local" / "cli-lexicon" / "completions" / "fdlc.ps1"
        assert script.read_text().startswith("# powershell completion for FreeDLC")
        assert f". '{script}'" in profile.read_text()


def test_powershell_lookup_completes_commands_videos_models():
    """PowerShell's script runs cli-lexicon's lookup in Python, with values() for the project's names."""
    from cli_lexicon import completion as lc

    from deeplabcut.workspace.completion import spec

    script = _script("powershell")
    assert "Register-ArgumentCompleter -Native -CommandName @('fdlc', 'fdlc.exe')" in script
    data = lc.tree(spec(cli.build_parser()))
    assert data["values"] == "deeplabcut.workspace.completion:values"

    def offer(cwd, *words):
        with contextlib.chdir(cwd):
            return sorted(x[0] for x in lc.complete(data, list(words), len(words) - 1))
    with tempfile.TemporaryDirectory() as tmp:
        root = _project(Path(tmp) / "proj")
        inside = root / "sources"
        assert offer(inside, "fdlc", "ann") == ["annotate"]
        assert offer(inside, "fdlc.exe", "annotate", "") == ["clip-01", "clip-02", "extra"]
        assert offer(inside, "fdlc", "annotate", "--mode", "") == ["kmeans", "uniform"]
        assert "m-2026" in offer(root, "fdlc", "evaluate", "")
        assert "latest" in offer(inside, "fdlc", "compare", "")
        assert offer(Path(tmp), "fdlc", "annotate", "") == []  # no project here (the control)
        assert offer(Path(tmp), "fdlc", "annotate", "-p", str(root), "") == ["clip-01", "clip-02", "extra"]


def test_bash_script_runs_on_macos_bash_3_2():
    from cli_lexicon import completion as lc

    assert lc.bash32_problems(_script("bash")) == []


def _run_smoke() -> int:
    checks = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for chk in checks:
        chk()
    print(f"completion: {len(checks)}/{len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_smoke())
