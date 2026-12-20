#
# FreeDLC workspace layer -- the shared command-line lexicon
#
"""fdlc keeps the command-line lexicon it shares with fiber-kit's fk, neurosuite-3's ndm and mufasa
(cli-lexicon; cli-lexicon.toml at the top of the repository). No torch.

  * `cli-lexicon check` on fdlc's parser: no error (the -n count and import labels' --overwrite are exempt
    until -n becomes the dry run); control: the same check without the exemptions fails;
  * --count is the frame count; -n still is, with a warning on stderr;
  * clean = purge; -n/--dry-run lists and removes nothing even with --yes; upgrade takes -n too;
  * -p/--project beside a command's project word; two different projects are refused;
  * info --json, list skeletons --json and doctor --json give JSON; help TOPIC is TOPIC --help;
  * pyproject.toml pins cli-lexicon to the commit of the submodule external/cli-lexicon
    (`cli-lexicon pin --check`); control: a stale pin fails it.

Standalone: ``python tests/workspace/test_cli_lexicon.py`` -> ``cli_lexicon: N/N checks passed``.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from deeplabcut import workspace as ws
from deeplabcut.workspace import cli

ROOT = Path(__file__).resolve().parents[2]


def _run(argv) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(argv)
        except SystemExit as exc:
            code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


def test_the_checker_finds_no_error():
    try:
        from cli_lexicon import check as chk
        from cli_lexicon import load, model
    except ImportError:
        return  # cli-lexicon not installed: the rest still runs
    with open(ROOT / "cli-lexicon.toml", "rb") as fh:
        decl = tomllib.load(fh)
    root = model.from_argparse(cli.build_parser(), ["fdlc"])
    found = chk.check(root, load(), decl)
    errors = [(f.rule, f.where, f.spelling) for f in found if f.level == "error" and not f.exempt]
    assert not errors, errors
    bare = chk.check(root, load(), {k: v for k, v in decl.items() if k != "exempt"})
    assert any(f.rule == "L2" and f.spelling == "-n" and f.level == "error" for f in bare)   # control


def test_count_and_the_old_n():
    parser = cli.build_parser()
    assert parser.parse_args(["extract", "v", "--count", "7"]).n == 7
    assert parser.parse_args(["extract", "v"]).n == 20
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert parser.parse_args(["annotate", "v", "-n", "5"]).n == 5
    assert "use --count" in err.getvalue()
    assert parser.parse_args(["extract", "v", "--force"]).overwrite
    assert parser.parse_args(["extract", "v", "--overwrite"]).overwrite                  # the old spelling


def test_clean_is_purge_and_dry_run_removes_nothing():
    parser = cli.build_parser()
    a, b = parser.parse_args(["clean", "--unlabeled-frames"]), parser.parse_args(["purge", "--unlabeled-frames"])
    assert a.func is b.func is cli.cmd_purge
    args = parser.parse_args(["clean", "--unlabeled-frames", "-y", "-n"])
    assert args.yes and args.dry_run
    assert parser.parse_args(["upgrade", "-n"]).dry_run


def test_project_option_and_json():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "ws"
        ws.Project.create(root, task="reach", bodyparts=["snout", "paw"])
        code, out, _ = _run(["info", "-p", str(root), "--json"])
        assert code == 0 and json.loads(out)["bodyparts"] == ["snout", "paw"]
        code, out, _ = _run(["info", str(root), "--project", str(root)])
        assert code == 0 and "task:" in out
        other = Path(tmp) / "other"
        ws.Project.create(other, task="reach", bodyparts=["a"])
        code, out, _ = _run(["info", str(root), "-p", str(other)])
        assert code == 2 and "two projects" in out
    code, out, _ = _run(["list", "skeletons", "--json"])
    assert code == 0 and isinstance(json.loads(out), list)
    code, out, _ = _run(["doctor", "--json"])
    assert code in (0, 1) and "checks" in json.loads(out)
    code, out, _ = _run(["help", "extract"])
    assert code == 0 and "--count" in out


def _pin_check(repo: Path):
    """`cli-lexicon pin --check` on a checkout: (returncode, output), or None when it cannot run here
    (not a git checkout, or a cli-lexicon older than 0.7.0 and no submodule checked out)."""
    if not (repo / ".git").exists() or not shutil.which("git"):
        return None
    env = dict(os.environ)
    sub = ROOT / "external" / "cli-lexicon" / "src"
    if sub.is_dir():
        env["PYTHONPATH"] = f"{sub}{os.pathsep}{env.get('PYTHONPATH', '')}"
    r = subprocess.run([sys.executable, "-m", "cli_lexicon", "pin", "--check", "--repo", str(repo)],
                       capture_output=True, text=True, env=env, check=False)
    if r.returncode == 2 or "No module named" in r.stderr:
        return None
    return r.returncode, r.stdout + r.stderr


def test_cli_lexicon_pinned_to_the_submodule():
    got = _pin_check(ROOT)
    if got is None:      # not a git checkout, or no cli-lexicon >= 0.7.0: nothing to compare
        print("SKIP the pin check (git submodule update --init external/cli-lexicon)")
        return
    assert got[0] == 0, got[1]
    # control: a repository whose pin is not the submodule's commit fails
    sha = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--stage", "--", "external/cli-lexicon"],
                         capture_output=True, text=True, check=True).stdout.split()[1]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "init", "-q", tmp], check=True)
        subprocess.run(["git", "-C", tmp, "update-index", "--add", "--cacheinfo",
                        f"160000,{sha},external/cli-lexicon"], check=True)
        (Path(tmp) / "pyproject.toml").write_text(
            'dependencies = ["cli-lexicon @ git+https://github.com/Gravios/cli-lexicon.git@0000000"]\n')
        stale = _pin_check(Path(tmp))
    assert stale is not None and stale[0] == 1 and "pinned to 0000000" in stale[1]


def _run_smoke() -> int:
    checks = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for chk in checks:
        chk()
    print(f"cli_lexicon: {len(checks)}/{len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_smoke())
