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
  * info --json, list skeletons --json and doctor --json give JSON; help TOPIC is TOPIC --help.

Standalone: ``python tests/workspace/test_cli_lexicon.py`` -> ``cli_lexicon: N/N checks passed``.
"""
from __future__ import annotations

import contextlib
import io
import json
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


def _run_smoke() -> int:
    checks = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for chk in checks:
        chk()
    print(f"cli_lexicon: {len(checks)}/{len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_smoke())
