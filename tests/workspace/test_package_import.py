#
# FreeDLC workspace layer -- importing the package
#
"""``import deeplabcut`` loads its public names on first use, so ``fdlc`` starts without the rest.

Needs no third-party package for these checks. Run against the real package (not the
torch-free stub of run_all.sh): ``PYTHONPATH=. python tests/workspace/test_package_import.py``.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "deeplabcut"
HEAVY = ("deeplabcut.compat", "deeplabcut.utils", "deeplabcut.pose_estimation_pytorch", "statsmodels", "torch",
         "ruamel", "cv2")


def _real_package_python(code: str) -> str:
    """Run ``code`` in a fresh Python that imports this repository's real ``deeplabcut``."""
    env = dict(os.environ, PYTHONPATH=str(REPO))
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def _lazy_exports() -> dict[str, tuple[str, str]]:
    tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_LAZY_EXPORTS":
            return ast.literal_eval(node.value)
    raise AssertionError("no _LAZY_EXPORTS in deeplabcut/__init__.py")


def _module_file(relative: str) -> Path:
    parts = relative.lstrip(".").split(".")
    base = PACKAGE.joinpath(*parts)
    return base / "__init__.py" if base.is_dir() else base.with_suffix(".py")


def _names_defined(path: Path) -> set[str]:
    """Names a module defines or imports at its top level (``import *`` counts as anything)."""
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add("*" if alias.name == "*" else (alias.asname or alias.name.split(".")[0]))
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def test_importing_the_cli_loads_none_of_the_rest():
    loaded = _real_package_python(
        "import sys, deeplabcut.workspace.cli; "
        f"print(','.join(m for m in {HEAVY!r} if m in sys.modules))"
    )
    assert loaded == "", loaded


def test_the_version_and_the_cli_work_without_the_rest():
    out = _real_package_python(
        "import deeplabcut, contextlib, io; from deeplabcut.workspace import cli; "
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n    cli.main(['version'])\n"
        "print(deeplabcut.__version__, 'contract' in buf.getvalue())"
    )
    assert out.endswith("True") and out.split()[0], out


def test_every_lazy_name_is_defined_where_it_points():
    exports = _lazy_exports()
    assert {"analyze_videos", "create_training_dataset", "Engine", "auxiliaryfunctions"} <= set(exports)
    for name, (module, attr) in exports.items():
        path = _module_file(module)
        assert path.is_file(), (name, path)
        defined = _names_defined(path)
        assert attr in defined or "*" in defined, (name, module, attr)


def test_every_public_name_is_lazy_or_optional():
    tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    eager = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module not in ("__future__",)
             and node.level and node.module != "version"]
    assert eager == [], [ast.unparse(node) for node in eager]


def test_unknown_names_and_subpackages():
    out = _real_package_python(
        "import deeplabcut\n"
        "try:\n    deeplabcut.no_such_name\nexcept AttributeError:\n    print('refused')\n"
        "print(deeplabcut.workspace.__name__)"
    )
    assert out.splitlines() == ["refused", "deeplabcut.workspace"], out


def _run_smoke() -> int:
    checks = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for chk in checks:
        chk()
    print(f"package_import: {len(checks)}/{len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_smoke())
