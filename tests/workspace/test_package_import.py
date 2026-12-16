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


_PARSED: dict[Path, list] = {}


def _top_level(path: Path) -> list:
    """The statements a module runs when imported (``if TYPE_CHECKING`` left out), parsed once."""
    if path not in _PARSED:
        _PARSED[path] = list(_ImportOrder.statements(ast.parse(path.read_text(encoding="utf-8")).body))
    return _PARSED[path]


class _ImportOrder:
    """Python's order of top-level imports, followed over the package's source without running it.

    It reports ``from M import name`` reached while M is still being imported and has not
    defined ``name`` yet: the circular imports Python fails on ("partially initialized
    module"). The package's ``__init__`` used to import everything in one fixed order,
    which hid them; now any module can be the first one imported.
    """

    def __init__(self):
        self.state: dict[str, str] = {}
        self.defined: dict[str, set[str]] = {}
        self.stack: list[str] = []
        self.problems: list[str] = []

    @staticmethod
    def path_of(mod: str) -> Path | None:
        base = REPO.joinpath(*mod.split("."))
        if (base / "__init__.py").is_file():
            return base / "__init__.py"
        return base.with_suffix(".py") if base.with_suffix(".py").is_file() else None

    @staticmethod
    def statements(body):
        for node in body:
            if isinstance(node, ast.If):
                if "TYPE_CHECKING" not in ast.unparse(node.test):
                    yield from _ImportOrder.statements(node.body)
                    yield from _ImportOrder.statements(node.orelse)
            elif isinstance(node, ast.Try):
                yield from _ImportOrder.statements(node.body)
            else:
                yield node

    def ensure(self, mod: str) -> None:
        if not mod.startswith("deeplabcut") or self.path_of(mod) is None:
            return
        parts = mod.split(".")
        for i in range(1, len(parts)):
            self.ensure(".".join(parts[:i]))
        if mod not in self.state:
            self.run(mod)

    def run(self, mod: str) -> None:
        path = self.path_of(mod)
        self.state[mod], self.defined[mod] = "running", set()
        self.stack.append(mod)
        package = mod.split(".") if path.name == "__init__.py" else mod.split(".")[:-1]
        for node in _top_level(path):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.ensure(alias.name)
                    self.defined[mod].add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                base = package[: len(package) - node.level + 1] if node.level else []
                target = ".".join(base + ([node.module] if node.module else [])) if node.level else node.module
                self.ensure(target or "")
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    if self.path_of(f"{target}.{alias.name}") is not None:
                        self.ensure(f"{target}.{alias.name}")
                    elif self.state.get(target) == "running" and alias.name not in self.defined.get(target, set()):
                        self.problems.append(f"{mod}: from {target} import {alias.name} ({' -> '.join(self.stack)})")
                    self.defined[mod].add(alias.asname or alias.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defined[mod].add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target_node in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    self.defined[mod].update(n.id for n in ast.walk(target_node) if isinstance(n, ast.Name))
        self.state[mod] = "done"
        self.stack.pop()


def test_no_circular_import_whichever_module_is_imported_first():
    modules = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = path.relative_to(REPO).with_suffix("").parts
        modules.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    problems: set[str] = set()
    for module in modules:
        order = _ImportOrder()
        try:
            order.ensure(module)
        except (SyntaxError, UnicodeDecodeError):
            continue
        problems.update(order.problems)
    assert not problems, "\n".join(sorted(problems))


def _run_smoke() -> int:
    checks = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for chk in checks:
        chk()
    print(f"package_import: {len(checks)}/{len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_smoke())
