#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/master/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#
from collections.abc import Callable
from pathlib import Path

from PySide6 import QtCore


class Worker(QtCore.QObject):
    finished = QtCore.Signal()

    def __init__(self, func):
        super().__init__()
        self.func = func

    def run(self):
        self.func()
        self.finished.emit()


class CaptureWorker(Worker):
    """A worker that captures outputs from methods that are run."""

    def __init__(self, func: Callable):
        super().__init__(func)
        self.outputs = None

    def run(self):
        self.outputs = self.func()
        self.finished.emit()


def move_to_separate_thread(func: Callable, capture_outputs: bool = False):
    thread = QtCore.QThread()
    if capture_outputs:
        worker = CaptureWorker(func)
    else:
        worker = Worker(func)

    worker.finished.connect(worker.deleteLater)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)

    def stop_thread():
        thread.quit()
        thread.wait()

    worker.finished.connect(stop_thread)
    return worker, thread


def _clone_of(module_file: str | None) -> Path | None:
    """The git clone a package was installed from (editable), or None."""
    if not module_file:
        return None
    for folder in Path(module_file).resolve().parents:
        if (folder / ".git").exists():
            return folder
    return None


def update_instructions() -> str:
    """How to update FreeDLC and napari-freedlc.

    Both are installed from their git clones, not from PyPI: PyPI's ``deeplabcut`` and
    ``napari-deeplabcut`` are the upstream projects, and installing them would replace
    FreeDLC and the fork. So there is nothing to download here; the text says what to run.
    """
    import deeplabcut

    try:
        import napari_deeplabcut
    except ImportError:
        napari_deeplabcut = None

    fdlc = _clone_of(getattr(deeplabcut, "__file__", None))
    ndlc = _clone_of(getattr(napari_deeplabcut, "__file__", None)) if napari_deeplabcut else None
    plugin_version = getattr(napari_deeplabcut, "__version__", None)
    fdlc_dir = str(fdlc) if fdlc else "FreeDLC"
    ndlc_dir = str(ndlc) if ndlc else "napari-freedlc"

    lines = [f"FreeDLC {deeplabcut.__version__}" + (f" ({fdlc})" if fdlc else "")]
    if plugin_version is None:
        lines.append("napari-freedlc: not installed")
    else:
        lines.append(f"napari-freedlc {plugin_version}" + (f" ({ndlc})" if ndlc else ""))
    lines += [
        "",
        "Both are installed from their git clones, not from PyPI (PyPI's deeplabcut and "
        "napari-deeplabcut would replace them). To update, run:",
        "",
        f"git -C {fdlc_dir} pull",
        f"git -C {ndlc_dir} pull",
        f'pip install -e "{fdlc_dir}" -e "{ndlc_dir}"',
        "",
        "and restart.",
    ]
    if plugin_version is not None and not str(plugin_version).endswith("+freedlc"):
        lines += [
            "",
            f"The installed napari-deeplabcut {plugin_version} is not napari-freedlc: clone "
            "https://github.com/Gravios/napari-freedlc and install it with pip install -e.",
        ]
    return "\n".join(lines)
