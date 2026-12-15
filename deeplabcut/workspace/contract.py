#
# FreeDLC workspace layer
#
"""What FreeDLC and its annotator, napari-freedlc, agree on about a video's annotation folder.

A workspace video's annotations live in ``sources/annotations/<video_id>/``. FreeDLC and
napari-freedlc both read and write them, so this module is the one place that says how
(docs/workspace_contract.md has it in prose). napari-freedlc keeps the same values in
``napari_deeplabcut/core/workspace_contract.py``; both repositories test against the
sample folder in ``tests/workspace/contract_sample/``.

* The files: ``frames/original/img<number>.png`` (the number zero-padded to the width of
  the video's last frame number, at least 4), ``labels.parquet`` (:data:`LABEL_COLUMNS`,
  original pixels unless ``labels.toml`` says otherwise), ``labels.toml``
  (:class:`~.schema.LabelsRecord`) and ``proposals.parquet`` (:data:`PROPOSAL_COLUMNS`,
  always original pixels; a marker below the cutoff it was proposed at has no position).
* ``individual`` is :data:`SINGLE_INDIVIDUAL` in a single-animal project, and for a
  multi-animal project's unique bodyparts.
* Writing: a file is written whole to a temporary name beside it and renamed over the
  old one (:func:`write_whole`), so a reader never sees half of it.
  ``proposals.parquet``, which both sides rewrite, is changed under :func:`file_lock`.
* While napari-freedlc has a video open it keeps :data:`ANNOTATOR_LOCK` in the video's
  folder. Commands that rewrite ``labels.parquet`` refuse then (:func:`refuse_if_open`),
  since napari would save its own copy over theirs; napari-freedlc also merges on save,
  keeping the changes made on disk since it read the labels.
* :data:`CONTRACT_VERSION` goes up when any of this changes; ``fdlc version --json`` reports
  it with :data:`FEATURES`, and napari-freedlc checks it before running FreeDLC.
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import time
from collections.abc import Callable, Iterator
from pathlib import Path

__all__ = [
    "ANNOTATOR_LOCK",
    "AnnotatorOpen",
    "CONTRACT_VERSION",
    "DEFAULT_PCUTOFF",
    "FEATURES",
    "FRAMES_KIND",
    "LABELS_FILE",
    "LABELS_RECORD_FILE",
    "LABEL_COLUMNS",
    "PROPOSALS_FILE",
    "PROPOSAL_COLUMNS",
    "SINGLE_INDIVIDUAL",
    "annotator_lock",
    "file_lock",
    "refuse_if_open",
    "write_whole",
]

#: goes up when the files, their columns or the rules below change
CONTRACT_VERSION = 2
LABELS_FILE = "labels.parquet"
LABELS_RECORD_FILE = "labels.toml"
PROPOSALS_FILE = "proposals.parquet"
FRAMES_KIND = "original"
LABEL_COLUMNS = ["image", "individual", "bodypart", "x", "y"]
PROPOSAL_COLUMNS = [*LABEL_COLUMNS, "likelihood"]
SINGLE_INDIVIDUAL = "single"
#: the likelihood a proposed marker needs to be placed, and below which napari rings it as unsure
DEFAULT_PCUTOFF = 0.6
#: kept in a video's annotation folder while napari-freedlc has the video open
ANNOTATOR_LOCK = ".napari.lock"
#: what this FreeDLC offers napari-freedlc (``fdlc version --json``)
FEATURES = (
    "propose-relabel",  # propose --relabel
    "propose-images-from",  # propose --images-from FILE ('-': stdin), one frame name per line
    "propose-progress",  # propose prints "progress <done>/<total>" lines
    "propose-serve",  # propose --serve: requests on stdin, the model kept loaded
    "display-dotsize",  # display --dotsize N
    "annotator-lock",  # honours ANNOTATOR_LOCK
)


# ----------------------------------------------------------------------------- writing
def write_whole(path: str | Path, write: Callable[[Path], object]) -> Path:
    """Write ``path`` through ``write(partial)`` to a temporary file beside it, then rename it over.

    The rename is atomic on one file system, so a reader sees the old file or the new
    one, never a part; a failed write leaves the old file as it was.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.part")
    try:
        write(partial)
        os.replace(partial, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            partial.unlink()
    return path


@contextlib.contextmanager
def file_lock(path: str | Path, *, timeout: float = 30.0, stale: float = 120.0) -> Iterator[Path]:
    """Hold ``<path>.lock`` while changing ``path`` (another FreeDLC or napari-freedlc waits).

    A lock older than ``stale`` seconds is taken to be left by a process that died.

    Raises:
        TimeoutError: when the lock is not free within ``timeout`` seconds.
    """
    lock = Path(f"{path}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > stale:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"{lock} is held by another process; delete it if none is running") from None
            time.sleep(0.05)
            continue
        with os.fdopen(fd, "w") as fh:
            fh.write(f"{os.getpid()}@{socket.gethostname()}\n")
        break
    try:
        yield lock
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


# ----------------------------------------------------------------------------- the annotator
class AnnotatorOpen(RuntimeError):
    """napari-freedlc has the video open; its labels would be saved over a change made now."""


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":  # pragma: no cover - Windows
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def annotator_lock(annotation_dir: str | Path, *, ignore_pid: int | None = None) -> dict | None:
    """What :data:`ANNOTATOR_LOCK` in ``annotation_dir`` says, when a live napari holds the video.

    A lock left on this machine by a process that is gone is removed. One from another
    machine cannot be checked and counts as held. ``ignore_pid``: a lock of that process
    does not count, nor one of this process. A lock of this process's parent counts: napari
    runs only commands that never ask (``propose``, ``display``, ``version``), so a command
    napari's own console starts must honour napari's lock like any other.
    """
    lock = Path(annotation_dir) / ANNOTATOR_LOCK
    try:
        info = json.loads(lock.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        info = {}
    pid, host = int(info.get("pid") or 0), str(info.get("host") or "")
    if host == socket.gethostname():
        if pid in {ignore_pid, os.getpid()}:
            return None
        if not _alive(pid):
            with contextlib.suppress(OSError):
                lock.unlink()
            return None
    info.setdefault("path", str(lock))
    return info


def refuse_if_open(annotation_dir: str | Path, what: str, *, force: bool = False) -> None:
    """Raise :class:`AnnotatorOpen` when napari-freedlc has the video of ``annotation_dir`` open.

    Raises:
        AnnotatorOpen: naming the lock, unless ``force``.
    """
    info = annotator_lock(annotation_dir)
    if info is None or force:
        return
    where = f"pid {info.get('pid', '?')} on {info.get('host', '?')}"
    raise AnnotatorOpen(
        f"{Path(annotation_dir).name} is open in napari ({where}): {what} now would be undone when napari "
        f"saves its labels. Save and close the video in napari first, or pass --force "
        f"(if no napari is running, delete {info['path']})."
    )
