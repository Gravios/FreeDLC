"""Annotate a workspace project's video in napari, on the workspace itself.

napari-freedlc opens a video's annotation folder, ``sources/annotations/<video_id>/``:
it shows the original-resolution frames in ``frames/original/`` with the labels in
``labels.parquet`` -- put in original pixels when ``labels.toml`` says they are stored
in processed ones -- and saves the labels back to ``labels.parquet`` in original pixels,
with a ``labels.toml`` saying so. A model's proposed positions, ``proposals.parquet``
(``fdlc extract --from-run``, ``fdlc import --propose``), come up as a layer of their
own; saving that layer accepts them into the labels, and the frames labeled then are
dropped from the proposals. There is one copy of the labels, and it is the workspace's.

:func:`annotate_video` is what ``fdlc annotate`` runs:

1. Frames are ensured in ``frames/original/`` (extracted if absent).
2. A staging tree an earlier FreeDLC version left (``.annotate/<video_id>/``, a legacy
   DLC view napari saved into) is taken in once and set aside (:func:`migrate_staging`).
3. napari is launched on the annotation folder, blocking until the window closes.
4. Proposals for frames that are labeled now are dropped, as napari does when it saves
   (:func:`prune_proposals`; a session that saved the labels another way is covered).

napari is imported lazily inside :func:`launch_napari`, so the rest of this module --
and the CLI -- imports and tests without Qt.
"""

from __future__ import annotations

import logging
from pathlib import Path

from . import ids
from .annotations import (
    collected_data_to_long_df,
    find_collected_data,
    ingest_video_annotations,
    read_collected_data,
    read_proposals,
    write_proposals,
)
from .frames import extract_frames
from .layout import Layout

log = logging.getLogger(__name__)

__all__ = [
    "STAGING_DIRNAME",
    "MACHINE_LABELS",
    "labeled_images",
    "labeled_frame_names",
    "resolve_video_id",
    "migrate_staging",
    "prune_proposals",
    "check_annotator",
    "launch_napari",
    "annotate_video",
]

STAGING_DIRNAME = Layout.STAGING_DIRNAME

#: the proposals file of the staging earlier versions used (DLC's name for machine predictions)
MACHINE_LABELS = "machinelabels-iter0.h5"

#: the suffix a staging folder gets once it has been taken in
MIGRATED_SUFFIX = ".migrated"


def resolve_video_id(project, video: str) -> str:
    """Resolve a CLI ``video`` argument to a registered ``video_id``.

    Accepts an id directly, or a path whose slugified stem matches a registered video.

    Raises:
        FileNotFoundError: if nothing registered matches.
    """
    if project.has_video(video):
        return video
    candidate = ids.slugify(Path(video).stem)
    if project.has_video(candidate):
        return candidate
    by_key = [v for v in project.videos() if ids.name_key(v) == candidate]   # an id given by hand
    if len(by_key) == 1:
        return by_key[0]
    raise FileNotFoundError(
        f"no registered video matches {video!r} (looked for id {video!r} and {candidate!r}); "
        f"run `fdlc add-video` first"
    )


def labeled_images(long) -> set[str]:
    """Image names in long-form labels that hold at least one placed marker."""
    return set(long.loc[long["x"].notna() & long["y"].notna(), "image"])


def labeled_frame_names(project, video_id: str) -> set[str]:
    """Frames of ``video_id`` with a marker placed in ``labels.parquet``."""
    import pandas as pd

    parquet = project.layout.labels_parquet(video_id)
    return labeled_images(pd.read_parquet(parquet)) if parquet.is_file() else set()


def migrate_staging(project, video_id: str) -> list[str]:
    """Take in the annotator staging an earlier FreeDLC version left for ``video_id``.

    Those versions showed napari a legacy DLC view of the frames under
    ``.annotate/<video_id>/`` and read the labels back out of it when napari closed.
    What is there is brought into the workspace:

    - labels napari saved there that were not read back (``CollectedData_*`` newer than
      ``labels.parquet``: the session did not close cleanly) are ingested, in the
      original pixels they were placed in;
    - a model's proposals staged there (``machinelabels-iter0.h5``) join
      ``proposals.parquet``, for the frames not labeled.

    The folder is then renamed ``<video_id>.migrated`` so it is not taken in again; it is
    no longer used and can be deleted. Each step is logged (a warning: files changed),
    since any command that reads labels may be the first to find the staging. Returns
    what was done, one line each (none when there was no staging).
    """
    from .contract import annotator_lock

    staging = project.layout.staging_dir(video_id)
    if not staging.is_dir():
        return []
    if annotator_lock(project.layout.annotation_dir(video_id)) is not None:
        log.warning("%s: napari has the video open; its old annotator staging is taken in after it closes", video_id)
        return []
    done = []
    dataset = project.layout.staging_dataset_dir(video_id)
    collected = find_collected_data(dataset)
    parquet = project.layout.labels_parquet(video_id)
    if collected is not None and (not parquet.is_file() or collected.stat().st_mtime > parquet.stat().st_mtime):
        long, _ = ingest_video_annotations(project, video_id, collected, None)
        done.append(f"ingested {len(labeled_images(long))} labeled frame(s) napari had saved in {collected}")

    machine = dataset / MACHINE_LABELS
    if machine.is_file():
        import pandas as pd

        staged = collected_data_to_long_df(read_collected_data(machine), likelihood=True)
        staged = staged[~staged["image"].isin(list(labeled_frame_names(project, video_id)))]
        earlier = read_proposals(project, video_id)
        merged = pd.concat([earlier[~earlier["image"].isin(list(staged["image"]))], staged], ignore_index=True)
        write_proposals(project, video_id, merged)
        done.append(f"moved the proposals for {staged['image'].nunique()} unlabeled frame(s) to "
                    f"{project.layout.proposals_parquet(video_id).name}")

    target = staging.with_name(staging.name + MIGRATED_SUFFIX)
    n = 1
    while target.exists():
        n += 1
        target = staging.with_name(f"{staging.name}{MIGRATED_SUFFIX}{n}")
    staging.rename(target)
    done.append(f"set the old annotator staging aside as {target}; it is no longer used and can be deleted")
    for line in done:
        log.warning("%s: %s", video_id, line)
    return done


def prune_proposals(project, video_id: str) -> int:
    """Drop the proposals for frames of ``video_id`` that are labeled now; return how many frames."""
    from .annotations import proposals_lock

    labeled = labeled_frame_names(project, video_id)
    with proposals_lock(project, video_id):
        proposals = read_proposals(project, video_id)
        spent = proposals["image"].isin(list(labeled))
        if not spent.any():
            return 0
        write_proposals(project, video_id, proposals[~spent])
    return int(proposals.loc[spent, "image"].nunique())


def check_annotator() -> None:
    """Raise ImportError unless the installed napari-freedlc opens workspace folders and keeps this
    FreeDLC's annotation contract (:data:`~.contract.CONTRACT_VERSION`)."""
    from .contract import CONTRACT_VERSION

    try:
        from napari_deeplabcut.core import workspace_reader  # noqa: F401
    except ImportError as err:
        raise ImportError(
            "the installed napari-deeplabcut cannot open a workspace project's folder; install "
            "napari-freedlc 0.4 or newer (see the README: `pip install -e ./napari-freedlc`)"
        ) from err
    try:
        from napari_deeplabcut.core.workspace_contract import CONTRACT_VERSION as theirs
    except ImportError:
        theirs = 1  # before napari-freedlc said which contract it keeps
    if theirs < CONTRACT_VERSION:
        raise ImportError(
            f"the installed napari-freedlc keeps annotation contract {theirs}, this FreeDLC {CONTRACT_VERSION} "
            "(docs/workspace_contract.md); update it: `git pull` in its clone, then `pip install -e ./napari-freedlc`"
        )


def launch_napari(annotation_dir: Path) -> None:
    """Open napari-freedlc on a video's annotation folder and block until the window closes.

    Isolated so it is the only part that needs Qt; imported lazily.

    napari-freedlc is Qt 6 only (PySide6 or PyQt6), but qtpy -- through which napari
    picks a Qt binding -- prefers PyQt5 whenever that is installed, and some napari
    installs pull it in. ``QT_API`` is therefore set to ``pyside6`` unless it is set
    already.
    """
    import os

    os.environ.setdefault("QT_API", "pyside6")
    check_annotator()
    from napari import Viewer, run

    viewer = Viewer()
    viewer.window.add_plugin_dock_widget("napari-deeplabcut", "Keypoint controls")
    viewer.open(str(annotation_dir), plugin="napari-deeplabcut")
    run()


def annotate_video(
    project,
    video: str,
    *,
    n: int = 20,
    mode: str = "uniform",
    _launch=launch_napari,
) -> str:
    """Extract-if-needed, then open napari on ``video``'s annotation folder until it closes.

    Frames are extracted from the *original* video, so markers are placed on
    full-resolution images, and napari stores the labels as placed: ``labels.parquet``
    holds original-pixel coordinates and ``labels.toml`` says so. They are not scaled
    to the processed video. Which frame set a model trains on is chosen at training
    time, and the conversion belongs there: stored in the pixels they were drawn in,
    the labels stay valid when the processed video is replaced by one of another size,
    and what is on disk is what the annotator saw.

    ``_launch`` is injected so the orchestration can be tested without Qt. Returns the
    resolved ``video_id``.
    """
    video_id = resolve_video_id(project, video)
    extract_frames(project, video_id, n=n, mode=mode)
    migrate_staging(project, video_id)

    _launch(project.layout.annotation_dir(video_id))

    if project.layout.labels_parquet(video_id).is_file():
        log.info("%d labeled frame(s) in %s", len(labeled_frame_names(project, video_id)),
                 project.layout.labels_parquet(video_id))
    else:
        log.info("no labels saved for %s", video_id)
    accepted = prune_proposals(project, video_id)
    if accepted:
        log.info("%d frame(s) now labeled were dropped from the proposals", accepted)
    return video_id
