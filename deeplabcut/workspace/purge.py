#
# FreeDLC workspace layer
#
"""Remove what a project no longer needs.

:func:`plan_unlabeled_frames` finds a video's extracted frames that carry no label:
not one marker placed on them in ``labels.parquet``. :func:`purge_unlabeled_frames`
removes them -- from both frame sets, ``frames/original/`` and ``frames/processed/`` --
with:

- their rows in ``labels.parquet`` (rows with no marker placed, which napari writes
  for every frame it showed);
- the markers a model proposed for them (``proposals.parquet``, see ``extract
  --from-run``), unless ``keep_proposed`` keeps the frames that have any.

An annotator staging an earlier FreeDLC version left is taken in first
(:func:`~.annotate.migrate_staging`), so labels saved there count.

Labels are never touched: a frame with even one marker placed stays, with all its
rows. A frame is removed by unlinking it, so a frame that is a link (a migrated
project's) loses only the link, never the file it points to.

Frames are named by the source frame they were read from, so the frames removed can
be extracted again later, by ``extract`` with another selection or ``extract
--from-run``.

:func:`find_labeled_videos` finds the labeled videos ``apply --labeled-video`` drew
for analyze runs (``<stem>.mp4`` beside each run's ``<stem>.parquet``, or
``labeled.mp4`` beside a ``pose.parquet`` in runs written before; wherever ``--out``
put them), and :func:`purge_labeled_videos` removes them. The poses stay, so
``extract --from-run`` and ``compare`` keep working, and ``fdlc label`` draws a
labeled video again from a pose when one is wanted. Labeled videos drawn beside the
source videos (``apply --beside-video``, ``fdlc label``) are not the project's and
are left alone.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "UnlabeledFrames",
    "plan_unlabeled_frames",
    "purge_unlabeled_frames",
    "videos_with_frames",
    "labeled_frames",
    "LabeledVideo",
    "find_labeled_videos",
    "purge_labeled_videos",
]

log = logging.getLogger(__name__)


@dataclass
class UnlabeledFrames:
    """What :func:`purge_unlabeled_frames` removes, or would remove, for one video."""

    video_id: str
    n_frames: int = 0                                   # extracted frame names, either set
    n_labeled: int = 0                                  # of those, frames with a marker placed
    names: list[str] = field(default_factory=list)      # the frames to remove
    proposed: list[str] = field(default_factory=list)   # of those, frames with proposed markers
    kept_proposed: list[str] = field(default_factory=list)  # unlabeled, kept for their proposals


def videos_with_frames(project) -> list[str]:
    """Video ids that have extracted frames of either set, sorted."""
    root = project.layout.annotations_dir
    if not root.is_dir():
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        sets = [project.layout.frames_dir(d.name, kind) for kind in project.layout.VIDEO_KINDS]
        if any(s.is_dir() and any(s.glob("*.png")) for s in sets):
            out.append(d.name)
    return out


def _frame_names(project, video_id: str) -> set[str]:
    names: set[str] = set()
    for kind in project.layout.VIDEO_KINDS:
        frames_dir = project.layout.frames_dir(video_id, kind)
        if frames_dir.is_dir():
            names |= {p.name for p in frames_dir.glob("*.png")}  # a dangling link counts too
    return names


def labeled_frames(project, video_id: str) -> set[str]:
    """Frames of ``video_id`` with a marker placed."""
    from .annotate import labeled_frame_names

    return labeled_frame_names(project, video_id)


def _proposed(project, video_id: str) -> set[str]:
    """Frames of ``video_id`` with a marker proposed (``proposals.parquet``)."""
    from .annotate import labeled_images
    from .annotations import read_proposals

    return labeled_images(read_proposals(project, video_id))


def plan_unlabeled_frames(project, video_id: str, *, keep_proposed: bool = False) -> UnlabeledFrames:
    """The extracted frames of ``video_id`` that :func:`purge_unlabeled_frames` would remove.

    An old annotator staging is taken in first, so the labels saved there count.
    """
    from .annotate import migrate_staging

    migrate_staging(project, video_id)
    names = _frame_names(project, video_id)
    labeled = labeled_frames(project, video_id) & names
    unlabeled = names - labeled
    proposed = _proposed(project, video_id) & unlabeled
    kept = proposed if keep_proposed else set()
    return UnlabeledFrames(video_id=video_id, n_frames=len(names), n_labeled=len(labeled),
                           names=sorted(unlabeled - kept), proposed=sorted(proposed - kept),
                           kept_proposed=sorted(kept))


def purge_unlabeled_frames(project, plan: UnlabeledFrames, *, force: bool = False) -> int:
    """Remove the frames of ``plan`` (see the module docstring); return how many files went.

    The labels are read again first, so a frame labeled since the plan was made stays.
    """
    import pandas as pd

    from .annotate import migrate_staging
    from .annotations import proposals_lock, read_proposals, write_labels_parquet, write_proposals
    from .contract import refuse_if_open

    vid = plan.video_id
    refuse_if_open(project.layout.annotation_dir(vid), "removing its frames", force=force)
    migrate_staging(project, vid)
    names = set(plan.names) - labeled_frames(project, vid)
    if not names:
        return 0
    removed = 0
    for kind in project.layout.VIDEO_KINDS:
        frames_dir = project.layout.frames_dir(vid, kind)
        for name in names:
            path = frames_dir / name
            if path.is_symlink() or path.exists():
                path.unlink()
                removed += 1

    with proposals_lock(project, vid):
        proposals = read_proposals(project, vid)
        gone = proposals["image"].isin(list(names))
        if gone.any():
            write_proposals(project, vid, proposals[~gone])

    parquet = project.layout.labels_parquet(vid)
    if parquet.is_file():
        labels = pd.read_parquet(parquet)
        gone = labels["image"].isin(list(names))
        if gone.any():
            write_labels_parquet(labels[~gone], parquet)
    log.info("%s: removed %d unlabeled frame(s)", vid, len(names))
    return removed


@dataclass(frozen=True)
class LabeledVideo:
    """A labeled video an analyze run drew."""

    run_id: str
    video_id: str | None  # the registered video it shows, if it can be told
    path: Path
    size: int             # bytes


def find_labeled_videos(project, *, runs=None, video_ids=None) -> list[LabeledVideo]:
    """The labeled videos of the project's analyze runs, oldest run first.

    ``runs`` limits the search to those runs, ``video_ids`` to the labeled videos of
    those registered videos.
    """
    from . import refine
    from .apply import pose_labeled_path

    wanted = set(video_ids) if video_ids else None
    found: list[LabeledVideo] = []
    for run in runs if runs is not None else project.runs("analyze"):
        for video, pose in refine.run_poses(project, run):
            path = pose_labeled_path(pose)
            if not path.is_file() or (video is not None and path.resolve() == Path(video).resolve()):
                continue  # never the video the run was computed on
            vid = refine.video_id_for(project, video) if video is not None else None
            if wanted is not None and vid not in wanted:
                continue
            found.append(LabeledVideo(run_id=run.run_id, video_id=vid, path=path, size=path.stat().st_size))
    return found


def purge_labeled_videos(videos) -> int:
    """Remove ``videos`` (from :func:`find_labeled_videos`); return the bytes freed."""
    freed = 0
    for item in videos:
        if item.path.is_file():
            freed += item.path.stat().st_size
            item.path.unlink()
    return freed
