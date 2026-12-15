#
# FreeDLC workspace layer
#
"""Ingest legacy annotations into the workspace.

Converts a project's ``labeled-data/<video>/CollectedData_<scorer>.h5`` (or
``.csv``) -- a wide DataFrame with a scorer/[individuals]/bodyparts/coords column
MultiIndex -- into a tidy long ``sources/annotations/<video_id>/labels.parquet``
with columns ``image, individual, bodypart, x, y``, and materializes the labeled
frames under ``.../frames/``.

The scorer, which the legacy format bakes into every file name and column, is
dropped from the data (it lives once in ``project.toml``'s ``experimenters``).

pandas is imported lazily. Reading ``.h5`` needs pytables and writing Parquet
needs pyarrow; both are deferred to call time. The wide->long conversion and CSV
reading depend only on pandas and are unit-tested.
"""
from __future__ import annotations

import logging
from pathlib import Path

from . import ids
from .apply import SINGLE_INDIVIDUAL
from .contract import PROPOSAL_COLUMNS
from .manifest import write_manifest
from .schema import LabelsRecord
from .util import materialize

__all__ = [
    "read_collected_data",
    "collected_data_to_long_df",
    "long_df_to_collected_data",
    "write_collected_data",
    "write_labels_parquet",
    "PROPOSAL_COLUMNS",
    "proposals_lock",
    "read_proposals",
    "write_proposals",
    "copy_frames",
    "find_collected_data",
    "ingest_video_annotations",
    "ingest_annotations",
]

log = logging.getLogger(__name__)


def _image_name(index_value) -> str:
    """Reduce a DataFrame index entry to a frame filename.

    Handles both the flat string index (``labeled-data/clip/img1.png``) and the
    MultiIndex form (``("labeled-data", "clip", "img1.png")``) used by DLC.
    """
    if isinstance(index_value, tuple):
        return str(index_value[-1])
    return Path(str(index_value)).name


def _csv_header_rows(path: Path) -> int:
    """Number of header rows in a CollectedData CSV (up to and incl. the ``coords`` row)."""
    with path.open() as fh:
        for i, line in enumerate(fh):
            if line.split(",", 1)[0].strip().strip('"') == "coords":
                return i + 1
    # Fall back to the single-animal default (scorer, bodyparts, coords).
    return 3


def read_collected_data(path: str | Path):
    """Read a ``CollectedData_*`` annotation file into a wide DataFrame.

    ``.h5`` is read via :func:`pandas.read_hdf` (needs pytables); ``.csv`` via
    :func:`pandas.read_csv` with the header depth detected from the ``coords`` row.
    """
    import pandas as pd

    path = Path(path)
    if path.suffix in (".h5", ".hdf5"):
        return pd.read_hdf(path)
    if path.suffix == ".csv":
        n = _csv_header_rows(path)
        return pd.read_csv(path, header=list(range(n)), index_col=0)
    raise ValueError(f"unsupported annotation file: {path}")


def collected_data_to_long_df(df, *, likelihood: bool = False):
    """Convert a wide CollectedData DataFrame to tidy long form.

    Returns a DataFrame with columns ``[image, individual, bodypart, x, y]``,
    preserving bodypart/individual order. The scorer level is dropped. With
    ``likelihood`` a ``likelihood`` column is added too (NaN where the file has
    none), as in DLC's ``machinelabels`` files.
    """
    import numpy as np
    import pandas as pd

    names = list(df.columns.names)
    coord_name = "coords" if "coords" in names else names[-1]
    bpt_name = "bodyparts" if "bodyparts" in names else names[-2]
    ind_name = "individuals" if "individuals" in names else None

    images = [_image_name(k) for k in df.index]

    # group columns by (individual, bodypart), preserving first-seen order
    groups: dict[tuple[str, str], dict[str, tuple]] = {}
    for col in df.columns:
        fields = dict(zip(names, col, strict=True))
        individual = fields.get(ind_name, SINGLE_INDIVIDUAL) if ind_name else SINGLE_INDIVIDUAL
        bodypart = fields[bpt_name]
        coord = fields[coord_name]
        if coord in ("x", "y", "likelihood"):
            groups.setdefault((individual, bodypart), {})[coord] = col

    n = len(df)
    nan = np.full(n, np.nan)
    parts = []
    for (individual, bodypart), coords in groups.items():
        part = {"image": images, "individual": individual, "bodypart": bodypart,
                "x": df[coords["x"]].to_numpy() if "x" in coords else nan,
                "y": df[coords["y"]].to_numpy() if "y" in coords else nan}
        if likelihood:
            part["likelihood"] = df[coords["likelihood"]].to_numpy() if "likelihood" in coords else nan
        parts.append(pd.DataFrame(part))
    columns = ["image", "individual", "bodypart", "x", "y"] + (["likelihood"] if likelihood else [])
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


def long_df_to_collected_data(long, project, *, scorer: str, dataset: str, likelihood: bool = False):
    """The wide ``CollectedData`` DataFrame napari opens, from long-form labels.

    The inverse of :func:`collected_data_to_long_df`. Columns follow the project's
    markers -- ``scorer/bodyparts/coords``, or ``scorer/individuals/bodyparts/coords``
    for a multi-animal project, whose unique bodyparts sit under the ``single``
    individual -- and the index is DLC's ``("labeled-data", dataset, image)``. Images
    come in sorted order; a marker without a position is NaN. With ``likelihood``
    the coords are ``x, y, likelihood``, taken from ``long["likelihood"]`` -- the
    layout of DLC's ``machinelabels`` files.
    """
    import numpy as np
    import pandas as pd

    cfg = project.config
    coords = ("x", "y", "likelihood") if likelihood else ("x", "y")
    if cfg.multi_animal:
        slots = [(ind, bp) for ind in cfg.individuals for bp in cfg.bodyparts]
        slots += [(SINGLE_INDIVIDUAL, bp) for bp in cfg.unique_bodyparts]
        columns = pd.MultiIndex.from_tuples(
            [(scorer, ind, bp, c) for ind, bp in slots for c in coords],
            names=["scorer", "individuals", "bodyparts", "coords"],
        )
    else:
        slots = [(SINGLE_INDIVIDUAL, bp) for bp in [*cfg.bodyparts, *cfg.unique_bodyparts]]
        columns = pd.MultiIndex.from_tuples(
            [(scorer, bp, c) for _, bp in slots for c in coords],
            names=["scorer", "bodyparts", "coords"],
        )
    images = sorted(dict.fromkeys(long["image"].tolist()))
    row = {name: i for i, name in enumerate(images)}
    width = len(coords)
    col = {slot: width * i for i, slot in enumerate(slots)}
    values = np.full((len(images), len(columns)), np.nan)
    for entry in long[["image", "individual", "bodypart", *coords]].itertuples(index=False):
        image, individual, bodypart, *numbers = entry
        key = (individual if cfg.multi_animal else SINGLE_INDIVIDUAL, bodypart)
        if key in col:
            values[row[image], col[key]:col[key] + width] = numbers
    index = pd.MultiIndex.from_tuples([("labeled-data", dataset, name) for name in images])
    return pd.DataFrame(values, index=index, columns=columns)


def write_collected_data(wide, path: str | Path) -> Path:
    """Write a wide CollectedData-shaped DataFrame to ``path`` (.h5) without a torn file.

    It is written beside the target and moved into place; a CSV of the same name
    that napari may have written is rewritten to match.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".part.h5")
    wide.to_hdf(partial, key="df_with_missing", mode="w")
    partial.replace(path)
    csv = path.with_suffix(".csv")
    if csv.exists():
        wide.to_csv(csv)
    return path


def write_labels_parquet(df, path: str | Path) -> Path:
    """Write a long-format labels DataFrame to Parquet (needs pyarrow), whole and renamed into place."""
    from .contract import write_whole

    return write_whole(path, lambda partial: df.to_parquet(partial, index=False))


def proposals_lock(project, video_id: str):
    """Held while ``video_id``'s ``proposals.parquet`` is read and rewritten (napari-freedlc prunes it too)."""
    from .contract import file_lock

    return file_lock(project.layout.proposals_parquet(video_id))


def read_proposals(project, video_id: str):
    """``video_id``'s proposed positions (original pixels), empty when there are none."""
    import pandas as pd

    path = project.layout.proposals_parquet(video_id)
    if not path.is_file():
        return pd.DataFrame({c: pd.Series(dtype=object if i < 3 else float) for i, c in enumerate(PROPOSAL_COLUMNS)})
    return pd.read_parquet(path)[PROPOSAL_COLUMNS]


def write_proposals(project, video_id: str, proposals) -> Path | None:
    """Write ``video_id``'s proposals; with none left the file is removed. Returns the file, or None.

    napari-freedlc shows them as a layer of their own, apart from the labels, and
    saving that layer accepts them: they are merged into ``labels.parquet`` and the
    images labeled then are dropped from this file.
    """
    path = project.layout.proposals_parquet(video_id)
    if not len(proposals):
        path.unlink(missing_ok=True)
        return None
    return write_labels_parquet(proposals[PROPOSAL_COLUMNS].reset_index(drop=True), path)


def copy_frames(src_dir: str | Path, dest_dir: str | Path, images, *, link: str = "symlink") -> int:
    """Materialize the given frame files from ``src_dir`` into ``dest_dir``.

    ``link`` is ``"symlink"`` (default) or ``"copy"``. Returns the number of
    frames present in ``dest_dir`` afterwards; missing frames are warned about and
    skipped. A frame that already *is* its destination (``src_dir`` being a view
    of ``dest_dir``) is left untouched -- see :func:`~.util.materialize`.
    """
    if link not in ("symlink", "copy"):
        raise ValueError(f"link must be symlink|copy, got {link!r}")
    src_dir, dest_dir = Path(src_dir), Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in images:
        src = src_dir / name
        if not src.is_file():
            log.warning("labeled frame not found: %s", src)
            continue
        materialize(src, dest_dir / name, link)
        count += 1
    return count


def find_collected_data(labeled_dir: str | Path) -> Path | None:
    """Locate the ``CollectedData_*`` file in a ``labeled-data/<video>`` dir (h5 preferred)."""
    labeled_dir = Path(labeled_dir)
    for pattern in ("CollectedData_*.h5", "CollectedData_*.csv"):
        hits = sorted(labeled_dir.glob(pattern))
        if hits:
            return hits[0]
    return None


def ingest_video_annotations(
    project,
    video_id: str,
    collected_data: str | Path,
    frames_dir: str | Path | None,
    *,
    link: str = "symlink",
    write: bool = True,
    scale: tuple[float, float] = (1.0, 1.0),
):
    """Ingest one video's annotations: write ``labels.parquet`` + materialize frames.

    ``frames_dir`` is where the labeled frames currently live (a legacy
    ``labeled-data/<video>`` folder); they are linked or copied into the
    workspace's ``frames/original/`` per ``link``. Pass ``None`` when the frames
    are already there -- labels made on frames the workspace extracted itself --
    and nothing is linked or copied; ``link`` is then unused.

    ``scale`` multiplies ``(x, y)`` before writing, mapping annotation coordinates
    from the frames they were placed on into another pixel space. It defaults to
    ``(1.0, 1.0)`` (identity), which is what ``fdlc annotate`` uses: labels are stored
    as placed, and training converts them to the frame set it uses. A non-identity
    scale writes processed-space labels, as versions before that did.

    Alongside the labels a ``labels.toml`` records which space they are now in
    (``processed`` when a non-identity ``scale`` was applied, else ``original``) and
    the scale itself, so they can later be mapped onto either frame set.

    Returns ``(long_df, n_frames)``, the number of labeled frames present in the
    workspace afterwards.
    """
    long = collected_data_to_long_df(read_collected_data(collected_data))
    scale_x, scale_y = scale
    if (scale_x, scale_y) != (1.0, 1.0):
        long = long.copy()
        long["x"] = long["x"] * scale_x
        long["y"] = long["y"] * scale_y
    images = list(dict.fromkeys(long["image"].tolist()))
    dest_dir = project.layout.frames_dir(video_id, "original")
    if frames_dir is None:
        present = [name for name in images if (dest_dir / name).is_file()]
        if len(present) < len(images):
            log.warning("%d labeled frame(s) of %s have no image in %s",
                        len(images) - len(present), video_id, dest_dir)
        copied = len(present)
    else:
        copied = copy_frames(frames_dir, dest_dir, images, link=link)
    if write:
        write_labels_parquet(long, project.layout.labels_parquet(video_id))
        space = "processed" if (scale_x, scale_y) != (1.0, 1.0) else "original"
        record = LabelsRecord(video_id=video_id, space=space, scale_x=scale_x, scale_y=scale_y)
        write_manifest(project.layout.labels_toml(video_id), record.to_dict())
    return long, copied


def ingest_annotations(project, legacy_root: str | Path, *, link: str = "symlink",
                       write: bool = True) -> dict[str, int]:
    """Ingest every ``labeled-data/<video>`` folder found under ``legacy_root``.

    Returns a mapping of ``video_id -> number of annotated frames``.
    """
    labeled = Path(legacy_root) / "labeled-data"
    summary: dict[str, int] = {}
    if not labeled.is_dir():
        return summary
    for vdir in sorted(p for p in labeled.iterdir() if p.is_dir()):
        collected = find_collected_data(vdir)
        if collected is None:
            continue
        video_id = ids.slugify(vdir.name)
        long, _ = ingest_video_annotations(project, video_id, collected, vdir, link=link, write=write)
        summary[video_id] = len(dict.fromkeys(long["image"].tolist()))
        log.info("ingested %d annotated frames for %s", summary[video_id], video_id)
    return summary
