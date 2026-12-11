#
# FreeDLC workspace layer
#
"""Portable model bundles.

A :class:`ModelBundle` is a self-contained directory (``models/<model_id>/``)
holding everything needed to run inference -- a :class:`ModelCard`, the pose
config (``pose.yaml``) and the snapshot(s). Crucially it is *project-optional*:
a bundle can be copied to any machine and run on any video with no surrounding
project. This is the concrete form of the observation that a trained DeepLabCut
model is really just ``pose_config + snapshot``; the bundle makes that explicit
instead of burying the two files under ``dlc-models-pytorch/.../train/``.

The methods that actually build torch runners import the ``deeplabcut``
pose-estimation package lazily, so the workspace layer itself stays importable
without torch installed.
"""
from __future__ import annotations

from pathlib import Path

from . import ids
from .layout import Layout
from .manifest import read_manifest, write_manifest
from .schema import ModelCard
from .util import code_version, materialize

__all__ = ["ModelBundle", "TRAIN_FRAMES", "dataset_train_frames", "import_model"]

#: file in a bundle listing the frames the model was trained on
TRAIN_FRAMES = "train_frames.txt"


def dataset_train_frames(run_dir: Path) -> list[str] | None:
    """The frames (``<video_id>/<image>``) in a training run's training set, if it is still there."""
    import json

    from .coco_export import ANNOTATIONS_DIRNAME, TRAIN_JSON

    path = Path(run_dir) / "dataset" / ANNOTATIONS_DIRNAME / TRAIN_JSON
    if not path.is_file():
        return None
    return [im["file_name"] for im in json.loads(path.read_text())["images"]]


def _portable_pose_config(cfg: dict) -> dict:
    """Return a copy of a pose config with machine-specific absolute paths removed.

    A trained model's ``pytorch_config.yaml`` embeds absolute paths (the source
    project, the config's own location, and the pretrained ``weight_init``
    checkpoints used at training time). None of these are needed to run
    inference, and keeping them would make the bundle non-relocatable -- so they
    are stripped. ``pose_config_path`` is left as the relative ``pose.yaml`` and
    resolved to the bundle's real location at runtime.
    """
    import copy

    cfg = copy.deepcopy(cfg)
    meta = cfg.setdefault("metadata", {})
    meta["project_path"] = ""
    meta["pose_config_path"] = "pose.yaml"
    # weight_init is a training-only concern and carries absolute checkpoint paths.
    train_settings = cfg.get("train_settings")
    if isinstance(train_settings, dict):
        train_settings.pop("weight_init", None)
    return cfg


def _place_snapshot(src: str | Path, dst: Path, link: str) -> None:
    """Copy or symlink a snapshot into the bundle (``link`` is ``copy``|``symlink``)."""
    if link not in ("copy", "symlink"):
        raise ValueError(f"link must be 'copy' or 'symlink', got {link!r}")
    materialize(src, dst, link)


def _write_portable_pose_config(src: str | Path, dst: Path) -> None:
    """Read a pose config, strip absolute paths, and write it to ``dst``."""
    import yaml

    with Path(src).open() as fh:
        cfg = yaml.safe_load(fh) or {}
    with dst.open("w") as fh:
        yaml.safe_dump(_portable_pose_config(cfg), fh, sort_keys=False)


class ModelBundle:
    """A portable trained-model directory."""

    def __init__(self, path: str | Path, card: ModelCard):
        self.path = Path(path)
        self.card = card

    def __repr__(self) -> str:
        return f"ModelBundle(model_id={self.card.model_id!r}, arch={self.card.architecture!r})"

    # -- lifecycle --------------------------------------------------------
    @classmethod
    def open(cls, path: str | Path) -> ModelBundle:
        """Open an existing bundle directory (must contain ``model.toml``)."""
        path = Path(path)
        toml = path / "model.toml"
        if not toml.exists():
            raise FileNotFoundError(f"no model.toml in {path}")
        return cls(path, ModelCard.from_dict(read_manifest(toml)))

    @classmethod
    def create(
        cls,
        dest: str | Path,
        *,
        pose_config_src: str | Path,
        snapshot_src: str | Path,
        architecture: str,
        bodyparts: list[str],
        top_down: bool = False,
        detector_snapshot_src: str | Path | None = None,
        model_id: str | None = None,
        train_run_id: str | None = None,
        metrics: dict | None = None,
        legacy: dict | None = None,
        skeleton: list[list[str]] | None = None,
        frames: str | None = None,
        link: str = "copy",
        exist_ok: bool = False,
    ) -> ModelBundle:
        """Assemble a portable bundle at ``dest`` from a trained model's files.

        Writes a path-stripped copy of the pose config to ``dest/pose.yaml`` and
        places the snapshot into ``dest/snapshots/`` (recorded as the default
        snapshot), optionally a detector snapshot for top-down models, and writes
        ``model.toml``. ``link`` places snapshots by ``copy`` (default) or
        ``symlink`` (useful for large checkpoints). The bundle contains no
        absolute paths, so it can be moved anywhere. Nothing here needs torch.
        """
        dest = Path(dest)
        if (dest / "model.toml").exists() and not exist_ok:
            raise FileExistsError(f"a model bundle already exists at {dest}")
        if top_down and detector_snapshot_src is None:
            raise ValueError("top_down=True requires detector_snapshot_src")

        snapshots = dest / "snapshots"
        snapshots.mkdir(parents=True, exist_ok=True)

        _write_portable_pose_config(pose_config_src, dest / "pose.yaml")
        pose_name = f"pose-{Path(snapshot_src).name}"
        _place_snapshot(snapshot_src, snapshots / pose_name, link)

        detector_name: str | None = None
        if detector_snapshot_src is not None:
            detector_name = f"detector-{Path(detector_snapshot_src).name}"
            _place_snapshot(detector_snapshot_src, snapshots / detector_name, link)

        card = ModelCard(
            model_id=model_id or ids.new_model_id(),
            architecture=architecture,
            bodyparts=list(bodyparts),
            default_snapshot=pose_name,
            top_down=top_down,
            default_detector_snapshot=detector_name,
            train_run_id=train_run_id,
            code_version=code_version(),
            metrics=dict(metrics or {}),
            legacy=dict(legacy or {}),
            skeleton=[list(e) for e in (skeleton or [])],
            frames=frames,
        )
        write_manifest(dest / "model.toml", card.to_dict())
        return cls(dest, card)

    @classmethod
    def from_project(cls, project, model_id: str) -> ModelBundle:
        """Open the bundle stored at ``models/<model_id>/`` inside a project."""
        return cls.open(Layout(project.root).model_dir(model_id))

    @classmethod
    def from_train_dir(
        cls,
        dest: str | Path,
        train_dir: str | Path,
        *,
        model_id: str | None = None,
        train_run_id: str | None = None,
        metrics: dict | None = None,
        legacy: dict | None = None,
        skeleton: list[list[str]] | None = None,
        frames: str | None = None,
        snapshots: str = "all",
        link: str = "copy",
        exist_ok: bool = False,
    ) -> ModelBundle:
        """Harvest a PyTorch ``train`` directory into a portable bundle.

        Reads ``pytorch_config.yaml`` and the ``snapshot-*.pt`` checkpoints,
        picks the default snapshot (best, else highest epoch), and writes
        ``model.toml``. ``snapshots="all"`` brings every checkpoint across;
        ``snapshots="best"`` keeps only the default pose (and detector) snapshot
        -- useful when the training run holds many large checkpoints. ``link``
        places snapshots by ``copy`` (default) or ``symlink``. The resulting
        bundle is path-free and relocatable. Shared by migration and training.
        """
        from . import _snapshots

        train_dir = Path(train_dir)
        pose_config = train_dir / "pytorch_config.yaml"
        if not pose_config.is_file():
            raise FileNotFoundError(f"no pytorch_config.yaml in {train_dir}")
        pose = _snapshots.list_snapshots(train_dir, detector=False)
        if not pose:
            raise FileNotFoundError(f"no pose snapshots in {train_dir}")
        detector = _snapshots.list_snapshots(train_dir, detector=True)

        default_pose = _snapshots.pick_default_snapshot(pose)
        default_det = _snapshots.pick_default_snapshot(detector) if detector else None
        bundle = cls.create(
            dest,
            pose_config_src=pose_config,
            snapshot_src=default_pose,
            architecture=_snapshots.read_net_type(pose_config) or "unknown",
            bodyparts=_snapshots.read_bodyparts(pose_config),
            top_down=bool(detector),
            detector_snapshot_src=default_det,
            model_id=model_id,
            train_run_id=train_run_id,
            metrics=metrics,
            legacy=legacy,
            skeleton=skeleton,
            frames=frames,
            link=link,
            exist_ok=exist_ok,
        )
        if snapshots == "best":
            return bundle
        for src in pose:
            if src != default_pose:
                _place_snapshot(src, bundle.snapshots_dir / f"pose-{src.name}", link)
        for src in detector:
            if src != default_det:
                _place_snapshot(src, bundle.snapshots_dir / f"detector-{src.name}", link)
        return bundle

    # -- paths ------------------------------------------------------------
    @property
    def train_frames_path(self) -> Path:
        """``train_frames.txt``: the frames (``<video_id>/<image>``) this model was trained on."""
        return self.path / TRAIN_FRAMES

    def train_frames(self, project=None) -> list[str] | None:
        """The frames this model was trained on, or ``None`` if that is not known.

        Read from :meth:`train_frames_path`; for a model trained before that file was
        written, from the dataset of its training run in ``project`` (the run the
        card names).
        """
        if self.train_frames_path.is_file():
            lines = (ln.split("#", 1)[0].strip() for ln in self.train_frames_path.read_text().splitlines())
            return [ln for ln in lines if ln]
        if project is not None and self.card.train_run_id:
            return dataset_train_frames(project.layout.run_dir("train", self.card.train_run_id))
        return None

    def write_train_frames(self, frames) -> Path:
        """Record the frames this model was trained on (see :meth:`train_frames`)."""
        names = sorted(frames)
        self.train_frames_path.write_text(
            "# frames this model was trained on, as <video_id>/<image>\n" + "".join(f"{n}\n" for n in names))
        return self.train_frames_path

    @property
    def pose_config_path(self) -> Path:
        return self.path / self.card.pose_config

    def set_metrics(self, metrics: dict) -> None:
        """Record evaluation metrics on the card and persist ``model.toml``."""
        self.card.metrics = dict(metrics)
        write_manifest(self.path / "model.toml", self.card.to_dict())

    @property
    def snapshots_dir(self) -> Path:
        return self.path / "snapshots"

    @property
    def pose_onnx_path(self) -> Path:
        """Path to the pose ONNX model (whether or not it exists yet)."""
        return self.snapshots_dir / (self.card.pose_onnx or "pose.onnx")

    @property
    def has_pose_onnx(self) -> bool:
        return bool(self.card.pose_onnx) and self.pose_onnx_path.exists()

    def export_onnx(self, *, opset: int = 18, dynamic: bool = True) -> Path:
        """Export the default pose model to ``snapshots/pose.onnx`` and record it.

        Requires torch (imported lazily by the exporter). MILESTONE 1: the export
        path is scaffolded and unverified in torch-free environments -- see
        docs/onnx_export.md and onnx_export.export_pose_onnx.
        """
        from .onnx_export import export_pose_onnx

        out = export_pose_onnx(self, self.snapshots_dir / "pose.onnx", opset=opset, dynamic=dynamic)
        self.card.pose_onnx = out.name
        write_manifest(self.path / "model.toml", self.card.to_dict())
        return out

    def snapshot_path(self, which: str = "default") -> Path:
        """Resolve a pose snapshot path.

        ``which`` is ``"default"`` (the card's default) or an explicit filename
        inside ``snapshots/``.
        """
        name = self.card.default_snapshot if which == "default" else which
        p = self.snapshots_dir / name
        if not p.exists():
            raise FileNotFoundError(f"snapshot {name!r} not found in {self.snapshots_dir}")
        return p

    def detector_snapshot_path(self, which: str = "default") -> Path:
        if which == "default":
            name = self.card.default_detector_snapshot
            if name is None:
                raise ValueError("this bundle has no detector snapshot (bottom-up model)")
        else:
            name = which
        p = self.snapshots_dir / name
        if not p.exists():
            raise FileNotFoundError(f"detector snapshot {name!r} not found in {self.snapshots_dir}")
        return p

    # -- runners (lazy torch) --------------------------------------------
    def _read_pose_config(self) -> dict:
        # Lazy import: config reader lives in the pytorch engine.
        from deeplabcut.core.config import read_config_as_dict

        return read_config_as_dict(str(self.pose_config_path))

    def build_pose_runner(
        self,
        *,
        snapshot: str = "default",
        device: str | None = None,
        batch_size: int = 1,
        max_individuals: int | None = None,
        backend: str = "torch",
        **kwargs,
    ):
        """Build a pose inference runner from this bundle.

        ``backend="torch"`` (default) returns DLC's ``InferenceRunner`` (needs
        torch). ``backend="onnx"`` returns an :class:`OnnxRunner` over
        ``pose_onnx_path`` (needs onnxruntime). MILESTONE 1: the ONNX runner is a
        forward-pass session wrapper; wiring its outputs through the decoder to
        match the torch runner's interface is milestone 2 (docs/onnx_export.md).
        """
        if backend == "onnx":
            from .onnx_export import OnnxRunner

            return OnnxRunner(str(self.pose_onnx_path), device=device)
        if backend != "torch":
            raise ValueError(f"backend must be 'torch' or 'onnx', got {backend!r}")

        from deeplabcut.pose_estimation_pytorch import get_pose_inference_runner

        return get_pose_inference_runner(
            model_config=str(self.pose_config_path),
            snapshot_path=str(self.snapshot_path(snapshot)),
            batch_size=batch_size,
            device=device,
            max_individuals=max_individuals,
            **kwargs,
        )

    def build_detector_runner(
        self,
        *,
        snapshot: str = "default",
        device: str | None = None,
        batch_size: int = 1,
        **kwargs,
    ):
        """Build a detector :class:`InferenceRunner` (top-down models only)."""
        from deeplabcut.pose_estimation_pytorch import get_detector_inference_runner

        return get_detector_inference_runner(
            model_config=str(self.pose_config_path),
            snapshot_path=str(self.detector_snapshot_path(snapshot)),
            batch_size=batch_size,
            device=device,
            **kwargs,
        )


def import_model(project, source: str | Path, *, model_id: str | None = None) -> ModelBundle:
    """Copy a model from elsewhere into ``project``'s ``models/``; return the new bundle.

    ``source`` is a bundle directory (``.../models/<model_id>``) or another project's
    root, whose latest model -- or ``model_id`` -- is taken. The bundle is copied whole,
    with linked snapshots read through, so it no longer depends on the source. A model
    trained before bundles listed their training frames gets ``train_frames.txt`` from
    its training run in the source project, so ``train --from-model`` can use it; its
    frames are those of the source's videos, which this project does not have, so a
    model fine-tuned from it trains on this project's labels alone.

    Raises:
        FileNotFoundError: no bundle at ``source``, or no such model in that project.
        FileExistsError: ``project`` already has a model with that id.
        ValueError: the model's bodyparts are not this project's.
    """
    import shutil

    from .project import Project

    source = Path(source).expanduser()
    if source.name == "project.toml":
        source = source.parent
    source_project = None
    if (source / "model.toml").is_file():
        if model_id is not None and model_id != source.name:
            raise ValueError(f"{source} is model {source.name}, not {model_id}")
        bundle = ModelBundle.open(source)
        if source.parent.name == "models" and (source.parent.parent / "project.toml").is_file():
            source_project = Project.open(source.parent.parent)
    elif (source / "project.toml").is_file():
        source_project = Project.open(source)
        models = source_project.models()
        if not models:
            raise FileNotFoundError(f"{source} has no models")
        model_id = model_id or models[-1]  # ids sort oldest first
        if model_id not in models:
            raise FileNotFoundError(f"{source} has no model {model_id} (it has: {', '.join(models)})")
        bundle = ModelBundle.from_project(source_project, model_id)
    else:
        raise FileNotFoundError(f"{source} is neither a model bundle (model.toml) nor a project (project.toml)")

    wanted = list(project.config.bodyparts)
    if list(bundle.card.bodyparts) != wanted:
        raise ValueError(f"model {bundle.card.model_id} labels {', '.join(bundle.card.bodyparts)}; "
                         f"this project labels {', '.join(wanted)}")
    dest = Layout(project.root).model_dir(bundle.card.model_id)
    if dest.exists():
        raise FileExistsError(f"this project already has model {bundle.card.model_id} ({dest})")

    partial = dest.with_name(f".{dest.name}.part")
    shutil.rmtree(partial, ignore_errors=True)
    try:
        shutil.copytree(bundle.path, partial, symlinks=False)  # snapshots linked into runs are read through
        copied = ModelBundle.open(partial)
        if not copied.train_frames_path.is_file():
            frames = bundle.train_frames(source_project)
            if frames is not None:
                copied.write_train_frames(frames)
        partial.rename(dest)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return ModelBundle.open(dest)
