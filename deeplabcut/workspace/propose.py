#
# FreeDLC workspace layer
#
"""Propose markers for single frames by running a trained model on them (``fdlc propose``).

``extract --from-run`` proposes the positions of an analyze run, so it needs a run on
the whole video. This runs a model on just the frames asked for -- typically the one
on screen in napari, which napari-freedlc's **Label with fdlc** button does -- and
writes the positions as proposals, as ``extract --from-run`` does
(:func:`~.refine.propose_labels`): ``proposals.parquet`` beside ``labels.parquet``,
in original pixels and with their likelihoods, to be checked in napari and accepted
by saving the proposals layer. Frames that already hold labels are skipped, unless
``relabel`` asks for them too (napari's button does: it replaces the frame's markers
with the model's; the saved labels change only when napari saves them).

The model runs on the frame set it was trained on (its card's ``frames``; for a
model that does not say, the processed frames when the video has a processed
counterpart, else the original frames), and the positions are scaled to original
pixels. torch is imported only when a model is run (:func:`run_model`).
"""
from __future__ import annotations

import logging
from pathlib import Path

__all__ = ["resolve_model", "model_frames_kind", "frame_numbers", "run_model", "propose_frames", "serve"]

#: frames run at a time; progress is reported, and proposals written, after each chunk
CHUNK = 8

log = logging.getLogger(__name__)


def resolve_model(project, model_id: str | None = None):
    """The :class:`~.model_bundle.ModelBundle` ``model_id`` of ``project``, or its latest model.

    Raises:
        FileNotFoundError: if the project has no trained model, or not ``model_id``.
    """
    from .model_bundle import ModelBundle

    if model_id is None:
        models = project.models()
        if not models:
            raise FileNotFoundError(f"{project.root} has no trained model yet; train one with `fdlc train`")
        model_id = models[-1]  # ids sort oldest first
    return ModelBundle.from_project(project, model_id)


def model_frames_kind(project, video_id: str, bundle) -> str:
    """The frame set to run ``bundle`` on for ``video_id``: the one it was trained on."""
    kind = getattr(bundle.card, "frames", None)
    if kind in project.layout.VIDEO_KINDS:
        return kind
    return "processed" if project.has_video(video_id, "processed") else "original"


def frame_numbers(images=(), frames=(), *, extracted=None) -> dict[str, int]:
    """``{image name: frame number}`` for extracted frame names and frame numbers.

    A frame number is named as the extracted frame of that number is (``extracted``: the
    names in ``frames/original/``; the width of the number depends on the video's length),
    else ``img<number:04>.png``.

    Raises:
        ValueError: for a name that is not an extracted frame's (``img<number>.png``).
    """
    from .frames import frame_index

    out = {}
    for name in images:
        name = Path(name).name
        number = frame_index(name)
        if number is None:
            raise ValueError(f"{name!r} is not the name of an extracted frame (img<number>.png)")
        out[name] = number
    by_number = {frame_index(name): name for name in (extracted or ())}
    for number in frames:
        out[by_number.get(int(number), f"img{int(number):04d}.png")] = int(number)
    return out


def read_image_list(source: str) -> list[str]:
    """Frame names from a file (``-``: standard input), one per line; blank lines and ``#`` comments skipped."""
    import sys

    text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def run_model(bundle, paths, *, device: str | None = None, runners: dict | None = None):
    """Run ``bundle`` on the images at ``paths``; return long-form poses, ``frame`` = position.

    Needs torch. For a top-down model the detector runs first and its boxes go with
    each image to the pose model, as for a video. ``runners`` keeps the built runners
    between calls (``fdlc propose --serve``), by model and device.
    """
    from .apply import _build_runners, predictions_frame

    key = (bundle.card.model_id, device)
    if runners is not None and key in runners:
        pose_runner, detector_runner = runners[key]
    else:
        pose_runner, detector_runner = _build_runners(
            bundle, snapshot="default", detector_snapshot="default", device=device, batch_size=1,
            max_individuals=None,
        )
        if runners is not None:
            runners[key] = (pose_runner, detector_runner)
    images = [str(p) for p in paths]
    if detector_runner is not None:
        images = list(zip(images, detector_runner.inference(images=images), strict=True))
    return predictions_frame(bundle, pose_runner.inference(images=images))


def propose_frames(
    project,
    video_id: str,
    *,
    images=(),
    frames=(),
    model_id: str | None = None,
    min_likelihood: float | None = None,
    device: str | None = None,
    relabel: bool = False,
    progress=None,
    bundle=None,
    runners: dict | None = None,
    _run=None,
) -> dict:
    """Run a model on some of ``video_id``'s extracted frames and propose its positions.

    ``images`` names the frames (``img0042.png``) and ``frames`` gives their numbers;
    they must be extracted already. A marker below ``min_likelihood`` (default: the
    pcutoff labeled videos are drawn at) is left unplaced. Frames that already hold
    labels are skipped, unless ``relabel``: then they are proposed too, and their labels
    are left as they are. ``_run`` is injected so the orchestration can be tested
    without torch. The frames run :data:`CHUNK` at a time; after each chunk the proposals
    so far are written and ``progress(done, total)`` is called. ``bundle``: the model,
    already loaded (else :func:`resolve_model`); ``runners``: see :func:`run_model`.

    Returns a summary dict: ``model`` (id), ``frames`` (the names asked for),
    ``labeled`` (of those, frames already labeled: skipped, unless ``relabel``),
    ``relabel``, ``placed`` (markers),
    ``min_likelihood`` (the cutoff used), ``target`` (``proposals.parquet``, or None
    when nothing was proposed).

    Raises:
        FileNotFoundError: for a frame that is not extracted, or no trained model.
        ValueError: for a name that is not an extracted frame's.
    """
    from .annotate import labeled_frame_names, migrate_staging
    from .frames import current_frames_dir, extract_frames
    from .refine import DEFAULT_PCUTOFF, propose_labels

    originals = project.layout.frames_dir(video_id, "original")
    extracted = [p.name for p in originals.glob("img*.png")] if frames else ()
    wanted = frame_numbers(images, frames, extracted=extracted)
    if not wanted:
        raise ValueError("name a frame to propose markers for (--image or --frame)")
    missing = [name for name in wanted if not (originals / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{video_id}: {', '.join(missing)} not extracted; add frames with `fdlc extract` first"
        )
    migrate_staging(project, video_id)
    bundle = bundle or resolve_model(project, model_id)
    min_likelihood = DEFAULT_PCUTOFF if min_likelihood is None else min_likelihood
    summary = {"model": bundle.card.model_id, "frames": sorted(wanted), "placed": 0, "target": None,
               "min_likelihood": min_likelihood, "relabel": relabel}
    labeled = labeled_frame_names(project, video_id)
    summary["labeled"] = sorted(set(wanted) & labeled)
    todo = {name: number for name, number in wanted.items() if relabel or name not in labeled}
    if not todo:
        return summary

    kind = model_frames_kind(project, video_id, bundle)
    frames_dir = current_frames_dir(project, video_id, kind)  # processed frames up to date with their video
    if kind == "processed" and not all((frames_dir / name).is_file() for name in todo):
        extract_frames(project, video_id)  # reads the processed frames of the extracted set
    paths = [frames_dir / name for name in todo]
    absent = [p.name for p in paths if not p.is_file()]
    if absent:
        raise FileNotFoundError(f"{video_id}: no {kind} frame {', '.join(absent)} for model {bundle.card.model_id}")

    scale = (1.0, 1.0)
    if kind == "processed":  # positions in processed pixels -> original pixels
        sx, sy = project.annotation_scale(video_id)
        scale = (1.0 / sx, 1.0 / sy)
    log.info("%s: running model %s on %d %s frame(s)", video_id, bundle.card.model_id, len(paths), kind)
    names, numbers = list(todo), list(todo.values())
    placed, target = 0, None
    if progress is not None:
        progress(0, len(paths))
    for start in range(0, len(paths), CHUNK):
        part = slice(start, start + CHUNK)
        if _run is None:
            kept = {} if runners is None else {"runners": runners}
            poses = run_model(bundle, paths[part], device=device, **kept)
        else:
            poses = _run(bundle, paths[part], device=device)
        chunk_numbers = numbers[part]
        poses = poses.assign(frame=poses["frame"].map(lambda position, n=chunk_numbers: n[int(position)]))
        target, n_placed = propose_labels(project, video_id, poses, dict(zip(names[part], chunk_numbers, strict=True)),
                                          scale=scale, min_likelihood=min_likelihood, relabel=relabel)
        placed += n_placed
        if progress is not None:
            progress(min(start + CHUNK, len(paths)), len(paths))
    summary.update(placed=placed, target=str(target))
    return summary


def serve(project, lines, reply, *, device: str | None = None, _run=None) -> int:
    """Answer proposal requests, one JSON object per line, keeping models loaded (``fdlc propose --serve``).

    A request: ``{"video": ..., "images": [...], "pcutoff": 0.6, "model": null, "relabel": true}``
    (``"id"`` is echoed back). Each reply goes to ``reply(dict)``: ``{"progress": [done, total]}``
    while it runs, then ``{"ok": true, "placed": N, "target": ..., "model": ..., "frames": [...]}``
    or ``{"ok": false, "error": ...}``. ``{"quit": true}`` or the end of the input stops.
    Returns the number of requests answered.
    """
    import json

    from .annotate import resolve_video_id

    bundles: dict = {}
    runners: dict = {}
    answered = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError as err:
            reply({"ok": False, "error": f"not a JSON request: {err}"})
            continue
        if request.get("quit"):
            break
        echo = {"id": request["id"]} if "id" in request else {}
        try:
            video_id = resolve_video_id(project, request["video"])
            model_id = request.get("model")
            key = model_id or "latest"
            if key not in bundles or (model_id is None and bundles[key].card.model_id != project.models()[-1]):
                bundles[key] = resolve_model(project, model_id)
            summary = propose_frames(
                project, video_id, images=request.get("images") or (), frames=request.get("frames") or (),
                min_likelihood=request.get("pcutoff"), device=device, relabel=bool(request.get("relabel", True)),
                bundle=bundles[key], runners=runners, _run=_run,
                progress=lambda done, total, echo=echo: reply({**echo, "progress": [done, total]}),
            )
            reply({**echo, "ok": True, "placed": summary["placed"], "target": summary["target"],
                   "model": summary["model"], "frames": summary["frames"], "labeled": summary["labeled"]})
        except (KeyError, FileNotFoundError, ValueError, OSError, ImportError, RuntimeError) as err:
            reply({**echo, "ok": False, "error": f"{type(err).__name__}: {err}" if isinstance(err, KeyError)
                   else str(err)})
        answered += 1
    return answered
