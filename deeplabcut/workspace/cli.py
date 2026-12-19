#
# FreeDLC workspace layer
#
"""``fdlc`` -- a command-line interface over the workspace.

Thin wrappers around the workspace API: ``create``, ``list``,
``export-skeleton``, ``migrate``, ``info``, ``models``, ``add-video``, ``videos``,
``extract``, ``annotate``, ``apply``, ``import``,
``label``, ``track``, ``export``, ``train``, ``evaluate``, ``completion``. Uses only argparse (no
extra dependencies), and each handler calls a single workspace function, so
parsing and dispatch are testable without torch; the
torch-backed commands (apply/train/evaluate) simply call their (lazily
torch-importing) workspace functions.

``create`` and ``migrate`` are the two ways to obtain a project: the former builds
one from scratch, the latter converts a legacy DeepLabCut tree.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import shutil
import sys
from pathlib import Path

from . import skeleton_lib
from .apply import (
    apply_to_videos,
    beside_video_path,
    check_run_outputs,
    check_scale,
    collect_videos,
    labeled_video_path,
    read_fdlc_display,
    read_fdlc_sidecar,
    sidecar_for_parquet,
)
from .compare import DEFAULT_FAR, DEFAULT_PCK
from .evaluate import evaluate_model
from .layout import Layout
from .migrate import migrate_project
from .model_bundle import ModelBundle
from .project import Project
from .train import TrainConfig, WorkspaceTrainBackend, train_model
from .util import files_log, shown

__all__ = ["main", "build_parser"]


def _parse_skeleton(
    tokens: list[str], bodyparts: list[str], unique_bodyparts: list[str]
) -> list[list[str]]:
    """Parse ``A,B`` command-line tokens into validated ``[a, b]`` skeleton edges.

    Edges may reference any declared part (``bodyparts`` or ``unique_bodyparts``);
    naming a part that was never declared is almost always a typo, so it is
    rejected here rather than silently producing edges that never render. This
    check lives in the CLI, not in :class:`~deeplabcut.workspace.schema.ProjectConfig`,
    so that migrating a legacy project with a stale ``skeleton`` keeps working.

    Raises:
        ValueError: if a token is not a comma-separated pair, or names an
            undeclared bodypart.
    """
    known = set(bodyparts) | set(unique_bodyparts)
    edges: list[list[str]] = []
    for token in tokens:
        pair = [part.strip() for part in token.split(",")]
        if len(pair) != 2 or not all(pair):
            raise ValueError(
                f"skeleton edge {token!r} must be two bodyparts separated by a comma, e.g. snout,tailbase"
            )
        undeclared = [part for part in pair if part not in known]
        if undeclared:
            raise ValueError(f"skeleton edge {token!r} names undeclared bodypart(s): {', '.join(undeclared)}")
        edges.append(pair)
    return edges


def cmd_create(args) -> int:
    if args.individuals and not args.multi_animal:
        print("--individuals requires --multi-animal")
        return 2
    if args.skeleton_config and (args.bodyparts or args.skeleton):
        print("--skeleton-config supplies the markers and edges; drop --bodyparts / --skeleton")
        return 2
    if not args.skeleton_config and not args.bodyparts:
        print("one of --bodyparts or --skeleton-config is required")
        return 2
    try:
        if args.skeleton_config:
            rig = skeleton_lib.resolve_skeleton(args.skeleton_config)
            bodyparts = [str(b) for b in rig["body_parts"]]
            skeleton = [list(edge) for edge in (rig.get("skeleton") or {}).get("edges") or []]
        else:
            bodyparts = args.bodyparts
            skeleton = _parse_skeleton(args.skeleton, args.bodyparts, args.unique_bodyparts)
        project = Project.create(
            args.root,
            task=args.task,
            bodyparts=bodyparts,
            experimenters=args.experimenters,
            multi_animal=args.multi_animal,
            individuals=args.individuals,
            unique_bodyparts=args.unique_bodyparts,
            skeleton=skeleton,
            exist_ok=args.exist_ok,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as err:  # bad input -> a message, not a traceback
        print(err)
        return 2
    config = project.config
    print(f"created -> {project.root}")
    print(f"  task: {config.task}  bodyparts: {len(config.bodyparts)}  skeleton: {len(config.skeleton)} edge(s)")
    if args.skeleton_config:
        print(f"  skeleton config: {rig.get('name') or args.skeleton_config}")
    if config.multi_animal:
        print(f"  individuals: {', '.join(config.individuals) or '-'}")
    return 0


def cmd_background(args) -> int:
    from .background import make_plates

    project = _open_project(args.project)
    try:
        folder = make_plates(project, args.name, kind=args.frames, samples=args.samples, videos=args.videos or None)
    except ValueError as err:
        print(err)
        return 2
    from .manifest import read_manifest

    record = read_manifest(folder / "background.toml")
    print(f"plates of {len(record['videos'])} video(s) ({args.frames} frames): {folder}")
    for line in record.get("skipped", []):
        print(f"  skipped {line}")
    print(f"use them with: fdlc preprocess --config triplet --underlay {folder} <dir>")
    return 0


def cmd_list_preprocess(args) -> int:
    from .preprocess import available_configs, describe, load_config

    if args.name:
        try:
            config = load_config(args.name)
        except (FileNotFoundError, ValueError) as err:
            print(err)
            return 2
        print(f"{config.name}: {config.description}" if config.description else config.name)
        print(f"  {describe(config)}")
        return 0
    found = available_configs()
    if getattr(args, "json", False):
        print(json.dumps([{"name": name, "label": label, "path": str(path)} for name, label, path in found], indent=1))
        return 0
    if not found:
        print("no preprocess configs")
        return 0
    width = max(len(name) for name, _, _ in found)
    for name, label, path in found:
        print(f"{name:<{width}}  {label:<7}  {path}")
    return 0


def cmd_preprocess(args) -> int:
    from .preprocess import available_configs, describe, load_config, plan_jobs, run_job, save_config

    if args.config is None:
        names = ", ".join(name for name, _, _ in available_configs()) or "(none)"
        print(f"say which configuration to use: --config NAME (available: {names}; see `fdlc list preprocess`)")
        return 2
    try:
        config = load_config(args.config).with_changes(
            size=args.size, fps=args.fps, crf=args.crf, preset=args.preset, scale_flags=args.scale_flags,
            raw_only=True if args.raw_only else None, channels=args.channels, invert=args.invert, levels=args.levels,
            stabilize=args.stabilize, frame_log=args.frame_log, floor_max=args.floor_max, animal_diff=args.animal_diff,
            underlay=None if args.underlay is None else (str(Path(args.underlay).expanduser().resolve())
                                                          if args.underlay else ""))
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    if args.save_config:
        try:
            path = save_config(config, args.save_config)
        except ValueError as err:
            print(err)
            return 2
        print(f"saved config {args.save_config}: {path}")
    if args.root is None:
        if args.save_config:
            return 0
        print("say which folder to preprocess: fdlc preprocess --config NAME DIR")
        return 2
    root = Path(args.root)
    if not root.is_dir():
        print(f"not a folder: {root}")
        return 2
    if config.underlay:  # fail before any encoding, not in every job
        from .background import load_plates

        try:
            load_plates(config.underlay)
        except FileNotFoundError as err:
            print(err)
            return 2
    jobs = plan_jobs(root, config, other_configs=[name for name, _, _ in available_configs()])
    print(f"config {config.name}: {describe(config)}")
    todo = [job for job in jobs if args.overwrite or not job.done]
    for job in jobs:
        if job not in todo:
            print(f"skip (exists): {job.output}")
    if args.dry_run:
        for job in todo:
            verb = "would overwrite" if job.done else "would encode"
            print(f"{verb} ({'raw' if job.raw else 'container'}): {job.source} -> {job.output}")
        print(f"dry run: {len(todo)} to encode, {len(jobs) - len(todo)} already done")
        return 0
    if args.jobs < 1:
        print(f"--jobs must be at least 1, got {args.jobs}")
        return 2
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"{tool} is not installed or not on PATH")
            return 2

    def encode(job):
        # ffmpeg's progress line only when one video is encoded at a time
        return run_job(job, config, check_frames=not args.no_check, stats=args.jobs == 1)

    ok = failed = 0
    if args.jobs == 1:
        for i, job in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {job.source} -> {job.output}", flush=True)
            success, message = encode(job)
            print(f"  {message}", flush=True)
            ok, failed = ok + success, failed + (not success)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        print(f"encoding {len(todo)} video(s), {args.jobs} at a time", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(encode, job): job for job in todo}
            for i, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                success, message = future.result()
                print(f"[{i}/{len(todo)}] {job.output}: {message}", flush=True)
                ok, failed = ok + success, failed + (not success)
    print(f"done: {ok} encoded, {len(jobs) - len(todo)} skipped, {failed} failed or to check")
    return 0 if failed == 0 else 1


def cmd_list_skeletons(args) -> int:
    if not args.name and getattr(args, "json", False):
        print(json.dumps(list(skeleton_lib.available_skeletons()), indent=1))
        return 0
    if not args.name:
        names = skeleton_lib.available_skeletons()
        print("\n".join(names) if names else "no skeleton configs bundled")
        return 0
    try:
        config = skeleton_lib.load_skeleton(args.name)
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    pose = config.get("pose") or {}
    segments = pose.get("segments") or []
    edges = (config.get("skeleton") or {}).get("edges") or []
    print(f"{config['name']} -- {config.get('description', '')}")
    print(f"  markers: {len(config['body_parts'])}  edges: {len(edges)}  segments: {len(segments)}")
    if segments:
        print(f"  root: {(pose.get('kinematics') or {}).get('root') or '-'}")
        for segment in segments:
            parent = segment.get("parent") or "-"
            print(f"    {segment['name']:<10} parent={parent:<10} {', '.join(segment['markers'])}")
    return 0


def cmd_export_skeleton(args) -> int:
    try:
        project = _open_project(args.project)
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    if not project.config.skeleton:
        print(f"project has no skeleton edges to export: {project.layout.project_toml}")
        return 2
    segments_from = None
    try:
        if args.segments_from:
            segments_from = skeleton_lib.load_skeleton(args.segments_from)
        elif not args.no_segments:
            # A project created from a library rig exports back as a complete one.
            segments_from = skeleton_lib.matching_library_config(
                project.config.bodyparts, project.config.skeleton
            )
        config = skeleton_lib.config_from_project(
            project,
            name=args.name or project.config.task,
            description=args.description,
            segments_from=segments_from,
        )
        path = skeleton_lib.write_config(config, args.out)
    except (FileNotFoundError, ValueError, OSError) as err:
        print(err)
        return 2
    n_segments = len((config.get("pose") or {}).get("segments") or [])
    print(f"exported -> {path}")
    print(f"  markers: {len(config['body_parts'])}  edges: {len(config['skeleton']['edges'])}  "
          f"segments: {n_segments}")
    if not n_segments:
        print("  no kinematic tree: add [[pose.segments]] by hand, or re-run with --segments-from NAME")
    return 0


#: default epochs when continuing a model (`train --from-model`)
FINE_TUNE_EPOCHS = 50


class CommandError(Exception):
    """A project or model named on the command line (or implied by the cwd) cannot be used.

    It does not exist, or its project.toml is invalid. ``main`` prints the message.
    """


#: help text of every project argument that may be left out
PROJECT_HELP = ("project root or its project.toml (default: the project the current directory is in, "
                "found by looking upwards)")


def _project_option(p) -> None:
    """-p/--project beside a command's optional project word (the lexicon's context option); main() puts
    it into args.project."""
    p.add_argument("-p", "--project", dest="project_opt", default=None, metavar="PROJECT", help=PROJECT_HELP)


class _CountAction(argparse.Action):
    """--count N, and -n N as its old spelling: -n is the lexicon's dry run (cli-lexicon), so it warns."""

    def __call__(self, parser, namespace, values, option_string=None):
        if option_string == "-n":
            print("fdlc: -n as a count is the old spelling: use --count (-n will be the dry run)", file=sys.stderr)
        setattr(namespace, self.dest, values)


def _is_project(path) -> bool:
    """True if ``path`` is a project root or its ``project.toml``."""
    path = Path(path)
    return (path / "project.toml").is_file() or (path.name == "project.toml" and path.is_file())


def _open_project(project_arg: str | None, *, legacy_ok: bool = False):
    """The project named by a CLI argument, or, when it is left out, the one around the cwd."""
    try:
        if project_arg is None:
            return Project.find(Path.cwd(), legacy_ok=legacy_ok)
        root = Path(project_arg)
        if root.name == "project.toml":
            root = root.parent
        return Project.open(root, legacy_ok=legacy_ok)
    except (FileNotFoundError, ValueError) as err:  # ValueError: an invalid project.toml
        raise CommandError(str(err)) from err


def _open_bundle(project, model_id: str):
    """The model bundle ``model_id`` of ``project``, naming the project's models when it is not there."""
    try:
        return ModelBundle.from_project(project, model_id)
    except FileNotFoundError as err:
        have = ", ".join(project.models()) or "none yet"
        raise CommandError(f"{err}\nmodels in {project.root}: {have}") from err


def _project_flag(args) -> str:
    """`` --project <p>`` for a printed command, or nothing when it was found from the cwd."""
    return f" --project {args.project}" if getattr(args, "project", None) else ""


def _extract_one(args_tuple):
    """Worker: extract one video in its own process. Returns (video_id, count_or_error)."""
    project_root, video_id, n, mode, overwrite, sample_stride, match_original = args_tuple
    from .frames import extract_frames
    from .project import Project

    try:
        project = Project.open(project_root)
        written = extract_frames(
            project, video_id, n=n, mode=mode, overwrite=overwrite, sample_stride=sample_stride,
            match_original=match_original,
        )
        return (video_id, len(written), None)
    except (FileNotFoundError, ValueError, OSError) as err:
        return (video_id, None, str(err))


def _picked(stats, label: str, frames, qualify: int) -> str:
    """``"3 unsure (of 120, showing 0-2)"``: how many frames were added, of how many, showing what."""
    if not frames:
        return f"0 {label} (of {qualify})"
    counts = stats.loc[list(frames), "shown"]
    low, high = counts.min(), counts.max()
    return f"{len(frames)} {label} (of {qualify}, showing {low if low == high else f'{low}-{high}'})"


def _extract_from_run(args) -> int:
    """Add frames an analyze run's model was least and most sure of, with its positions proposed."""
    import pandas as pd

    from . import refine
    from .annotate import resolve_video_id
    from .frames import add_frames, extracted_indices, frame_index, resolve_media
    from .project import _probe_video

    if args.overwrite or args.match_original:
        print("--from-run adds frames to the existing sets; it cannot be combined with "
              "--overwrite or --match-original")
        return 2
    n_best = args.best if args.best is not None else args.n // 2
    if not 0 <= n_best <= args.n:
        print(f"--best must be between 0 and --count ({args.n}), got {n_best}")
        return 2
    if args.no_propose and args.propose_all:
        print("give --no-propose or --propose-all, not both")
        return 2
    try:
        project = _open_project(args.project)
        run = refine.resolve_run(project, args.from_run)
        only = resolve_video_id(project, args.video) if args.video else None
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    poses = refine.run_poses(project, run)
    if not poses:
        print(f"no poses found for run {run.run_id} ({run.dir})")
        return 2

    pcutoff = args.pcutoff if args.pcutoff is not None else refine.run_pcutoff(run)
    n_markers = len(project.config.bodyparts) + len(project.config.unique_bodyparts)
    max_shown = args.max_shown if args.max_shown is not None else n_markers // 3
    n_low = args.n - n_best
    print(f"run {run.run_id}, pcutoff {pcutoff:g}: per video, up to {n_low} frame(s) showing at most "
          f"{max_shown} of {n_markers} marker(s) and {n_best} showing the most")

    added, failures, matched, touched = 0, 0, set(), []
    for video, pose in poses:
        vid, kind = refine.match_video(project, video) if video is not None else (None, None)
        if vid is None:
            if only is None:  # with a video given, the others do not matter
                print(f"{video or pose}: no registered video matches; skipped")
                failures += 1
            continue
        matched.add(vid)
        if only is not None and vid != only:
            continue
        df = pd.read_parquet(pose)
        stats = refine.frame_stats(df, pcutoff)
        have = extracted_indices(project, vid)
        low, n_qualify = refine.pick_low_confidence(stats, n_low, max_shown=max_shown, exclude=have)
        best, n_top = refine.pick_confident(stats, n_best, exclude=have | set(low))
        try:
            written = add_frames(project, vid, low + best)
        except (FileNotFoundError, ValueError, OSError) as err:
            print(f"{vid}: {err}")
            failures += 1
            continue
        names = {p.name: frame_index(p.name) for p in written}
        got_low = [f for f in names.values() if f in set(low)]
        got_best = [f for f in names.values() if f not in set(low)]
        print(f"{vid}: added {_picked(stats, 'unsure', got_low, n_qualify)} and "
              f"{_picked(stats, 'confident', got_best, n_top)} -> {project.layout.frames_dir(vid, 'original')}")
        added += len(written)
        if written:
            touched.append(vid)
        if not written or args.no_propose:
            continue

        size = refine.video_size(project, vid, video, kind)
        rec = project.video_record(vid, "original")
        original = (rec.width, rec.height) if rec.width and rec.height else None
        if original is None:
            with contextlib.suppress(FileNotFoundError):
                width, height, _, _ = _probe_video(resolve_media(project, vid, "original"))
                original = (width, height) if width and height else None
        if size is None or original is None:
            print(f"  the size of {video} or of the original is unknown; no markers proposed")
            continue
        scale = (original[0] / size[0], original[1] / size[1])
        try:
            target, placed = refine.propose_labels(
                project, vid, df, names, scale=scale, min_likelihood=0.0 if args.propose_all else pcutoff)
        except (ValueError, OSError, ImportError) as err:  # ImportError: no pyarrow for the .parquet
            print(f"  no markers proposed: {err}")
            failures += 1
            continue
        print(f"  proposed {placed} marker(s) -> {target}")

    if only is not None and only not in matched:
        print(f"run {run.run_id} has no poses for {only}")
        return 2
    print(f"done: {added} frame(s) added to {len(touched)} video(s)")
    if touched:
        print(f"label them with `fdlc annotate <video>{_project_flag(args)}` (e.g. {touched[0]})")
        if not args.no_propose:
            print("in napari the proposals are their own layer (<video> proposals, drawn as x): "
                  "correct them there and save that layer to add them to your labels")
    return 2 if failures else 0


def cmd_extract(args) -> int:
    from .annotate import resolve_video_id
    from .frames import extract_frames

    if args.from_run:
        if args.all and args.video:
            print("give a video or --all, not both")
            return 2
        return _extract_from_run(args)
    if (args.max_shown is not None or args.pcutoff is not None or args.best is not None
            or args.no_propose or args.propose_all):
        print("--max-shown, --pcutoff, --best, --no-propose and --propose-all only apply with --from-run")
        return 2
    if args.all and args.video:
        print("give a video or --all, not both")
        return 2
    if not args.all and not args.video:
        print("give a video id/path, or --all to extract from every registered video")
        return 2
    if args.match_original and args.overwrite:
        print("--match-original keeps the selected frames and --overwrite replaces them; give one")
        return 2

    try:
        project = _open_project(args.project)
        video_ids = project.videos("original") if args.all else [resolve_video_id(project, args.video)]
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2

    if not video_ids:
        print("no registered videos to extract from; run `fdlc add-video` first")
        return 2
    if args.all and args.match_original:
        # nothing to match for a video without a processed counterpart
        unpaired = [v for v in video_ids if not project.has_video(v, "processed")]
        video_ids = [v for v in video_ids if v not in unpaired]
        if unpaired:
            print(f"skipping {len(unpaired)} video(s) with no processed video (e.g. {unpaired[0]})")
        if not video_ids:
            print("no video has a processed video to match; see `fdlc videos --register`")
            return 2
    done = "matched to the original" if args.match_original else "extracted"

    jobs = max(1, args.jobs)
    failures = 0

    if jobs > 1 and len(video_ids) > 1:
        # one process per video: videos are independent (separate files/decoders),
        # so this scales cleanly; parallelising within a single video would not.
        import concurrent.futures as cf

        root = str(project.layout.root)
        work = [(root, v, args.n, args.mode, args.overwrite, args.sample_stride, args.match_original)
                for v in video_ids]
        with cf.ProcessPoolExecutor(max_workers=min(jobs, len(video_ids))) as pool:
            for video_id, count, err in pool.map(_extract_one, work):
                if err is not None:
                    print(f"{video_id}: {err}")
                    failures += 1
                else:
                    print(f"{video_id}: {done} {count} frame(s)")
    else:
        for video_id in video_ids:
            try:
                written = extract_frames(
                    project, video_id, n=args.n, mode=args.mode,
                    overwrite=args.overwrite, sample_stride=args.sample_stride,
                    match_original=args.match_original,
                )
            except (FileNotFoundError, ValueError, OSError) as err:
                print(f"{video_id}: {err}")
                failures += 1
                continue
            kind = "processed" if args.match_original else "original"
            print(f"{video_id}: {done} {len(written)} frame(s) -> {project.layout.frames_dir(video_id, kind)}")

    if args.all:
        print(f"done: {len(video_ids) - failures}/{len(video_ids)} video(s), mode: {args.mode}, jobs: {jobs}")
    return 2 if failures else 0


def cmd_annotate(args) -> int:
    try:
        project = _open_project(args.project)
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    from .annotate import annotate_video

    try:
        video_id = annotate_video(project, args.video, n=args.n, mode=args.mode)
    except (FileNotFoundError, ValueError, OSError) as err:
        print(err)
        return 2
    except ImportError as err:
        print(f"cannot open the annotator ({err}); install napari-freedlc (see the README's Install section)")
        return 2
    labels = project.layout.labels_parquet(video_id)
    if labels.is_file():
        print(f"annotated {video_id} -> {labels}")
    else:
        print(f"annotator closed for {video_id}; no labels were saved")
    return 0


def _levels_arg(text: str) -> list[float]:
    """``--levels BLACK,WHITE,GAMMA,LIFT`` as four numbers (checked with the rest of the configuration)."""
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not four numbers BLACK,WHITE,GAMMA,LIFT") from None
    if len(values) != 4:
        raise argparse.ArgumentTypeError(f"{text!r} is not four numbers BLACK,WHITE,GAMMA,LIFT")
    return values


def cmd_propose(args) -> int:
    try:
        project = _open_project(args.project)
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    from .annotate import resolve_video_id
    from .propose import propose_frames, read_image_list, serve

    if args.serve:
        import json

        def reply(message: dict) -> None:
            print(json.dumps(message), flush=True)

        reply({"ready": True, "contract": _contract_version()})
        serve(project, sys.stdin, reply, device=args.device)
        return 0
    if not args.video:
        print("name the video (or run --serve)")
        return 2

    def progress(done: int, total: int) -> None:
        print(f"progress {done}/{total}", flush=True)

    try:
        images = list(args.images or ())
        if args.images_from:
            images += read_image_list(args.images_from)
        video_id = resolve_video_id(project, args.video)
        summary = propose_frames(
            project, video_id, images=images, frames=args.frames or (), model_id=args.model_id,
            min_likelihood=0.0 if args.propose_all else args.pcutoff, device=args.device,
            relabel=args.relabel, progress=progress,
        )
    except (FileNotFoundError, ValueError, OSError) as err:
        print(err)
        return 2
    except ImportError as err:  # torch, or pyarrow
        print(f"cannot run the model: {err}")
        return 2
    if summary["labeled"] and not summary["relabel"]:
        print(f"{video_id}: {', '.join(summary['labeled'])} already labeled; proposals are for unlabeled frames "
              "(--relabel proposes for them too)")
    if summary["target"] is not None:
        todo = [name for name in summary["frames"] if summary["relabel"] or name not in summary["labeled"]]
        line = (f"{video_id}: model {summary['model']} proposed {summary['placed']} marker(s) on "
                f"{_frames_text(todo)} -> {summary['target']}")
        if not summary["placed"]:
            line += f"; none reached the pcutoff {summary['min_likelihood']:g} (--all places every marker)"
        print(line)
    return 0


def _contract_version() -> int:
    from .contract import CONTRACT_VERSION

    return CONTRACT_VERSION


def cmd_display(args) -> int:
    """Show the ``[display]`` table, or set its default marker size (napari-freedlc's Point size)."""
    try:
        project = _open_project(args.project)
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    display = dict(project.config.display)
    if args.dotsize is not None:
        if not args.dotsize > 0:
            print(f"--dotsize is a diameter in pixels above 0, got {args.dotsize:g}")
            return 2
        size = int(args.dotsize) if float(args.dotsize).is_integer() else float(args.dotsize)
        display["dotsize"] = size
        project.config.display = display
        project.save_config()
        print(f"{project.layout.project_toml}: [display] dotsize = {size}")
        return 0
    style = project.config.style
    print(f"dotsize {style.dotsize if style.dotsize is not None else 'unset'}, "
          f"colormap {style.colormap or 'unset'}; {len(style.colors)} marker color(s), {len(style.sizes)} size(s)")
    return 0


def cmd_completion(args) -> int:
    """Print the shell completion script (see :mod:`.completion`); ``fdlc install completion`` installs it.
    ``fdlc completion install`` is the old form of that: it still works, with a note, until the release after
    next."""
    from .completion import completion_script

    if args.shell != "install":
        sys.stdout.write(completion_script(build_parser(), args.shell))
        return 0
    print("fdlc: `fdlc completion install` is now `fdlc install completion`", file=sys.stderr)
    return cmd_install(args)


def cmd_install(args) -> int:
    """`fdlc install completion [--shell S] [--dry-run]`: tab completion where the shell finds it."""
    from .completion import install

    try:
        lines = install(build_parser(), args.install_shell, dry_run=args.dry_run)
    except (ValueError, OSError) as err:
        raise CommandError(str(err)) from err
    for line in lines:
        print(line)
    return 0


def cmd_help(args) -> int:
    """`fdlc help [topic]`: the commands, or one command's help."""
    if args.topic:
        try:
            return main([args.topic, "--help"])
        except SystemExit as err:   # argparse ends --help with SystemExit(0), a wrong topic with 2
            return int(err.code or 0)
    build_parser().print_help()
    return 0


def cmd_doctor(args) -> int:
    """`fdlc doctor`: what FreeDLC needs, one line each (cli-lexicon's report: ok / warn / FAIL)."""
    import importlib.util
    import shutil

    from cli_lexicon.report import Report

    from .util import code_version

    r = Report(as_json=args.json)
    if not args.json:
        print(f"FreeDLC {code_version() or 'unknown'} ({Path(__file__).resolve().parent.parent})")
    r("ok" if sys.version_info >= (3, 11) else "fail", f"Python {sys.version.split()[0]}", sys.executable)
    for mod, need in (("numpy", True), ("pandas", True), ("pyarrow", True), ("cv2", True), ("torch", True),
                      ("napari", False), ("tomli_w", True)):
        if importlib.util.find_spec(mod) is None:
            r("fail" if need else "warn", mod, "not installed" + ("" if need else " (fdlc annotate needs it)"))
            continue
        try:
            m = __import__(mod)
            r("ok", mod, str(getattr(m, "__version__", "")))
        except Exception as err:  # noqa: BLE001 - a broken install
            r("fail" if need else "warn", mod, f"does not import ({type(err).__name__}: {err})")
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch
            if torch.cuda.is_available():
                r("ok", "GPU", ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())))
            else:
                r("info", "GPU", "none that PyTorch can use: training and apply run on the CPU")
        except Exception as err:  # noqa: BLE001
            r("warn", "GPU", f"PyTorch could not ask ({type(err).__name__})")
    ff = shutil.which("ffmpeg")
    r("ok" if ff else "warn", "ffmpeg", ff or "not on PATH: preprocess and label need it")
    from cli_lexicon import completion as lc

    found = [lc.targets("fdlc", sh) for sh in lc.SHELLS if lc.targets("fdlc", sh).is_file()]
    if not found:
        r("warn", "tab completion", "not installed: fdlc install completion")
    for path in found:
        st = lc.stamp(path)
        made = st[1] if st else None
        r("ok" if made == (code_version() or "unknown") else "warn", "tab completion",
          f"{path}" + ("" if made == (code_version() or "unknown") else
                       f" was made by FreeDLC {made or 'before the lexicon'}: fdlc install completion"))
    try:
        project = _open_project(args.project)
        r("ok", "project", str(project.layout.project_toml))
    except (FileNotFoundError, ValueError, SystemExit, CommandError):
        r("info", "project", "none here (pass --project, or run inside a project)")
    return r.finish(f"FreeDLC {code_version() or 'unknown'}")


def cmd_version(args) -> int:
    """FreeDLC's version, and what napari-freedlc may rely on (the annotation contract)."""
    from .contract import CONTRACT_VERSION, FEATURES
    from .util import code_version

    info = {"freedlc": code_version() or "unknown", "contract": CONTRACT_VERSION, "features": list(FEATURES),
            "python": sys.executable}
    if args.json:
        print(json.dumps(info))
    else:
        print(f"FreeDLC {info['freedlc']}, annotation contract {CONTRACT_VERSION} ({sys.executable})")
    return 0


def cmd_migrate(args) -> int:
    project = migrate_project(
        args.legacy_root,
        args.dest,
        link=args.link,
        include_videos=not args.no_videos,
        include_models=not args.no_models,
        include_annotations=not args.no_annotations,
    )
    print(f"migrated -> {project.root}")
    print(f"  videos: {len(project.videos())}  "
          f"annotated: {len(project.annotated_videos())}  "
          f"models: {len(project.models())}")
    return 0


def cmd_upgrade(args) -> int:
    """Convert a project to the current layout: lists the moves first; ``--yes`` makes them."""
    from .upgrade import apply_upgrade, plan_upgrade

    project = _open_project(args.project, legacy_ok=True)
    plan = plan_upgrade(project)
    if not plan.folders and not plan.problems:
        print(f"{project.root} is up to date")
        return 0
    for src, dst in plan.moves:
        print(f"  {src.relative_to(project.root)} -> {dst.relative_to(project.root)}")
    if plan.problems:
        print("cannot upgrade; nothing was moved:")
        for problem in plan.problems:
            print(f"  ! {problem}")
        return 2
    if not args.yes or args.dry_run:
        print(f"nothing moved yet: add --yes to move the files of {plan.n_videos} video(s) into "
              "sources/videos/<kind>/<id>.<ext> and <id>.toml")
        return 0
    left = apply_upgrade(plan)
    print(f"upgraded {project.root}: {plan.n_videos} video(s), {len(plan.moves)} file(s) moved")
    for folder in left:
        print(f"  ! {folder} still holds files and was left in place")
    return 0


def cmd_info(args) -> int:
    project = _open_project(args.project)
    c = project.config
    if args.json:
        runs = {kind: len(project.runs(kind)) for kind in ("train", "evaluate", "analyze")}
        print(json.dumps({"project": str(project.layout.project_toml.parent), "task": c.task,
                          "experimenters": list(c.experimenters), "bodyparts": list(c.bodyparts),
                          "multi_animal": c.multi_animal, "individuals": list(c.individuals or []),
                          "videos": len(project.videos()), "annotated": len(project.annotated_videos()),
                          "models": len(project.models()), "runs": runs}, indent=1))
        return 0
    print(f"task:          {c.task}")
    print(f"experimenters: {', '.join(c.experimenters) or '-'}")
    print(f"bodyparts:     {', '.join(c.bodyparts)}")
    print(f"multi_animal:  {c.multi_animal}")
    if c.individuals:
        print(f"individuals:   {', '.join(c.individuals)}")
    print(f"videos:        {len(project.videos())} ({len(project.annotated_videos())} annotated)")
    print(f"models:        {len(project.models())}")
    for kind in ("train", "evaluate", "analyze"):
        n = len(project.runs(kind))
        if n:
            print(f"runs/{kind}:  {n}")
    return 0


def cmd_models(args) -> int:
    try:
        project = _open_project(args.project)
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    if args.import_source is not None:
        from .model_bundle import import_model

        try:
            bundle = import_model(project, args.import_source, model_id=args.model_id)
        except (FileNotFoundError, FileExistsError, ValueError, OSError) as err:
            print(err)
            return 2
        frames = bundle.train_frames()
        print(f"imported model {bundle.card.model_id} -> {bundle.path}"
              + (f" (trained on {len(frames)} frame(s) of its own project)" if frames is not None else ""))
    elif args.model_id is not None:
        print("--model-id names the model to take with --import")
        return 2
    for model_id in project.models():
        card = ModelBundle.from_project(project, model_id).card
        parts = [model_id, card.architecture, "top-down" if card.top_down else "bottom-up"]
        if card.legacy.get("shuffle") is not None:
            parts.append(f"shuffle={card.legacy['shuffle']}")
        if card.metrics.get("mean_error") is not None:
            parts.append(f"mean_error={card.metrics['mean_error']:.2f}")
        print("  ".join(parts))
    return 0


def cmd_add_video(args) -> int:
    from . import ids

    if args.project is not None and not _is_project(args.project):
        # `fdlc add-video a.mp4 b.mp4` inside a project: the first argument is a video too
        args.videos, args.project = [args.project, *args.videos], None
    try:
        project = _open_project(args.project)
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2

    videos = collect_videos(args.videos)
    if not videos:
        print("no video files found in the given paths")
        return 2

    # Resolve every id first and reject the whole batch on any conflict, so a
    # directory with a name clash never leaves the project half-updated. Two
    # sources collide when their slugified stems match (foo.mp4 and foo.avi, or
    # two 'foo' in different folders) -- the second would overwrite the first.
    existing = set(project.videos(args.kind))
    planned: dict[str, Path] = {}
    conflicts: list[str] = []
    for video in videos:
        try:
            vid = ids.video_id_from_path(video)
        except ValueError as err:                     # stem with no slug-able characters
            print(err)
            return 2
        if vid in existing and not args.exist_ok:
            conflicts.append(f"{video}: id {vid!r} already registered")
        elif vid in planned:
            conflicts.append(f"{video}: id {vid!r} also derived from {planned[vid]}")
        else:
            planned[vid] = video
    if conflicts:
        print(f"conflicting video ids ({len(conflicts)}); nothing was added:")
        for line in conflicts:
            print(f"  {line}")
        print("give a distinct --video-id (single file), or rename the sources")
        return 2

    if args.video_id:
        if len(planned) != 1:
            print("--video-id can only be used when adding a single video")
            return 2
        planned = {args.video_id: next(iter(planned.values()))}

    added = 0
    for vid, video in planned.items():
        try:
            written = project.add_video(
                video, video_id=vid, kind=args.kind, link=args.link,
                hash=args.hash, exist_ok=args.exist_ok
            )
        except (FileNotFoundError, ValueError, FileExistsError, OSError) as err:
            print(f"{video}: {err}")
            return 2
        print(f"  {written} <- {video}")
        added += 1
    print(f"added {added} {args.kind} video(s) to {project.root} ({args.link})")
    return 0


def _png_size(path: Path) -> tuple[int, int] | None:
    """``(width, height)`` from a PNG's header, or ``None`` if ``path`` is not a PNG."""
    try:
        with path.open("rb") as fh:
            head = fh.read(24)
    except OSError:
        return None
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def _original_media(project) -> set[Path]:
    """The files the registered originals are read from, resolved."""
    from .frames import resolve_media

    media = set()
    for vid in project.videos("original"):
        with contextlib.suppress(FileNotFoundError, OSError):
            media.add(resolve_media(project, vid).resolve())
    return media


def _register_processed(project, paths: list[str], link: str) -> int:
    """Make the videos in ``paths`` (files, folders or globs) the processed videos of the originals they match."""
    where = paths[0] if len(paths) == 1 else f"{len(paths)} paths"
    missing = [p for p in paths if not any(ch in p for ch in "*?[") and not Path(p).expanduser().exists()]
    if missing:
        print("not found: " + ", ".join(missing))
        return 2
    found = collect_videos([str(Path(p).expanduser()) for p in paths])
    originals = _original_media(project)
    # an original's own file (processed videos often sit beside them), and rendered
    # `apply --labeled-video` / `label` output: never a processed video
    own = [f for f in found if f.resolve() in originals]
    labeled = [f for f in found if f.stem.endswith(".fdlc") and f not in own]
    files = [f for f in found if f not in own and f not in labeled]
    if not files:
        print(f"no video files found in {where}" + (" other than the originals' own" if own else ""))
        return 2
    pairs, problems = project.match_originals(files)
    if problems:
        print(f"{where} does not line up with the original videos ({len(problems)}); nothing was changed:")
        for line in problems:
            print(f"  {line}")
        return 2

    for vid, file in pairs.items():
        try:
            project.add_video(file, video_id=vid, kind="processed", link=link, exist_ok=True)
        except (FileNotFoundError, ValueError, FileExistsError, OSError) as err:
            print(f"{file}: {err}")
            return 2
        print(f"  {vid} <- {file}")
    print(f"registered {len(pairs)} processed video(s) from {where} ({link})")
    if own:
        print(f"ignored {len(own)} original video(s)")
    if labeled:
        print(f"ignored {len(labeled)} labeled .fdlc video(s)")
    left = [v for v in project.videos("original") if v not in pairs]
    if left:
        print(f"{len(left)} original(s) have no video there and keep what they had (e.g. {left[0]})")
    if any(any(project.layout.frames_dir(vid, "processed").glob("*.png")) for vid in pairs):
        print("the processed frames on disk were read from the previous videos; they are re-read the next "
              "time a model uses them (or now: `fdlc extract --all --match-original`)")
    return 0


def _video_row(project, vid: str) -> tuple[list[str], list[str]]:
    """One row of the `videos` table for ``vid``, and the problems found with it."""
    lay, problems = project.layout, []

    def size(kind: str) -> str:
        if not project.has_video(vid, kind):
            return "-"
        rec = project.video_record(vid, kind)
        return f"{rec.width}x{rec.height}" if rec.width and rec.height else "?"

    def frames(kind: str) -> str:
        d = lay.frames_dir(vid, kind)
        entries = sorted(d.glob("*.png")) if d.is_dir() else []
        broken = sum(1 for f in entries if not f.is_file())
        if broken:
            problems.append(f"{broken} {kind} frame(s) are broken links (run `fdlc extract {vid}`)")
        return str(len(entries) - broken)

    def stale_frames() -> None:
        """Note processed frames that no longer fit the processed video registered now."""
        from .frames import processed_frames_outdated

        rec = project.video_record(vid, "processed")
        first = next((f for f in sorted(lay.frames_dir(vid, "processed").glob("*.png")) if f.is_file()), None)
        dims = _png_size(first) if first else None
        if dims and rec.width and rec.height and dims != (rec.width, rec.height):
            problems.append(
                f"processed frames are {dims[0]}x{dims[1]} but the processed video is {rec.width}x{rec.height} "
                f"(run `fdlc extract {vid} --match-original`)"
            )
        elif processed_frames_outdated(project, vid):
            problems.append(
                "the processed video is newer than its processed frames: they are re-read the next time a "
                f"model uses them (or now: `fdlc extract {vid} --match-original`)"
            )
        n_orig = project.video_record(vid, "original").n_frames if project.has_video(vid, "original") else None
        if n_orig and rec.n_frames and n_orig != rec.n_frames:
            problems.append(
                f"processed video has {rec.n_frames} frames, the original {n_orig}: "
                "the same frame number may not show the same moment"
            )

    original, processed = size("original"), size("processed")
    if processed != "-":
        stale_frames()
    labels = "-"
    if lay.labels_parquet(vid).exists():
        record = project.labels_record(vid)
        # the pixels the labels are *stored* in -- not which video was annotated (always
        # the original). "?" marks a space inferred from the pairing: no labels.toml.
        labels = record.space + " px" + ("" if lay.labels_toml(vid).exists() else "?")
        if original == "-":
            problems.append("has labels but no original video is registered under this id")
    if original == "-" and processed != "-":
        problems.append("processed video has no original with the same id (see `add-video --video-id`)")
    return [vid, original, processed, labels, f"{frames('original')}/{frames('processed')}",
            _labeled_count(project, vid, problems)], problems


def _labeled_count(project, vid: str, problems: list[str]) -> str:
    """``labeled/extracted``: the readable extracted frames with a marker placed, of all of them.

    The original frames are counted, or the processed ones when there are no
    originals. Labels saved in napari and not yet read in count, as for
    ``purge --unlabeled-frames``.
    """
    from .purge import labeled_frames

    names: set[str] = set()
    for kind in project.layout.VIDEO_KINDS:
        d = project.layout.frames_dir(vid, kind)
        names = {f.name for f in d.glob("*.png") if f.is_file()} if d.is_dir() else set()
        if names:
            break
    if not names:
        return "-"
    try:
        labeled = labeled_frames(project, vid)
    except (ImportError, OSError, ValueError, KeyError) as err:  # e.g. no pytables for a staged .h5
        problems.append(f"cannot count the labeled frames: {err}")
        return "?"
    return f"{len(labeled & names)}/{len(names)}"


def cmd_videos(args) -> int:
    """List every video id with what is registered, labeled and extracted under it."""
    project = _open_project(args.project)
    if args.register:
        code = _register_processed(project, args.register, args.link)
        if code:
            return code
        print()
    header = ["video id", "original", "processed", "labels in", "frames o/p", "labeled"]
    group_of = project.config.video_groups.by_video(project.video_ids())
    grouped = len(set(group_of.values())) > 1  # the column, when training splits per group
    if grouped:
        header.append("group")
    rows, notes = [], []
    for vid in project.video_ids():
        row, problems = _video_row(project, vid)
        if grouped:
            row = [*row, group_of[vid]]
        rows.append(row)
        notes += [f"  ! {vid}: {problem}" for problem in problems]
    if not rows:
        print("no videos registered")
        return 0
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())
    for note in notes:
        print(note)
    return 0


def cmd_apply(args) -> int:
    try:
        scale = check_scale(args.scale)
    except ValueError as err:
        print(err)
        return 2
    videos = collect_videos(args.videos)
    if not videos:
        print("no videos found")
        return 2

    if args.model:  # project-less drop-in model
        bundle = ModelBundle.open(args.model)
    else:
        if not args.model_id:
            print("--model-id is required with a project (or give --model <bundle>)")
            return 2
        project = _open_project(args.project)
        bundle = _open_bundle(project, args.model_id)

    # skeleton edges: from the bundle (drop-in) else the project (project mode)
    skeleton = list(bundle.card.skeleton)
    if not args.model and not skeleton:
        skeleton = list(project.config.skeleton)
    common = dict(device=args.device, batch_size=args.batch_size, skeleton=skeleton,
                  labeled_video=args.labeled_video, pcutoff=args.pcutoff,
                  display=None if args.model else project.config.display, scale=scale)

    def _report(results):
        for video, pose in results.items():
            print(f"{video} -> {pose}")

    # --beside-video: <stem>.fdlc.{parquet,toml}(+ .fdlc.mp4) next to each source video
    if args.beside_video:
        _report(apply_to_videos(bundle, videos, Path("."), beside_video=True, **common))
        return 0

    if args.model:  # drop-in, run-dir output
        out_root = Path(args.out) if args.out else Path("dlc-predictions")
        try:
            check_run_outputs(videos, out_root, labeled_video=args.labeled_video)
        except ValueError as err:
            print(err)
            return 2
        _report(apply_to_videos(bundle, videos, out_root, **common))
        return 0

    try:  # before a run is opened: files that would overwrite each other or a video
        check_run_outputs(videos, Path(args.out) if args.out else None, labeled_video=args.labeled_video)
    except ValueError as err:
        print(err)
        return 2
    run = project.new_run("analyze", model_id=args.model_id, inputs=[str(v) for v in videos],
                          params={"pcutoff": args.pcutoff, "scale": scale})
    run.start()
    out_root = Path(args.out) if args.out else run.dir
    results = apply_to_videos(bundle, videos, out_root, **common)
    run.finish(outputs=[str(p) for p in results.values() if p])
    _report(results)
    return 0


def _import_items(args, project):
    """Read and check each parquet named on the command line, and find its video: ``[(file, long, vid, kind)]``."""
    from .import_markers import check_markers, find_video, parse_renames, read_markers

    files = [Path(f) for f in args.parquet]
    if (args.video or args.video_id) and len(files) > 1:
        raise CommandError("--video/--video-id name one file's video; give one file, or leave them out "
                           "and let each file's name find its video")
    rename = parse_renames(args.rename)
    items = []
    for f in files:
        if not f.is_file():
            raise CommandError(f"no such file: {f}")
        long, layout = read_markers(f)
        long = check_markers(long, project, rename=rename, drop_unknown=args.drop_unknown)
        vid, kind = find_video(project, f, long, video=args.video, video_id=args.video_id, kind=args.kind)
        n_frames = long["frame"].nunique()
        markers = long["bodypart"].nunique()
        print(f"{f.name}: {layout}, {n_frames} frame(s), {markers} marker(s) -> {vid} ({kind} pixels)")
        items.append((f, long, vid, kind))
    return items


def cmd_import_labels(args) -> int:
    from .frames import extracted_indices, frame_index
    from .import_markers import import_labels, parse_frames, select_frames

    project = _open_project(args.project)
    try:
        items = _import_items(args, project)
        frames_spec = parse_frames(args.frames) if args.frames else None
    except ValueError as err:
        print(err)
        return 2
    total = 0
    for f, long, vid, kind in items:
        labeled = None
        if args.labeled_frames:
            parquet = project.layout.labels_parquet(vid)
            if not parquet.is_file():
                print(f"{vid}: no labels yet, so no labeled frames to add markers to")
                continue
            import pandas as pd

            names = pd.read_parquet(parquet)["image"].unique()
            labeled = {i for i in map(frame_index, names) if i is not None}
        frames = select_frames(long, frames=frames_spec, n=args.n, every=args.all, labeled=labeled,
                               min_likelihood=args.min_likelihood)
        new = sorted(set(frames) - extracted_indices(project, vid))
        if args.dry_run:
            print(f"  would label {len(frames)} frame(s) ({len(new)} to extract): {_frames_text(frames)}")
            continue
        try:
            s = import_labels(project, long, vid, kind, frames, overwrite=args.overwrite, propose=args.propose,
                              min_likelihood=args.min_likelihood, force=args.force)
        except (ValueError, FileNotFoundError, OSError, RuntimeError) as err:  # RuntimeError: open in napari
            print(f"{vid}: {err}")
            return 2
        what = "proposed" if args.propose else "labeled"
        extra = ""
        if s["kept"]:
            extra = f"; {s['kept']} already labeled and kept (--overwrite replaces them)"
        elif s["replaced"]:
            extra = f"; {s['replaced']} replaced"
        print(f"  {s['placed']} marker(s) {what} in {len(frames)} frame(s) ({s['extracted']} extracted){extra} "
              f"-> {s['target']}")
        total += s["placed"]
    if not args.dry_run:
        print(f"done: {total} marker(s)")
        if total:
            print(f"check them with `fdlc annotate <video>{_project_flag(args)}`")
    return 0


def _frames_text(frames) -> str:
    shown_ = ", ".join(map(str, frames[:8]))
    return shown_ + (f", ... ({len(frames)})" if len(frames) > 8 else "")


def cmd_import_run(args) -> int:
    from .import_markers import import_run

    project = _open_project(args.project)
    try:
        items = _import_items(args, project)
        if args.dry_run:
            return 0
        run, paths = import_run(project, items, note=args.note or "")
    except ValueError as err:
        print(err)
        return 2
    for p in paths:
        print(f"  -> {p}")
    print(f"run {run.run_id}: {len(paths)} pose(s); use it as any analyze run, e.g. "
          f"`fdlc extract --from-run {run.run_id}{_project_flag(args)}` or `fdlc compare {run.run_id} latest`")
    return 0


def cmd_label(args) -> int:
    from .label_video import render_labeled_from_parquet

    video = Path(args.video)
    parquet = Path(args.parquet) if args.parquet else beside_video_path(video)
    if not parquet.is_file():
        print(f"no pose parquet found at {parquet}")
        return 2

    # bodyparts + skeleton: explicit model/project, else the .fdlc.toml sidecar,
    # else derive bodyparts from the parquet (skeleton absent).
    bodyparts: list[str] | None = None
    skeleton: list[list[str]] = []
    display: dict = {}  # marker/line style: the project's [display], else the sidecar's
    source = f"bodypart names read from {parquet} (no skeleton)"   # where they came from, for --verbose
    if args.model:
        bundle = ModelBundle.open(args.model)
        bodyparts, skeleton = list(bundle.card.bodyparts), list(bundle.card.skeleton)
        source = shown(bundle.path / "model.toml")
    elif args.project:
        if not args.model_id:
            print("--model-id is required with --project")
            return 2
        project = _open_project(args.project)
        bundle = _open_bundle(project, args.model_id)
        bodyparts = list(bundle.card.bodyparts)
        skeleton = list(bundle.card.skeleton) or list(project.config.skeleton)
        display = project.config.display
        source = shown(bundle.path / "model.toml")
        if not bundle.card.skeleton and skeleton:
            source += f" (skeleton from {shown(project.layout.project_toml)})"
    else:
        for sc in (sidecar_for_parquet(parquet), sidecar_for_parquet(beside_video_path(video))):
            if sc.is_file():
                bodyparts, skeleton = read_fdlc_sidecar(sc)
                display = read_fdlc_display(sc)
                source = shown(sc)
                break

    out = Path(args.out) if args.out else labeled_video_path(video)
    files_log.info("video    %s", shown(video))
    files_log.info("pose     %s", shown(parquet))
    files_log.info("markers  %s", source)
    files_log.info("output   %s", shown(out))
    # --dotsize sizes every marker, including those the style sizes individually
    explicit = {"dotsize": args.dotsize, "marker_radii": {}} if args.dotsize is not None else {}
    result = render_labeled_from_parquet(
        video, parquet, out, bodyparts=bodyparts, skeleton=skeleton,
        pcutoff=args.pcutoff, display=display, **explicit,
    )
    print(f"{video} -> {result}")
    return 0


def cmd_track(args) -> int:
    from .track import track_parquet, tracked_parquet_path

    parquet = Path(args.parquet)
    if not parquet.is_file():
        print(f"no pose parquet found at {parquet}")
        return 2
    out = Path(args.out) if args.out else tracked_parquet_path(parquet)
    result, n = track_parquet(parquet, out, max_distance=args.max_distance,
                              max_gap=args.max_gap, pcutoff=args.pcutoff)
    print(f"{parquet} -> {result}  ({n} tracks)")
    return 0


def cmd_export(args) -> int:
    from .onnx_export import check_onnx_parity

    bundle = ModelBundle.open(args.bundle)
    if args.check:
        result = check_onnx_parity(bundle, opset=args.opset, atol=args.atol,
                                   rtol=args.rtol, batch=args.batch)
        for label, rep in result["reports"].items():
            for row in rep["rows"]:
                mark = "OK" if row["passed"] else "MISMATCH"
                print(f"  [{label}] {row['name']}: max|delta|={row['max_diff']:.2e}  {mark}")
        print("PARITY:", "PASS" if result["ok"] else "FAIL")
        if not result["ok"]:
            return 1                                     # don't export a model that doesn't match
    out = bundle.export_onnx(opset=args.opset)
    print(f"exported {out}")
    return 0


def cmd_train(args) -> int:
    project = _open_project(args.project)
    if not 0.0 <= args.rotate180 <= 1.0:
        print(f"--rotate180 is a probability between 0 and 1, got {args.rotate180}")
        return 2
    if args.heatmap_radius is not None and not args.heatmap_radius > 0:
        print(f"--heatmap-radius is a number of pixels above 0, got {args.heatmap_radius:g}")
        return 2
    if args.mask_unlabeled is not None:
        if not 0.0 <= args.mask_unlabeled < 1.0:
            print(f"--mask-unlabeled is a loss weight from 0 up to 1, got {args.mask_unlabeled:g}")
            return 2
        if project.config.multi_animal and not args.detector_epochs:
            print("--mask-unlabeled needs a top-down model in a multi-animal project (--detector-epochs): "
                  "bottom-up, a marker missing on one animal would mask it on all of them")
            return 2
    net, epochs = args.net, args.epochs
    if args.from_model:  # continue a model: its architecture, and a shorter run
        source = _open_bundle(project, args.from_model)
        net = net or source.card.architecture
        epochs = epochs or FINE_TUNE_EPOCHS
    config = TrainConfig(net_type=net or "resnet_50", epochs=epochs or 200, batch_size=args.batch_size,
                         detector_epochs=args.detector_epochs, device=args.device,
                         train_fraction=args.train_fraction, seed=args.seed, frames=args.frames,
                         rotate180=args.rotate180, heatmap_radius=args.heatmap_radius,
                         unlabeled_weight=args.mask_unlabeled, from_model=args.from_model,
                         train_list=str(Path(args.train_list).resolve()) if args.train_list else None)
    try:  # before a run is opened: a frame set the labels cannot be put on, or a model that does not fit
        project.check_frames(project.annotated_videos(), config.frames)
        if args.from_model:
            from .native_train import check_fine_tune_source

            check_fine_tune_source(source, net_type=config.net_type, bodyparts=list(project.config.bodyparts),
                                   frames=config.frames, top_down=config.top_down)
        from .native_train import training_list

        keep = training_list(project, config)  # an unknown or malformed list stops here, not mid-run
    except ValueError as err:
        print(err)
        return 2
    if keep:
        from .evaluate import read_labels

        labeled = set()
        for vid in project.annotated_videos():
            df = read_labels(project, vid).dropna(subset=["x", "y"])
            labeled |= {f"{vid}/{name}" for name in df["image"].unique()}
        fresh = len(labeled - keep)
        if labeled and not fresh:
            print(f"all {len(labeled)} labeled frame(s) are in the training list; "
                  "label new frames to have something to test on")
            return 2
        if labeled:
                print(f"keeping {len(labeled & keep)} frame(s) of the training list in training; "
                  f"the test frames come from the {fresh} labeled frame(s) not on it")
    bundle = train_model(project, config, WorkspaceTrainBackend())
    print(f"trained -> models/{bundle.card.model_id} ({config.frames} frames)")
    return 0


def cmd_evaluate(args) -> int:
    project = _open_project(args.project)
    bundle = _open_bundle(project, args.model_id)
    try:
        metrics = evaluate_model(project, bundle, videos=args.videos or None,
                                 pcutoff=args.pcutoff, pck_threshold=args.pck, frames=args.frames)
    except ValueError as err:
        print(err)
        return 2
    print(json.dumps(metrics, indent=2))
    return 0


def _compare_target(project, name: str):
    """``("model", bundle)`` or ``("run", run)`` for a name given to ``compare``.

    A model id, or a prefix unique among the models; otherwise an analyze run as
    ``extract --from-run`` takes one (id, unique prefix, ``latest``, or a path).
    """
    from . import refine

    models = [m for m in project.models() if m == name] or [m for m in project.models() if m.startswith(name)]
    if len(models) == 1:
        return "model", ModelBundle.from_project(project, models[0])
    if len(models) > 1:
        raise CommandError(f"{name!r} fits {len(models)} models; give more of the id")
    try:
        return "run", refine.resolve_run(project, name)
    except ValueError as err:
        have = ", ".join(project.models()) or "none yet"
        raise CommandError(f"{name!r} is neither a model nor an analyze run: {err}\nmodels: {have}") from err


def cmd_compare(args) -> int:
    from .compare import compare_models, compare_runs, format_model_comparison, format_run_comparison

    project = _open_project(args.project)
    (kind_a, a), (kind_b, b) = _compare_target(project, args.a), _compare_target(project, args.b)
    if kind_a != kind_b:
        print(f"{args.a} is a{'n analyze run' if kind_a == 'run' else ' model'} and {args.b} "
              f"a{'n analyze run' if kind_b == 'run' else ' model'}; compare two models or two runs")
        return 2
    model_only = {"--videos": args.videos, "--all-frames": args.all_frames}
    run_only = {"--pcutoff": args.pcutoff is not None, "--far": args.far is not None, "--top": args.top is not None}
    wrong = [flag for flag, given in (run_only if kind_a == "model" else model_only).items() if given]
    if wrong:
        print(f"{', '.join(wrong)} only appl{'ies' if len(wrong) == 1 else 'y'} when comparing "
              f"{'runs' if kind_a == 'model' else 'models'}")
        return 2
    try:
        if kind_a == "model":
            result = compare_models(project, a, b, videos=args.videos or None, frames=args.frames,
                                    pck_threshold=args.pck, all_frames=args.all_frames)
            lines = format_model_comparison(result)
        else:
            result = compare_runs(project, a, b, frames=args.frames, pcutoff=args.pcutoff,
                                  far=args.far if args.far is not None else DEFAULT_FAR,
                                  top=args.top if args.top is not None else 5)
            lines = format_run_comparison(result)
    except ValueError as err:
        print(err)
        return 2
    print(json.dumps(_no_nan(result), indent=2) if args.json else "\n".join(lines))
    return 0


def _no_nan(value):
    """``value`` with every NaN replaced by ``None``, so the JSON printed is valid JSON."""
    if isinstance(value, dict):
        return {k: _no_nan(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_no_nan(v) for v in value]
    return None if isinstance(value, float) and value != value else value


def _size(n: int) -> str:
    """A byte count for people: ``812 MB``, ``3.4 GB``."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}" if n < 10 * scale else f"{n / scale:.0f} {unit}"
    return f"{n} B"


def _plan_unlabeled_frames(args, project, named):
    """Print what ``--unlabeled-frames`` would remove; return ``(summary, remove)`` or None."""
    from .purge import plan_unlabeled_frames, purge_unlabeled_frames, videos_with_frames

    plans = []
    for vid in dict.fromkeys(named) if named else videos_with_frames(project):
        plan = plan_unlabeled_frames(project, vid, keep_proposed=args.keep_proposed)
        if not plan.n_frames:
            print(f"{vid}: no extracted frames")
            continue
        if not plan.n_labeled and not named:  # extracted, but not annotated yet
            print(f"{vid}: no labels yet; its {plan.n_frames} frame(s) are left (name the video to remove them)")
            continue
        line = f"{vid}: {plan.n_frames} frame(s), {plan.n_labeled} labeled; "
        line += f"{len(plan.names)} unlabeled to remove" if plan.names else "no unlabeled frame to remove"
        if plan.proposed:
            line += f" ({len(plan.proposed)} with proposed markers; --keep-proposed keeps those)"
        if plan.kept_proposed:
            line += f"; {len(plan.kept_proposed)} unlabeled with proposed markers kept"
        print(line)
        if plan.names:
            plans.append(plan)
    total = sum(len(p.names) for p in plans)
    if not total:
        return None

    def remove() -> str:
        for plan in plans:
            purge_unlabeled_frames(project, plan, force=getattr(args, "force", False))
        return f"removed {total} unlabeled frame(s) from {len(plans)} video(s), from both frame sets"

    return f"{total} unlabeled frame(s) from {len(plans)} video(s)", remove


def _plan_labeled_videos(args, project, named):
    """Print what ``--labeled-videos`` would remove; return ``(summary, remove)`` or None."""
    from . import refine
    from .purge import find_labeled_videos, purge_labeled_videos

    runs = None
    if args.runs:
        runs = []
        for name in args.runs:
            try:
                runs.append(refine.resolve_run(project, name))
            except ValueError as err:
                raise CommandError(str(err)) from err
    found = find_labeled_videos(project, runs=runs, video_ids=named or None)
    for item in found:
        print(f"run {item.run_id}: {item.video_id or '(unregistered video)'}  {_size(item.size)}  "
              f"{shown(item.path)}")
    if not found:
        print("no labeled videos of analyze runs" + (" for these videos or runs" if named or runs else ""))
        return None
    total = sum(item.size for item in found)
    n_runs = len({item.run_id for item in found})

    def remove() -> str:
        freed = purge_labeled_videos(found)
        return (f"removed {len(found)} labeled video(s) of {n_runs} run(s), {_size(freed)}; their poses are "
                "kept (`fdlc label` draws one again)")

    return f"{len(found)} labeled video(s) of {n_runs} run(s), {_size(total)}", remove


def cmd_purge(args) -> int:
    from .annotate import resolve_video_id

    if not (args.unlabeled_frames or args.labeled_videos):
        print("say what to purge: --unlabeled-frames (extracted frames with no marker placed) and/or "
              "--labeled-videos (labeled videos of analyze runs)")
        return 2
    if args.keep_proposed and not args.unlabeled_frames:
        print("--keep-proposed only applies with --unlabeled-frames")
        return 2
    if args.runs and not args.labeled_videos:
        print("--run only applies with --labeled-videos")
        return 2
    project = _open_project(args.project)
    try:
        named = [resolve_video_id(project, v) for v in args.videos]
    except (FileNotFoundError, ValueError) as err:
        print(err)
        return 2
    plans = []
    for wanted, plan in ((args.unlabeled_frames, _plan_unlabeled_frames),
                         (args.labeled_videos, _plan_labeled_videos)):
        if wanted and (found := plan(args, project, named)) is not None:
            plans.append(found)
    if not plans:
        print("nothing to remove")
        return 0
    if not args.yes or args.dry_run:
        print(f"nothing removed yet: add --yes to remove {' and '.join(summary for summary, _ in plans)}")
        return 0
    for _, remove in plans:
        try:
            print(remove())
        except RuntimeError as err:  # a video open in napari (contract.AnnotatorOpen)
            print(err)
            return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fdlc", description="FreeDLC workspace CLI")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("create", help="create a new workspace project")
    p.add_argument("root", help="directory to create the project in")
    p.add_argument("--task", required=True, help="experiment name recorded in project.toml")
    p.add_argument("--bodyparts", nargs="+", default=[], metavar="NAME",
                   help="keypoint names to track (or use --skeleton-config)")
    p.add_argument("--skeleton-config", dest="skeleton_config", metavar="NAME",
                   help="take the markers and edges from an installed skeleton config, or a path to one "
                        "(see: fdlc list skeletons)")
    p.add_argument("--experimenters", nargs="+", default=[], metavar="NAME")
    p.add_argument("--multi-animal", action="store_true", dest="multi_animal")
    p.add_argument("--individuals", nargs="+", default=[], metavar="NAME",
                   help="animal names (requires --multi-animal)")
    p.add_argument("--unique-bodyparts", nargs="+", default=[], dest="unique_bodyparts", metavar="NAME",
                   help="landmarks that do not belong to an individual (e.g. arena corners)")
    p.add_argument("--skeleton", action="extend", nargs="+", default=[], metavar="A,B",
                   help="skeleton edges as comma-separated bodypart pairs, e.g. --skeleton snout,tailbase")
    p.add_argument("--exist-ok", action="store_true", dest="exist_ok",
                   help="overwrite an existing project.toml instead of failing (sources/ and runs/ are untouched)")
    p.set_defaults(func=cmd_create)

    p = sub.add_parser("list", help="list saved configurations")
    listed = p.add_subparsers(dest="what", metavar="{skeletons,preprocess}", required=True)
    q = listed.add_parser("preprocess", help="list the preprocess configs, or show one")
    q.add_argument("name", nargs="?", help="config to describe (default: list every name)")
    q.add_argument("--json", action="store_true", help="as JSON")
    q.set_defaults(func=cmd_list_preprocess)
    q = listed.add_parser("skeletons", help="list the installed skeleton configs, or show one")
    q.add_argument("name", nargs="?", help="skeleton config to describe (default: list every name)")
    q.add_argument("--json", action="store_true", help="as JSON")
    q.set_defaults(func=cmd_list_skeletons)

    p = sub.add_parser("background", help="background plates of the project's labeled videos, "
                       "for `preprocess --underlay`")
    p.add_argument("-p", "--project", default=None, help=PROJECT_HELP)
    p.add_argument("--name", default="default", help="plates folder name under backgrounds/ (default: default)")
    p.add_argument("--frames", choices=Layout.VIDEO_KINDS[::-1], default="processed",
                   help="frame set to read: the one the model was trained on (default: processed)")
    p.add_argument("--samples", type=int, default=200, help="frames sampled per video for the median (default 200)")
    p.add_argument("--videos", nargs="*", help="these labeled videos only (default: all)")
    p.set_defaults(func=cmd_background)

    p = sub.add_parser("preprocess", help="downscale every video in a folder tree for a model, "
                       "as <base>-<config>.mp4 beside each (see --config)")
    p.add_argument("root", nargs="?", metavar="DIR", help="folder searched recursively for videos")
    p.add_argument("--config", help="named configuration, or a .toml file (see `fdlc list preprocess`)")
    p.add_argument("-n", "--dry-run", action="store_true", dest="dry_run", help="list what would be encoded")
    p.add_argument("--force", "--overwrite", action="store_true", dest="overwrite",
                   help="encode videos again even where the output exists (replaced once the new one is done)")
    p.add_argument("-j", "--jobs", type=int, default=1, metavar="N",
                   help="encode N videos at a time (default: 1; each ffmpeg already uses several cores)")
    p.add_argument("--no-check", action="store_true", dest="no_check",
                   help="skip comparing each output's frame count with its source's (saves reading both again)")
    g = p.add_argument_group("overrides of the configuration")
    g.add_argument("--size", metavar="WxH", help="output size, even numbers")
    g.add_argument("--fps", type=float, help="frame rate raw streams are numbered at")
    g.add_argument("--crf", type=int, help="x264 quality, lower is better")
    g.add_argument("--preset", help="x264 speed/size trade-off, e.g. fast, slow")
    g.add_argument("--scale-flags", dest="scale_flags", help="scaler: bicubic, area, lanczos, ...")
    g.add_argument("--raw-only", action="store_true", dest="raw_only",
                   help="only raw .h264/.h265 streams; leave container videos alone")
    g.add_argument("--channels", choices=("color", "gray", "triplet"),
                   help="color: the picture as it is; gray: grayscale; "
                        "triplet: previous/current/next frame in red/green/blue")
    g.add_argument("--levels", type=_levels_arg, default=None, metavar="BLACK,WHITE,GAMMA,LIFT",
                   help="a tone curve after --invert, e.g. 0,255,2,75: values from BLACK to WHITE are "
                        "stretched to the full range, a GAMMA above 1 darkens the middle tones, LIFT raises "
                        "the blacks")
    g.add_argument("--no-levels", dest="levels", action="store_const", const=[], help="no tone curve")
    g.add_argument("--invert", action=argparse.BooleanOptionalAction, default=None,
                   help="the negative of every frame, before anything else: a dark animal on a light floor "
                        "becomes a light one on a dark floor (--no-invert: don't)")
    g.add_argument("--stabilize", action=argparse.BooleanOptionalAction, default=None,
                   help="align every frame to the static scene, undoing refocusing (--no-stabilize: don't)")
    g.add_argument("--frame-log", action=argparse.BooleanOptionalAction, default=None, dest="frame_log",
                   help="write <base>-<config>.csv with each frame's sharpness and alignment")
    g.add_argument("--underlay", metavar="DIR",
                   help="replace a dark floor with one made from these plates (`fdlc background`); '' for none")
    g.add_argument("--floor-max", type=int, dest="floor_max", metavar="LEVEL",
                   help="with --underlay: background pixels at most this bright (0-255) are floor (default 40)")
    g.add_argument("--animal-diff", type=int, dest="animal_diff", metavar="LEVEL",
                   help="with --underlay: pixels this much brighter than the background are the animal (default 25)")
    p.add_argument("--save-config", metavar="NAME", dest="save_config",
                   help="save the configuration with these overrides as NAME (~/.config/fdlc/preprocess/)")
    p.set_defaults(func=cmd_preprocess)

    p = sub.add_parser("export-skeleton", help="export a project's skeleton as a named config")
    p.add_argument("project", nargs="?", default=None, help=PROJECT_HELP)
    _project_option(p)
    p.add_argument("--name", help="config name (default: the project's task)")
    p.add_argument("--out", default=".fdlc/skeletons", help="output directory (default: .fdlc/skeletons)")
    p.add_argument("--description", default="", help="description recorded in the config")
    p.add_argument("--segments-from", dest="segments_from", metavar="NAME",
                   help="copy the kinematic tree from this bundled config")
    p.add_argument("--no-segments", action="store_true", dest="no_segments",
                   help="write the graph only, without looking for a matching library tree")
    p.set_defaults(func=cmd_export_skeleton)

    p = sub.add_parser("migrate", help="migrate a legacy DeepLabCut project")
    p.add_argument("legacy_root")
    p.add_argument("dest")
    p.add_argument("--link", choices=("symlink", "copy", "reference"), default="symlink")
    p.add_argument("--no-videos", action="store_true")
    p.add_argument("--no-models", action="store_true")
    p.add_argument("--no-annotations", action="store_true")
    p.set_defaults(func=cmd_migrate)

    p = sub.add_parser("upgrade", help="convert a project to the current layout (lists the moves; --yes makes them)")
    p.add_argument("project", nargs="?", default=None, help=PROJECT_HELP)
    _project_option(p)
    p.add_argument("-y", "--yes", action="store_true", help="move the files; without it, only list the moves")
    p.add_argument("-n", "--dry-run", action="store_true", dest="dry_run",
                   help="list the moves and make none (also with --yes)")
    p.set_defaults(func=cmd_upgrade)

    p = sub.add_parser("info", help="summarize a workspace project")
    p.add_argument("project", nargs="?", default=None, help=PROJECT_HELP)
    _project_option(p)
    p.add_argument("--json", action="store_true", help="as JSON")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("models", help="list model bundles, or import one from another project")
    p.add_argument("project", nargs="?", default=None, help=PROJECT_HELP)
    _project_option(p)
    p.add_argument("--import", dest="import_source", metavar="SOURCE", default=None,
                   help="copy a model into this project: a bundle folder (<project>/models/<id>), or another "
                        "project, whose latest model -- or --model-id -- is taken; then propose, apply and "
                        "train --from-model can use it")
    p.add_argument("--model-id", dest="model_id", default=None, help="with --import: the model of that project")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("add-video", help="register one or more source videos (files, folders, or globs)")
    p.add_argument("project", nargs="?", default=None, help=PROJECT_HELP)
    _project_option(p)
    p.add_argument("videos", nargs="+", help="video files, directories, or glob patterns")
    p.add_argument("--link", choices=["symlink", "copy", "reference"], default="symlink",
                   help="how to materialize media: symlink (default), copy, or reference (record path only)")
    p.add_argument("--video-id", dest="video_id", metavar="ID",
                   help="explicit id (single video only; default: the slugified filename)")
    p.add_argument("--hash", action="store_true", help="also record each source's SHA-256 (streams the file)")
    p.add_argument("--processed", dest="kind", action="store_const", const="processed", default="original",
                   help="register under the processed (downscaled) shelf instead of original")
    p.add_argument("--exist-ok", action="store_true", dest="exist_ok",
                   help="re-register videos whose id already exists instead of failing")
    p.set_defaults(func=cmd_add_video)

    p = sub.add_parser("extract", aliases=["extract-frames"],
                       help="extract annotation frames from a registered video")
    p.add_argument("video", nargs="?", help="registered video id, or a path whose name matches one")
    p.add_argument("--all", action="store_true", help="extract from every registered (original) video")
    p.add_argument("-p", "--project", default=None, help=PROJECT_HELP)
    p.add_argument("--count", "-n", type=int, default=20, dest="n", action=_CountAction,
                   help="number of frames to extract (default: 20; -n is the old spelling)")
    p.add_argument("--mode", choices=("uniform", "kmeans"), default="uniform",
                   help="uniform (evenly spaced) or kmeans (content-clustered)")
    p.add_argument("--sample-stride", type=int, default=None, dest="sample_stride",
                   help="kmeans only: decode every Nth frame when clustering (default: ~1 per second)")
    p.add_argument("--jobs", "-j", type=int, default=1,
                   help="with --all, extract this many videos in parallel (one process each)")
    p.add_argument("--force", "--overwrite", action="store_true", dest="overwrite",
                   help="re-extract even if frames already exist (--overwrite: the old spelling)")
    p.add_argument("--match-original", action="store_true", dest="match_original",
                   help="re-read the processed frames from the processed video registered now, at the "
                        "frames already extracted from the original (keeps the selection and the labels)")
    p.add_argument("--from-run", dest="from_run", metavar="RUN",
                   help="add --count frames per video from an analyze run (id, unique prefix, 'latest' or "
                        "directory): --best of the frames it was surest of, the rest from those showing at "
                        "most --max-shown markers; its positions are proposed as napari machine labels")
    p.add_argument("--best", type=int, default=None, metavar="K",
                   help="with --from-run: how many of the --count are confident frames (default: half, rounded down)")
    p.add_argument("--no-propose", action="store_true", dest="no_propose",
                   help="with --from-run: add the frames without the run's marker positions")
    p.add_argument("--propose-all", action="store_true", dest="propose_all",
                   help="with --from-run: propose every marker, not only those reaching pcutoff")
    p.add_argument("--max-shown", type=int, default=None, dest="max_shown", metavar="K",
                   help="with --from-run: a frame qualifies when at most K markers reach pcutoff "
                        "(default: a third of the markers)")
    p.add_argument("--pcutoff", type=float, default=None,
                   help="with --from-run: likelihood a marker needs to be drawn "
                        "(default: the run's own, else 0.6)")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("annotate", help="open the napari annotator on a video (extracts frames if needed)")
    p.add_argument("video", help="registered video id, or a path whose name matches one")
    p.add_argument("-p", "--project", default=None, help=PROJECT_HELP)
    p.add_argument("--count", "-n", type=int, default=20, dest="n", action=_CountAction,
                   help="frames to extract if none exist yet (default: 20; -n is the old spelling)")
    p.add_argument("--mode", choices=("uniform", "kmeans"), default="uniform",
                   help="frame-selection mode when extracting (default: uniform)")
    p.set_defaults(func=cmd_annotate)

    p = sub.add_parser("propose", help="run a trained model on extracted frames and propose its markers "
                                       "(napari's Label with fdlc)")
    p.add_argument("video", nargs="?", help="registered video id, or a path whose name matches one")
    p.add_argument("-p", "--project", default=None, help=PROJECT_HELP)
    p.add_argument("--images-from", dest="images_from", metavar="FILE",
                   help="frame names, one per line, from FILE ('-': standard input), for many frames")
    p.add_argument("--serve", action="store_true",
                   help="answer requests on standard input, one JSON object per line, keeping the model loaded "
                        "(napari-freedlc's Label frame with fdlc; see docs/workspace_contract.md)")
    p.add_argument("--image", action="append", dest="images", metavar="NAME",
                   help="an extracted frame, by file name (img0042.png); may be given more than once")
    p.add_argument("--frame", action="append", dest="frames", type=int, metavar="N",
                   help="an extracted frame, by frame number; may be given more than once")
    p.add_argument("--model-id", dest="model_id", default=None,
                   help="the model to run (default: the project's latest)")
    p.add_argument("--pcutoff", type=float, default=None,
                   help="likelihood a marker needs to be placed (default: 0.6, as labeled videos draw)")
    p.add_argument("--all", action="store_true", dest="propose_all", help="place every marker, however unsure")
    p.add_argument("--relabel", action="store_true",
                   help="propose for frames that already hold labels too (their saved labels are not changed; "
                        "napari's Label frame with fdlc replaces the frame's markers with these)")
    p.add_argument("--device", default=None, help="torch device (default: cuda when available, else cpu)")
    p.set_defaults(func=cmd_propose)

    p = sub.add_parser("videos", help="list video ids with their registered videos, labels and frames")
    p.add_argument("project", nargs="?", default=None, help=PROJECT_HELP)
    _project_option(p)
    p.add_argument("--register", metavar="PATH", nargs="+",
                   help="make these videos (files, folders, or globs; a quoted ** glob searches subfolders) the "
                        "processed videos of the originals their names match; the originals' own files are "
                        "skipped, and nothing is changed unless every other video matches one")
    p.add_argument("--link", choices=["symlink", "copy", "reference"], default="symlink",
                   help="with --register, how to materialize the media (default: symlink)")
    p.set_defaults(func=cmd_videos)

    p = sub.add_parser("apply", help="label one or more videos (files, folders, or globs)")
    p.add_argument("videos", nargs="+", help="video files, directories, or glob patterns")
    source = p.add_mutually_exclusive_group()
    source.add_argument("-p", "--project", help="workspace project, used with --model-id (default: the project "
                                          "the current directory is in)")
    source.add_argument("--model", help="a model bundle directory (project-less drop-in)")
    p.add_argument("--model-id", dest="model_id", help="model id inside --project")
    p.add_argument("--out", help="output root directory")
    p.add_argument("--beside-video", action="store_true", dest="beside_video",
                   help="write <video-stem>.fdlc.parquet next to each source video (no run dir)")
    p.add_argument("--labeled-video", action="store_true", dest="labeled_video",
                   help="also render an annotated .fdlc.mp4 with keypoints + skeleton")
    p.add_argument("--pcutoff", type=float, default=0.6,
                   help="likelihood threshold for drawing keypoints in the labeled video")
    p.add_argument("--scale", type=float, default=1.0,
                   help="resize the frames by this before the model sees them, e.g. 0.77 for animals filmed "
                        "1.3x larger than those it was trained on; positions are written in the video's pixels "
                        "(default: 1)")
    p.add_argument("--device")
    p.add_argument("--batch-size", type=int, default=1, dest="batch_size")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="list the files read and written (labels, frames, dataset, config, snapshots, outputs)")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("import", help="bring markers from a pose parquet in, as labels or as a run")
    imp = p.add_subparsers(dest="what", metavar="{labels,run}", required=True)
    for name, helptext, func in (
        ("labels", "add markers at chosen frames to a video's labels (extracting the frames)", cmd_import_labels),
        ("run", "make an analyze run of whole poses, as `apply` would", cmd_import_run),
    ):
        q = imp.add_parser(name, help=helptext)
        q.add_argument("parquet", nargs="+", help="pose parquet files: FreeDLC's long layout (frame, bodypart, "
                                                  "x, y[, individual, likelihood]) or Mufasa's wide one "
                                                  "(<marker>_x, <marker>_y[, <marker>_p])")
        q.add_argument("-p", "--project", help="workspace project (default: the project the current directory is in)")
        q.add_argument("--video", help="the video the markers were made on (one file; default: matched by the "
                                       "file's name, as `videos --register` matches)")
        q.add_argument("--video-id", dest="video_id", help="the registered video id the markers belong to (one file)")
        q.add_argument("--kind", choices=("original", "processed"),
                       help="whose pixels the coordinates are in (default: the only one registered, else told "
                            "from the coordinates)")
        q.add_argument("--rename", nargs="+", metavar="FILE=PROJECT", default=[],
                       help="the file's marker names to the project's, e.g. paw_LF=forepaw_left")
        q.add_argument("--drop-unknown", action="store_true", dest="drop_unknown",
                       help="leave out markers the project doesn't have (default: refuse the file)")
        q.add_argument("--dry-run", action="store_true", dest="dry_run", help="say what would be done; change nothing")
        q.set_defaults(func=func)
        if name == "labels":
            pick = q.add_mutually_exclusive_group()
            pick.add_argument("--count", "-n", type=int, default=20, dest="n", action=_CountAction,
                              help="frames to label, spread over those with markers (default: 20; -n is the "
                                   "old spelling)")
            pick.add_argument("--frames", help="these frames: numbers and ranges, e.g. 120,450,900-910")
            pick.add_argument("--all", action="store_true", help="every frame with markers")
            pick.add_argument("--labeled-frames", action="store_true", dest="labeled_frames",
                              help="the frames already labeled: add the markers to them")
            q.add_argument("--min-likelihood", type=float, default=0.0, dest="min_likelihood",
                           help="place only markers at least this likely (default: 0, all)")
            q.add_argument("--replace", "--overwrite", action="store_true", dest="overwrite",
                           help="replace markers already labeled (default: keep them; --overwrite: the old spelling)")
            q.add_argument("--propose", action="store_true",
                           help="stage them as machine labels to accept in napari, not as labels")
            q.add_argument("--force", action="store_true",
                           help="write the labels even while napari has the video open (napari would save "
                                "its own copy over them)")
        else:
            q.add_argument("--note", help="a note for the run's run.toml")

    p = sub.add_parser("label", help="render an annotated video from an existing .fdlc.parquet")
    p.add_argument("video", help="source video to annotate")
    p.add_argument("--parquet", help="pose parquet (default: <video-stem>.fdlc.parquet beside the video)")
    p.add_argument("--out", help="output video (default: <video-stem>.fdlc.mp4 beside the video)")
    p.add_argument("-p", "--project", help="project for bodyparts/skeleton (use with --model-id)")
    p.add_argument("--model", help="model bundle for bodyparts/skeleton")
    p.add_argument("--model-id", dest="model_id", help="model id inside --project")
    p.add_argument("--pcutoff", type=float, default=0.6)
    p.add_argument("--dotsize", type=int, default=None,
                   help="dot radius in pixels for every marker (default: the project's [display], else 5)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="list the files read and written (labels, frames, dataset, config, snapshots, outputs)")
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("track", help="assign cross-frame identities to a pose parquet")
    p.add_argument("parquet", help="pose parquet from apply (per-frame instances)")
    p.add_argument("--out", help="output parquet (default: <base>.tracked.fdlc.parquet)")
    p.add_argument("--max-distance", type=float, default=50.0, dest="max_distance",
                   help="max centroid movement (px) to link an instance to a track")
    p.add_argument("--max-gap", type=int, default=10, dest="max_gap",
                   help="frames a track may be unseen before it is retired")
    p.add_argument("--pcutoff", type=float, default=0.6)
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("export", help="export a bundle's pose model to ONNX (requires torch)")
    p.add_argument("bundle", help="model bundle directory")
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--check", action="store_true",
                   help="verify onnxruntime matches torch forward before exporting")
    p.add_argument("--atol", type=float, default=1e-3)
    p.add_argument("--rtol", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=8, help="batch size for the parity check")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("train", help="train a model natively from annotations (requires torch)")
    p.add_argument("project", nargs="?", default=None, help=PROJECT_HELP)
    _project_option(p)
    p.add_argument("--net", default=None, help="architecture (default: resnet_50, or that of --from-model)")
    p.add_argument("--epochs", type=int, default=None,
                   help=f"epochs (default: 200, or {FINE_TUNE_EPOCHS} with --from-model)")
    p.add_argument("--from-model", dest="from_model", metavar="MODEL_ID",
                   help="start from this model's weights, with a fresh learning-rate schedule, and train on "
                        "all current annotations; the frames it trained on stay in training, never tested on; "
                        "the result is a new model")
    p.add_argument("--train-list", dest="train_list", metavar="FILE",
                   help="frames to train on and never test on: <video_id>/<image> per line (a model's "
                        "train_frames.txt has this form)")
    p.add_argument("--batch-size", type=int, default=8, dest="batch_size")
    p.add_argument("--detector-epochs", type=int, default=0, dest="detector_epochs")
    p.add_argument("--train-fraction", type=float, default=0.95, dest="train_fraction")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rotate180", type=float, nargs="?", const=0.5, default=0.0, metavar="P",
                   help="turn training images by 180 degrees with probability P (default when given: 0.5) "
                        "before the usual +-30 degree rotation; left/right markers keep their names")
    p.add_argument("--heatmap-radius", type=float, default=None, dest="heatmap_radius", metavar="PX",
                   help="radius of the heatmap targets in pixels of the training image, after augmentation "
                        "(default: DeepLabCut's 17); the Gaussian's standard deviation is 2/3 of it")
    p.add_argument("--mask-unlabeled", type=float, nargs="?", const=0.0, default=None, dest="mask_unlabeled",
                   metavar="W", help="markers not labeled in a frame are left out of the loss (W: weigh them by W "
                                     "instead, below 1) rather than taught as absent: for markers known only "
                                     "in some frames, such as paws from a pressure plate")
    p.add_argument("--device")
    p.add_argument("--frames", choices=Layout.VIDEO_KINDS[::-1], default="processed",
                   help="frame set to train on; labels are converted into its pixel space "
                        "(default: processed, the resolution inference runs at)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="list the files read and written (labels, frames, dataset, config, snapshots, outputs)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="evaluate a model against annotations")
    p.add_argument("project", nargs="?", default=None, help=PROJECT_HELP)
    _project_option(p)
    p.add_argument("model_id")
    p.add_argument("--videos", nargs="*")
    p.add_argument("--pcutoff", type=float, default=0.6)
    p.add_argument("--pck", type=float, default=None)
    p.add_argument("--frames", choices=Layout.VIDEO_KINDS[::-1], default=None,
                   help="frame set to score on (default: the one the model was trained on)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("compare", help="compare two models against the labels, or two apply runs with each other")
    p.add_argument("a", metavar="A", help="model id, or analyze run (id, prefix, latest, or its directory)")
    p.add_argument("b", metavar="B", help="the same kind as A")
    p.add_argument("-p", "--project", default=None, help=PROJECT_HELP)
    p.add_argument("--frames", choices=Layout.VIDEO_KINDS[::-1], default=None,
                   help="pixel space to report in (default: the frame set both were trained or run on, "
                        "else original)")
    p.add_argument("--json", action="store_true", help="print the full result as JSON instead of a table")
    g = p.add_argument_group("models")
    g.add_argument("--videos", nargs="*", help="score on these labeled videos only")
    g.add_argument("--pck", type=float, default=DEFAULT_PCK,
                   help=f"PCK threshold in pixels (default: {DEFAULT_PCK:g})")
    g.add_argument("--all-frames", action="store_true", dest="all_frames",
                   help="score on every labeled frame, training frames included (flatters both models)")
    g = p.add_argument_group("runs")
    g.add_argument("--pcutoff", type=float, default=None,
                   help="likelihood at which a marker counts as drawn (default: each run's own)")
    g.add_argument("--far", type=float, default=None, metavar="PX",
                   help=f"a marker both runs draw differs when further apart than this (default: {DEFAULT_FAR:g})")
    g.add_argument("--top", type=int, default=None, metavar="N",
                   help="frames listed per video where the runs differ most (default: 5)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("display", help="the [display] table of project.toml; --dotsize sets the default "
                                       "marker size (napari-freedlc's Point size does)")
    p.add_argument("-p", "--project", default=None, help=PROJECT_HELP)
    p.add_argument("--dotsize", type=float, default=None, help="markers without a size of their own, in pixels")
    p.set_defaults(func=cmd_display)

    p = sub.add_parser("completion", help="tab completion for zsh, bash or PowerShell (commands, options, the "
                                          "project's videos, models and runs): print the script "
                                          "(`fdlc install completion` sets it up)")
    p.add_argument("shell", choices=("zsh", "bash", "powershell", "install"),
                   help="zsh / bash / powershell: print the script (install: the old form of "
                        "`fdlc install completion`)")
    p.add_argument("--shell", dest="install_shell", choices=("zsh", "bash", "powershell"), default=None,
                   help=argparse.SUPPRESS)
    p.add_argument("-n", "--dry-run", action="store_true", dest="dry_run", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_completion)

    p = sub.add_parser("install", help="install completion: tab completion for your shell (zsh, bash or "
                                       "PowerShell), where it finds it")
    p.add_argument("what", choices=("completion",), help="what to install")
    p.add_argument("--shell", dest="install_shell", choices=("zsh", "bash", "powershell"), default=None,
                   help="the shell to set up (default: your login shell, from $SHELL; PowerShell on Windows)")
    p.add_argument("-n", "--dry-run", action="store_true", dest="dry_run",
                   help="say what would be written, change nothing")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("help", help="the commands, or one command's help (= fdlc --help, fdlc COMMAND --help)")
    p.add_argument("topic", nargs="?", default="", help="a command")
    p.set_defaults(func=cmd_help)

    p = sub.add_parser("doctor", help="check the installation: Python, the packages, PyTorch and the GPU, napari, "
                                      "FFmpeg, tab completion, the project here")
    p.add_argument("-p", "--project", default=None, help=PROJECT_HELP)
    p.add_argument("--json", action="store_true", help="the checks as JSON")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("version", help="FreeDLC's version and the annotation contract it keeps")
    p.add_argument("--json", action="store_true", help="as JSON: freedlc, contract, features, python")
    p.set_defaults(func=cmd_version)

    p = sub.add_parser("clean", aliases=["purge"],
                       help="remove what the project no longer needs (lists it first; --yes removes)")
    p.add_argument("videos", nargs="*", metavar="video",
                   help="registered video ids, or paths whose names match one (default: every video "
                        "with labels, and every analyze run's labeled videos)")
    p.add_argument("-p", "--project", default=None, help=PROJECT_HELP)
    p.add_argument("--unlabeled-frames", action="store_true", dest="unlabeled_frames",
                   help="extracted frames with no marker placed, in both frame sets, with any markers a "
                        "model proposed for them")
    p.add_argument("--keep-proposed", action="store_true", dest="keep_proposed",
                   help="keep unlabeled frames that have markers proposed by `extract --from-run`")
    p.add_argument("--labeled-videos", action="store_true", dest="labeled_videos",
                   help="the labeled videos `apply --labeled-video` drew for analyze runs; their poses stay")
    p.add_argument("--run", action="append", dest="runs", metavar="RUN",
                   help="with --labeled-videos: only this analyze run's (id, prefix, latest, or its "
                        "directory); may be given more than once")
    p.add_argument("-y", "--yes", action="store_true", help="remove them; without it, only list what would go")
    p.add_argument("-n", "--dry-run", action="store_true", dest="dry_run",
                   help="list what would go and remove nothing (also with --yes)")
    p.add_argument("--force", action="store_true",
                   help="remove frames even while napari has their video open")
    p.set_defaults(func=cmd_purge)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "project_opt", None):           # -p/--project beside an optional project word
        if getattr(args, "project", None) and args.project != args.project_opt:
            print(f"two projects: {args.project} and --project {args.project_opt}")
            return 2
        args.project = args.project_opt
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    with _file_report(getattr(args, "verbose", False)):
        try:
            return args.func(args)
        except CommandError as err:
            print(err)
            return 2


@contextlib.contextmanager
def _file_report(enabled: bool):
    """For ``--verbose``: print the workspace's file report to stdout for one command.

    The report is a logger (see :data:`~.util.files_log`) so the code that knows
    which files are involved can say so where it uses them. It is given its own
    handler and kept from propagating, so the lines appear once, in the same form
    whether or not training has installed its own handlers on the root logger.
    """
    if not enabled:
        yield
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    level, propagate = files_log.level, files_log.propagate
    files_log.addHandler(handler)
    files_log.setLevel(logging.INFO)
    files_log.propagate = False
    try:
        yield
    finally:
        files_log.removeHandler(handler)
        files_log.setLevel(level)
        files_log.propagate = propagate


if __name__ == "__main__":
    sys.exit(main())
