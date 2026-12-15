"""`fdlc propose`: a model's positions for single frames, as proposals (the model run stubbed).

Running a model needs torch, so ``propose_frames`` takes an injectable ``_run``; these
tests substitute one that answers with known positions and records the images it saw.

Run via ``tests/workspace/run_all.sh`` or directly.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from deeplabcut import workspace as ws
from deeplabcut.workspace import cli
from deeplabcut.workspace import frames as frames_mod
from deeplabcut.workspace import propose as prop
from deeplabcut.workspace.annotations import read_proposals, write_labels_parquet

BODYPARTS = ["snout", "paw"]


def _video(path: Path, size, n=30) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for t in range(n):
        frame = np.full((size[1], size[0], 3), (t * 7) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def _project(d: Path, *, processed=True):
    proj = ws.Project.create(d / "ws", task="reach", bodyparts=BODYPARTS)
    proj.add_video(_video(d / "o" / "Clip.mp4", (160, 120)), link="copy")
    if processed:
        proj.add_video(_video(d / "p" / "Clip.mp4", (80, 60)), kind="processed", link="copy")
    frames_mod.extract_frames(proj, "clip", n=3)                       # img0005, img0015, img0025
    return proj


def _model(proj, d: Path, model_id: str, frames: str | None):
    train = d / f"train-{model_id}"
    train.mkdir()
    (train / "pytorch_config.yaml").write_text(yaml.safe_dump(
        {"net_type": "resnet_50", "metadata": {"bodyparts": BODYPARTS, "unique_bodyparts": []}}))
    (train / "snapshot-best-010.pt").write_bytes(b"w")
    return ws.ModelBundle.from_train_dir(proj.layout.model_dir(model_id), train, model_id=model_id, frames=frames)


def _fake_run(seen):
    """A model that puts the snout at (10, 20), sure, and the paw at (30, 40), unsure."""

    def run(bundle, paths, *, device=None):
        seen.append((bundle.card.model_id, [Path(p) for p in paths]))
        rows = []
        for position, _ in enumerate(paths):
            rows.append((position, "single", "snout", 10.0, 20.0, 0.9))
            rows.append((position, "single", "paw", 30.0, 40.0, 0.2))
        return pd.DataFrame(rows, columns=["frame", "individual", "bodypart", "x", "y", "likelihood"])

    return run


def _run_cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(argv)
    return code, buf.getvalue()


def test_frames_are_named_or_numbered():
    assert prop.frame_numbers(["img0042.png", "x/img0007.png"], [5]) == {
        "img0042.png": 42, "img0007.png": 7, "img0005.png": 5}
    try:
        prop.frame_numbers(["frame.png"])
    except ValueError as err:
        assert "not the name of an extracted frame" in str(err)
    else:
        raise AssertionError("expected ValueError")


def test_the_latest_model_runs_on_its_frame_set_and_its_markers_are_proposed():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project(d)
        _model(proj, d, "20261101-m1", "original")
        _model(proj, d, "20261102-m2", "processed")
        seen = []
        summary = prop.propose_frames(proj, "clip", images=["img0015.png"], _run=_fake_run(seen))

        assert seen == [("20261102-m2", [proj.layout.frames_dir("clip", "processed") / "img0015.png"])]
        assert summary["model"] == "20261102-m2" and summary["placed"] == 1 and summary["labeled"] == []
        proposals = read_proposals(proj, "clip").set_index(["image", "bodypart"])
        assert set(proposals.index.get_level_values("image")) == {"img0015.png"}
        assert tuple(proposals.loc[("img0015.png", "snout"), ["x", "y"]]) == (20.0, 40.0)   # processed -> original
        assert np.isnan(proposals.loc[("img0015.png", "paw"), "x"])                       # below pcutoff
        assert proposals.loc[("img0015.png", "paw"), "likelihood"] == 0.2                 # ...kept

        # a model trained on the originals runs on them, positions as they are
        seen.clear()
        prop.propose_frames(proj, "clip", frames=[25], model_id="20261101-m1", min_likelihood=0.0,
                            _run=_fake_run(seen))
        assert seen[0][1] == [proj.layout.frames_dir("clip", "original") / "img0025.png"]
        proposals = read_proposals(proj, "clip").set_index(["image", "bodypart"])
        assert set(proposals.index.get_level_values("image")) == {"img0015.png", "img0025.png"}   # both kept
        assert tuple(proposals.loc[("img0025.png", "paw"), ["x", "y"]]) == (30.0, 40.0)


def test_a_model_that_does_not_say_uses_the_processed_frames_when_there_are_any():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project(d)
        bundle = _model(proj, d, "m1", None)
        assert prop.model_frames_kind(proj, "clip", bundle) == "processed"
        lone = _project(d / "lone", processed=False)
        assert prop.model_frames_kind(lone, "clip", bundle) == "original"


def test_labeled_frames_are_skipped_and_the_model_is_not_run_for_none():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project(d)
        _model(proj, d, "m1", "processed")
        write_labels_parquet(pd.DataFrame({"image": "img0005.png", "individual": "single", "bodypart": BODYPARTS,
                                           "x": [1.0, 2.0], "y": [3.0, 4.0]}), proj.layout.labels_parquet("clip"))
        seen = []
        summary = prop.propose_frames(proj, "clip", images=["img0005.png"], _run=_fake_run(seen))
        assert seen == [] and summary["labeled"] == ["img0005.png"] and summary["target"] is None
        assert not proj.layout.proposals_parquet("clip").exists()

        code, out = _run_cli(["propose", "clip", "--image", "img0005.png", "--project", str(proj.root)])
        assert code == 0 and "img0005.png already labeled; proposals are for unlabeled frames" in out
        assert "--relabel" in out


def test_relabel_proposes_for_labeled_frames_and_leaves_their_labels():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project(d)
        _model(proj, d, "m1", "processed")
        labels = pd.DataFrame({"image": "img0005.png", "individual": "single", "bodypart": BODYPARTS,
                               "x": [1.0, 2.0], "y": [3.0, 4.0]})
        write_labels_parquet(labels, proj.layout.labels_parquet("clip"))
        seen = []
        summary = prop.propose_frames(proj, "clip", images=["img0005.png"], relabel=True, _run=_fake_run(seen))

        assert seen == [("m1", [proj.layout.frames_dir("clip", "processed") / "img0005.png"])]   # processed frame
        assert summary["labeled"] == ["img0005.png"] and summary["relabel"] and summary["placed"] == 1
        proposals = read_proposals(proj, "clip").set_index(["image", "bodypart"])
        assert tuple(proposals.loc[("img0005.png", "snout"), ["x", "y"]]) == (20.0, 40.0)   # scaled to original
        saved = pd.read_parquet(proj.layout.labels_parquet("clip"))
        assert sorted(saved["x"]) == [1.0, 2.0]                                               # labels untouched

        real = prop.run_model
        prop.run_model = lambda bundle, paths, device=None: _fake_run([])(bundle, paths)
        try:
            code, out = _run_cli(["propose", "clip", "--image", "img0005.png", "--relabel",
                                  "--project", str(proj.root)])
        finally:
            prop.run_model = real
        assert code == 0 and "already labeled" not in out and "proposed 1 marker(s) on img0005.png" in out


def test_a_frame_whose_markers_are_all_unsure_says_how_to_place_them():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project(d)
        _model(proj, d, "m1", "processed")
        real = prop.run_model
        prop.run_model = lambda bundle, paths, device=None: _fake_run([])(bundle, paths).assign(likelihood=0.1)
        try:
            code, out = _run_cli(["propose", "clip", "--image", "img0015.png", "--project", str(proj.root)])
        finally:
            prop.run_model = real
        assert code == 0 and "proposed 0 marker(s)" in out and "none reached the pcutoff 0.6" in out


def test_what_cannot_be_proposed_is_said():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project(d)
        root = str(proj.root)
        code, out = _run_cli(["propose", "clip", "--frame", "15", "--project", root])
        assert code == 2 and "has no trained model yet" in out
        _model(proj, d, "m1", "processed")
        code, out = _run_cli(["propose", "clip", "--frame", "16", "--project", root])
        assert code == 2 and "img0016.png not extracted" in out
        code, out = _run_cli(["propose", "clip", "--project", root])
        assert code == 2 and "name a frame" in out


def test_a_model_imported_from_another_project_proposes_and_keeps_its_training_list():
    import json

    from deeplabcut.workspace.manifest import write_manifest

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rats = _project(d / "rats")
        bundle = _model(rats, d, "m1", "processed")
        bundle.card.train_run_id = "r1"  # trained before bundles listed their frames: the run says
        write_manifest(bundle.path / "model.toml", bundle.card.to_dict())
        annotations = rats.layout.run_dir("train", "r1") / "dataset" / "annotations"
        annotations.mkdir(parents=True)
        (annotations / "train.json").write_text(json.dumps({"images": [{"file_name": "clip/img0005.png"}]}))
        mice = _project(d / "mice")
        root = str(mice.root)

        code, out = _run_cli(["models", root, "--import", str(rats.root)])
        assert code == 0 and "imported model m1" in out and "trained on 1 frame(s)" in out, out
        imported = ws.ModelBundle.from_project(mice, "m1")
        assert imported.train_frames() == ["clip/img0005.png"]  # without the rats' project
        assert not any(p.name.endswith(".part") for p in mice.layout.models_dir.iterdir())
        assert mice.models() == ["m1"] and out.rstrip().endswith("bottom-up")

        seen = []
        summary = prop.propose_frames(mice, "clip", images=["img0015.png"], _run=_fake_run(seen))
        assert summary["model"] == "m1" and seen and seen[0][0] == "m1"

        code, out = _run_cli(["models", root, "--import", str(rats.layout.model_dir("m1"))])
        assert code == 2 and "already has model m1" in out
        other = ws.Project.create(d / "other", task="reach", bodyparts=["nose"])
        code, out = _run_cli(["models", str(other.root), "--import", str(rats.root)])
        assert code == 2 and "this project labels nose" in out
        code, out = _run_cli(["models", root, "--import", str(rats.root), "--model-id", "m9"])
        assert code == 2 and "has no model m9" in out
        code, out = _run_cli(["models", root, "--model-id", "m1"])
        assert code == 2 and "with --import" in out


def test_frame_numbers_are_named_as_the_extracted_frames_are():
    # a video of 10,000 frames or more names its frames with five digits or more
    assert prop.frame_numbers(frames=[42], extracted=["img00042.png", "img10001.png"]) == {"img00042.png": 42}
    assert prop.frame_numbers(frames=[7], extracted=["img00042.png"]) == {"img0007.png": 7}


def test_many_frames_run_in_chunks_with_progress_and_from_a_list():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = ws.Project.create(d / "ws", task="reach", bodyparts=BODYPARTS)
        proj.add_video(_video(d / "o" / "Clip.mp4", (160, 120), n=60), link="copy")
        frames_mod.extract_frames(proj, "clip", n=20)
        _model(proj, d, "m1", "original")
        names = sorted(p.name for p in proj.layout.frames_dir("clip", "original").glob("*.png"))
        seen, steps = [], []
        summary = prop.propose_frames(proj, "clip", images=names, _run=_fake_run(seen),
                                      progress=lambda done, total: steps.append((done, total)))
        assert [len(paths) for _, paths in seen] == [8, 8, 4]  # CHUNK at a time
        assert steps == [(0, 20), (8, 20), (16, 20), (20, 20)] and summary["placed"] == 20
        assert set(read_proposals(proj, "clip")["image"]) == set(names)

        listing = d / "frames.txt"
        listing.write_text("# frames to label\n" + "\n".join(names[:3]) + "\n\n")
        assert prop.read_image_list(str(listing)) == names[:3]
        import deeplabcut.workspace.propose as module

        saved = module.run_model
        module.run_model = lambda bundle, paths, *, device=None, runners=None: _fake_run([])(bundle, paths)
        try:
            code, out = _run_cli(["propose", "clip", "--images-from", str(listing), "--relabel",
                                  "--project", str(proj.root)])
        finally:
            module.run_model = saved
        lines = out.strip().splitlines()
        assert code == 0 and lines[:2] == ["progress 0/3", "progress 3/3"]
        assert lines[-1].startswith("clip: model m1 proposed 3 marker(s) on ")


def test_the_server_keeps_the_model_and_answers_each_request():
    import json

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project(d)
        _model(proj, d, "m1", "original")
        seen, replies = [], []
        requests = [
            json.dumps({"id": 1, "video": "clip", "images": ["img0005.png"], "pcutoff": 0.1}),
            "not json",
            json.dumps({"id": 2, "video": "clip", "images": ["img9999.png"]}),
            json.dumps({"id": 3, "video": "clip", "frames": [15, 25]}),
            json.dumps({"quit": True}),
            json.dumps({"id": 4, "video": "clip", "images": ["img0005.png"]}),  # after quit: not read
        ]
        loaded = []
        saved = prop.resolve_model
        prop.resolve_model = lambda project, model_id=None: loaded.append(model_id) or saved(project, model_id)
        try:
            answered = prop.serve(proj, iter(requests), replies.append, _run=_fake_run(seen))
        finally:
            prop.resolve_model = saved
        assert answered == 3 and loaded == [None]  # the model was loaded once
        done = [r for r in replies if "ok" in r]
        assert done[0] == {"id": 1, "ok": True, "placed": 2, "target": str(proj.layout.proposals_parquet("clip")),
                           "model": "m1", "frames": ["img0005.png"], "labeled": []}
        assert done[1]["ok"] is False and "not a JSON request" in done[1]["error"]
        assert done[2] == {"id": 2, "ok": False, "error": done[2]["error"]} and "not extracted" in done[2]["error"]
        assert done[3]["ok"] and done[3]["frames"] == ["img0015.png", "img0025.png"]
        assert {"id": 3, "progress": [2, 2]} in replies


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            passed += 1
    print(f"propose: {passed}/{passed} checks passed")
