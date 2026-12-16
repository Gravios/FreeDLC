#
# FreeDLC workspace layer -- groups of videos
#
"""Tests for deeplabcut.workspace.groups and the split per group. No torch.

Standalone: ``python tests/workspace/test_groups.py`` -> ``groups: N/N checks passed``.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path

import pandas as pd

from deeplabcut import workspace as ws
from deeplabcut.workspace import cli, coco_export
from deeplabcut.workspace.groups import OTHER, Groups, parse_groups
from deeplabcut.workspace.schema import ProjectConfig

GROUPS = {"white": ["thakorn-wl-*"], "brown": ["thakorn-br-*", "pilot-br-*"]}


def _coco(counts: dict[str, int]) -> dict:
    """Images ``<video>/img<i>.png``, ``counts[video]`` of them per video, one annotation each."""
    images, annotations = [], []
    for video, n in counts.items():
        for i in range(n):
            image_id = len(images)
            images.append({"id": image_id, "file_name": f"{video}/img{i:04d}.png"})
            annotations.append({"id": image_id, "image_id": image_id})
    return {"images": images, "annotations": annotations, "categories": []}


def _video_of(name: str) -> str:
    return name.split("/", 1)[0]


def _tested(test: dict, groups: Groups) -> dict[str, int]:
    out: dict[str, int] = {}
    for im in test["images"]:
        group = groups.group_of(_video_of(im["file_name"]))
        out[group] = out.get(group, 0) + 1
    return out


def test_groups_match_patterns_in_order_and_the_rest_is_other():
    groups = parse_groups({"white": "thakorn-wl-*", "all-thakorn": ["thakorn-*"]})
    assert groups.group_of("thakorn-wl-ra14-cam1") == "white"  # the first group that matches
    assert groups.group_of("thakorn-br-ra02-cam1") == "all-thakorn"
    assert groups.group_of("pilot-01") == OTHER
    assert groups.names() == ["white", "all-thakorn", OTHER]
    assert not parse_groups({}).by_patterns and parse_groups(None) == Groups()


def test_by_default_a_videos_group_is_the_lab_of_lab_experimenter_subject():
    groups = parse_groups(None)
    assert groups.group_of("stanford-jg-ra14") == "stanford"
    assert groups.group_of("thakorn-wl-ra02-cam1") == "thakorn"  # the subject takes the rest
    assert groups.group_of("track01") == OTHER and groups.group_of("track-01") == OTHER  # not three fields
    assert groups.names(["stanford-jg-ra14", "thakorn-wl-1", "x"]) == ["stanford", "thakorn", OTHER]


def test_the_naming_scheme_and_the_field_are_set_in_project_toml():
    groups = parse_groups({"naming": "<subject>_<session>_<camera>", "by": "session"})
    assert groups.group_of("ra14_day3_cam1") == "day3" and groups.group_of("ra14-day3") == OTHER
    assert parse_groups({"naming": "<setup>.<subject>"}).group_of("treadmill.ra2") == "treadmill"  # first field
    assert parse_groups({"by": "experimenter"}).group_of("stanford-jg-ra14") == "jg"


def test_bad_groups_tables_are_refused():
    for table in ({"other": ["x-*"]}, {"white": []}, {"white": [3]}, {"white": [""]}, ["white"],
                  {"naming": "plain"}, {"naming": "<a>-<a>"}, {"by": "cohort"}, {"naming": 3}):
        try:
            parse_groups(table)
        except ValueError:
            continue
        raise AssertionError(f"accepted {table!r}")


def test_project_toml_keeps_groups_and_leaves_out_an_empty_table():
    config = ProjectConfig(task="t", bodyparts=["snout"], groups=GROUPS)
    data = config.to_dict()
    assert data["groups"] == GROUPS
    assert ProjectConfig.from_dict(data).video_groups.group_of("pilot-br-7") == "brown"
    assert "groups" not in ProjectConfig(task="t", bodyparts=["snout"]).to_dict()
    try:
        ProjectConfig(task="t", bodyparts=["snout"], groups={"white": []})
    except ValueError:
        pass
    else:
        raise AssertionError("an empty pattern list was accepted")


def test_each_group_gives_its_share_of_test_frames():
    groups = parse_groups(GROUPS)
    coco = _coco({"thakorn-wl-ra14": 100, "thakorn-wl-ra15": 100, "thakorn-br-ra02": 20, "pilot-br-3": 20,
                  "odd-video": 3})
    train, test = coco_export.split_coco(coco, train_fraction=0.95, seed=0,
                                         group_of=lambda name: groups.group_of(_video_of(name)))
    assert _tested(test, groups) == {"white": 10, "brown": 2, OTHER: 1}  # 5% each; the 3 frames of other: 1
    assert len(train["images"]) + len(test["images"]) == len(coco["images"])
    assert not {im["id"] for im in train["images"]} & {im["id"] for im in test["images"]}
    again, _ = coco_export.split_coco(coco, train_fraction=0.95, seed=0,
                                      group_of=lambda name: groups.group_of(_video_of(name)))
    assert again == train  # deterministic


def test_a_random_split_can_miss_a_small_group_entirely():
    """Why groups: without them, a group of 10 frames among 400 is often not tested at all."""
    groups = parse_groups(GROUPS)
    coco = _coco({"thakorn-wl-ra14": 390, "thakorn-br-ra02": 10})
    missed = sum(
        "brown" not in _tested(coco_export.split_coco(coco, train_fraction=0.95, seed=seed)[1], groups)
        for seed in range(20)
    )
    assert missed > 0
    for seed in range(20):
        _, test = coco_export.split_coco(coco, train_fraction=0.95, seed=seed,
                                         group_of=lambda name: groups.group_of(_video_of(name)))
        assert _tested(test, groups).get("brown", 0) >= 1


def test_the_training_list_stays_out_of_the_test_set_per_group():
    groups = parse_groups(GROUPS)
    coco = _coco({"thakorn-wl-ra14": 40, "thakorn-br-ra02": 4})
    keep = {f"thakorn-br-ra02/img{i:04d}.png" for i in range(3)}  # three of the four brown frames
    _, test = coco_export.split_coco(coco, train_fraction=0.95, seed=0, keep_in_train=keep,
                                     group_of=lambda name: groups.group_of(_video_of(name)))
    tested = {im["file_name"] for im in test["images"]}
    assert not tested & keep and _tested(test, groups) == {"white": 2}  # one brown left: not split off
    all_kept = {im["file_name"] for im in coco["images"]}
    try:
        coco_export.split_coco(coco, keep_in_train=all_kept, group_of=lambda name: groups.group_of(_video_of(name)))
    except ValueError:
        pass
    else:
        raise AssertionError("everything kept in training was accepted")


def test_without_groups_the_split_is_the_one_it_always_was():
    coco = _coco({"a": 30, "b": 30})
    before = coco_export.split_coco(coco, train_fraction=0.9, seed=3)
    assert coco_export.split_coco(coco, train_fraction=0.9, seed=3, group_of=None) == before


def test_export_splits_per_group_and_videos_lists_the_groups():
    with tempfile.TemporaryDirectory() as d:
        proj = ws.Project.create(Path(d) / "ws", task="reach", bodyparts=["snout"])
        counts = {"thakorn-wl-ra14": 60, "thakorn-br-ra02": 8}
        frames_by_video = {}
        for vid, n in counts.items():
            frames = proj.layout.frames_dir(vid)
            frames.mkdir(parents=True)
            names = [f"img{i:04d}.png" for i in range(n)]
            for name in names:
                (frames / name).write_bytes(b"px")
            frames_by_video[vid] = pd.DataFrame(
                [{"image": name, "individual": "single", "bodypart": "snout", "x": 1.0, "y": 1.0} for name in names]
            )
        _, test_json = coco_export.export_coco_dataset(
            proj, Path(d) / "dataset", video_ids=list(counts), train_fraction=0.95, seed=0,
            labels_provider=lambda p, v: frames_by_video[v], groups=parse_groups(GROUPS),
        )
        tested = [_video_of(im["file_name"]) for im in json.loads(test_json.read_text())["images"]]
        assert tested.count("thakorn-wl-ra14") == 3 and tested.count("thakorn-br-ra02") == 1


def test_fdlc_videos_shows_each_videos_group():
    from deeplabcut.workspace.manifest import read_manifest, write_manifest

    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "ws"
        proj = ws.Project.create(root, task="reach", bodyparts=["snout"])
        data = read_manifest(proj.layout.project_toml)
        data["groups"] = GROUPS
        write_manifest(proj.layout.project_toml, data)
        for vid in ("thakorn-wl-ra14", "pilot-01"):
            proj.layout.frames_dir(vid).mkdir(parents=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["videos", str(root)])
        out = buf.getvalue()
        lines = {line.split()[0]: line for line in out.splitlines()[1:] if line.strip()}
        assert "group" in out.splitlines()[0]
        assert lines["thakorn-wl-ra14"].rstrip().endswith("white") and lines["pilot-01"].rstrip().endswith(OTHER)


def test_by_default_stanford_and_track_videos_are_split_alike():
    groups = parse_groups(None)
    coco = _coco({"stanford-jg-ra14": 120, "stanford-jg-ra15": 80, "track-wl-ra02": 30, "track-wl-ra03": 10})
    train, test = coco_export.split_coco(coco, train_fraction=0.9, seed=0,
                                         group_of=lambda name: groups.group_of(_video_of(name)))
    assert _tested(test, groups) == {"stanford": 20, "track": 4}  # 10% of each


def test_export_uses_the_default_grouping_and_one_group_keeps_the_plain_split():
    with tempfile.TemporaryDirectory() as d:
        proj = ws.Project.create(Path(d) / "ws", task="reach", bodyparts=["snout"])
        counts = {"stanford-jg-ra14": 40, "track-wl-ra02": 4}
        labels = {}
        for vid, n in counts.items():
            frames = proj.layout.frames_dir(vid)
            frames.mkdir(parents=True)
            names = [f"img{i:04d}.png" for i in range(n)]
            for name in names:
                (frames / name).write_bytes(b"px")
            labels[vid] = pd.DataFrame(
                [{"image": name, "individual": "single", "bodypart": "snout", "x": 1.0, "y": 1.0} for name in names]
            )
        _, test_json = coco_export.export_coco_dataset(
            proj, Path(d) / "grouped", video_ids=list(counts), train_fraction=0.95, seed=0,
            labels_provider=lambda p, v: labels[v],
        )
        tested = [_video_of(im["file_name"]) for im in json.loads(test_json.read_text())["images"]]
        assert tested.count("stanford-jg-ra14") == 2 and tested.count("track-wl-ra02") == 1

        _, one_json = coco_export.export_coco_dataset(  # one lab only: the split it always was
            proj, Path(d) / "one", video_ids=["stanford-jg-ra14"], train_fraction=0.95, seed=0,
            labels_provider=lambda p, v: labels[v],
        )
        coco = coco_export.labels_to_coco({"stanford-jg-ra14": labels["stanford-jg-ra14"]}, ["snout"])
        _, plain = coco_export.split_coco(coco, train_fraction=0.95, seed=0)
        assert [im["file_name"] for im in json.loads(one_json.read_text())["images"]] == [
            im["file_name"] for im in plain["images"]]


def test_train_and_test_both_hold_frames_of_every_group():
    groups = parse_groups(None)
    coco = _coco({"stanford-jg-ra14": 50, "track-wl-ra02": 2, "track-wl-ra03": 1, "other-lab-x": 2})
    for fraction in (0.95, 0.5, 0.05):
        train, test = coco_export.split_coco(coco, train_fraction=fraction, seed=1,
                                             group_of=lambda name: groups.group_of(_video_of(name)))
        assert set(_tested(train, groups)) == set(_tested(test, groups)) == {"stanford", "track", "other"}, fraction


def _run_smoke() -> int:
    checks = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for chk in checks:
        chk()
    print(f"groups: {len(checks)}/{len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_smoke())
