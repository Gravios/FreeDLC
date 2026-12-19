"""Frame extraction and the annotate orchestration (napari launch stubbed).

The napari viewer needs Qt, which is not available here, so ``annotate_video`` takes an
injectable ``_launch``; these tests substitute a fake that saves ``labels.parquet`` in
the annotation folder the way napari-freedlc does, exercising extract -> migrate any old
staging -> open -> prune proposals around the GUI.
Frame extraction itself is real (cv2), run on a tiny synthetic video.

Run via ``tests/workspace/run_all.sh`` or directly.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from deeplabcut.workspace import Project
from deeplabcut.workspace import annotate as ann
from deeplabcut.workspace import frames as frames_mod

BODYPARTS = ["snout", "paw"]


def _make_video(path: Path, *, n_frames: int = 50, size=32) -> Path:
    """Write a tiny mp4 whose frames change over time (so kmeans has something to cluster).

    ``size`` is an int (square) or a ``(width, height)`` tuple.
    """
    import cv2

    w, h = (size, size) if isinstance(size, int) else size
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for i in range(n_frames):
        frame = np.full((h, w, 3), (i * 5) % 255, dtype=np.uint8)
        frame[: h // 2, : w // 2] = (255 - (i * 5) % 255)
        writer.write(frame)
    writer.release()
    return path


def _project_with_video(root: Path, *, n_frames: int = 50):
    """Create a workspace project with one registered (copied) synthetic video."""
    proj = Project.create(root / "ws", task="reach", bodyparts=BODYPARTS)
    src = _make_video(root / "raw" / "Clip 01.mp4", n_frames=n_frames)
    vid = proj.add_video(src, link="copy")
    return proj, vid


# ------------------------------------------------------------- resolve_media
def test_resolve_media_finds_registered_video():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        media = frames_mod.resolve_media(proj, vid)
        assert media.is_file() and media.name == f"{vid}{media.suffix}"


def test_resolve_media_rejects_unregistered():
    with tempfile.TemporaryDirectory() as d:
        proj = Project.create(Path(d) / "ws", task="reach", bodyparts=BODYPARTS)
        try:
            frames_mod.resolve_media(proj, "ghost")
        except FileNotFoundError as err:
            assert "not registered" in str(err)
        else:
            raise AssertionError("expected FileNotFoundError")


# ------------------------------------------------------------ extract_frames
def test_extract_uniform_writes_n_frames():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        written = frames_mod.extract_frames(proj, vid, n=10, mode="uniform")
        assert len(written) == 10
        assert all(p.suffix == ".png" and p.name.startswith("img") for p in written)
        assert written == sorted(written)                        # names sort in frame order
        assert all(p.parent == proj.layout.frames_dir(vid) for p in written)


def test_extract_is_idempotent_without_overwrite():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        first = frames_mod.extract_frames(proj, vid, n=8, mode="uniform")
        again = frames_mod.extract_frames(proj, vid, n=999, mode="uniform")   # n ignored: frames exist
        assert again == first


def test_extract_overwrite_replaces():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        frames_mod.extract_frames(proj, vid, n=8, mode="uniform")
        redone = frames_mod.extract_frames(proj, vid, n=5, mode="uniform", overwrite=True)
        assert len(redone) == 5
        assert len(list(proj.layout.frames_dir(vid).glob("*.png"))) == 5   # stale ones gone


def test_extract_kmeans_selects_frames():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d), n_frames=60)
        written = frames_mod.extract_frames(proj, vid, n=6, mode="kmeans")
        assert 1 <= len(written) <= 6                            # clusters may merge; never more than n
        assert all(p.parent == proj.layout.frames_dir(vid) for p in written)


def test_extract_rejects_bad_mode():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        try:
            frames_mod.extract_frames(proj, vid, mode="magic")
        except ValueError as err:
            assert "mode must be" in str(err)
        else:
            raise AssertionError("expected ValueError")


def test_uniform_indices_are_spread():
    idx = frames_mod._frame_indices_uniform(100, 5)
    assert idx == sorted(idx) and len(set(idx)) == 5
    assert idx[0] > 0 and idx[-1] < 100                          # not clamped to the ends


# ------------------------------------------------------- resolve_video_id
def test_resolve_video_id_by_id_and_by_path():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        assert ann.resolve_video_id(proj, vid) == vid
        # a path whose stem slugifies to the id also resolves
        assert ann.resolve_video_id(proj, "/somewhere/Clip 01.mp4") == vid


def test_resolve_video_id_unknown():
    with tempfile.TemporaryDirectory() as d:
        proj = Project.create(Path(d) / "ws", task="reach", bodyparts=BODYPARTS)
        try:
            ann.resolve_video_id(proj, "nope")
        except FileNotFoundError as err:
            assert "no registered video" in str(err)
        else:
            raise AssertionError("expected FileNotFoundError")


# ------------------------------ full orchestration with napari stubbed out
def _save_labels(annotation_dir: Path, long: pd.DataFrame) -> None:
    """Save labels the way napari-freedlc does: labels.parquet in original pixels, and a labels.toml."""
    from deeplabcut.workspace.annotations import write_labels_parquet
    from deeplabcut.workspace.manifest import write_manifest
    from deeplabcut.workspace.schema import LabelsRecord

    write_labels_parquet(long, annotation_dir / "labels.parquet")
    write_manifest(annotation_dir / "labels.toml",
                   LabelsRecord(video_id=annotation_dir.name, space="original").to_dict())


def _fake_napari_at(annotation_dir: Path, *, x: float, y: float) -> None:
    """Stand in for the GUI: label every frame, every marker at (x, y), and save."""
    images = sorted(p.name for p in (annotation_dir / "frames" / "original").glob("*.png"))
    _save_labels(annotation_dir, pd.DataFrame([
        {"image": name, "individual": "single", "bodypart": bp, "x": x, "y": y}
        for name in images for bp in BODYPARTS]))


def _fake_napari_that_labels(annotation_dir: Path) -> None:
    images = sorted(p.name for p in (annotation_dir / "frames" / "original").glob("*.png"))
    _save_labels(annotation_dir, pd.DataFrame([
        {"image": name, "individual": "single", "bodypart": bp, "x": float(10 * i + j), "y": float(5 * i + j)}
        for i, name in enumerate(images) for j, bp in enumerate(BODYPARTS)]))


def test_annotate_opens_napari_on_the_video_folder_with_its_frames():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        seen = {}

        def launch(folder):
            seen["folder"] = folder
            seen["frames"] = sorted(p.name for p in (folder / "frames" / "original").glob("*.png"))

        ann.annotate_video(proj, vid, n=6, _launch=launch)
        assert seen["folder"] == proj.layout.annotation_dir(vid)
        assert len(seen["frames"]) == 6                                 # extracted before napari opens
        assert not (proj.root / ann.STAGING_DIRNAME).exists()           # nothing staged


def test_annotate_video_full_loop_ingests_labels():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        returned = ann.annotate_video(proj, vid, n=8, _launch=_fake_napari_that_labels)
        assert returned == vid
        labels = proj.layout.labels_parquet(vid)
        assert labels.is_file()                                   # labels saved in the workspace
        df = pd.read_parquet(labels)
        assert set(df["bodypart"]) == set(BODYPARTS)
        assert (proj.layout.frames_dir(vid)).is_dir()
        assert proj.labels_record(vid).space == "original"       # no processed video: unscaled
        assert proj.layout.labels_toml(vid).is_file()


def test_annotate_video_no_labels_saved_is_graceful():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        # a launch that saves nothing (user closed without labelling)
        returned = ann.annotate_video(proj, vid, n=8, _launch=lambda folder: None)
        assert returned == vid
        assert not proj.layout.labels_parquet(vid).is_file()     # nothing saved, no crash


def test_annotate_resolves_via_path_argument():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        returned = ann.annotate_video(proj, "/anywhere/Clip 01.mp4", n=6,
                                      _launch=_fake_napari_that_labels)
        assert returned == vid


# ------------------------------------------------ original/processed split + scale
def _project_with_pair(root: Path, *, orig=(160, 120), proc=(80, 30), n_frames=40):
    """Project with a mirrored original+processed video at deliberately anisotropic sizes."""
    proj = Project.create(root / "ws", task="reach", bodyparts=BODYPARTS)
    o = _make_video(root / "orig" / "Clip 01.mp4", n_frames=n_frames, size=orig)
    p = _make_video(root / "proc" / "Clip 01.mp4", n_frames=n_frames, size=proc)
    proj.add_video(o, link="copy")                    # -> original (default)
    proj.add_video(p, kind="processed", link="copy")
    return proj, "clip-01"


def test_add_video_probes_dimensions():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        rec = proj.video_record(vid, "original")
        assert rec.width and rec.height                   # populated by the cv2 probe


def test_original_and_processed_are_separate_shelves():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_pair(Path(d))
        assert proj.videos("original") == [vid]
        assert proj.videos("processed") == [vid]
        assert proj.has_video(vid, "original") and proj.has_video(vid, "processed")


def test_annotation_scale_is_anisotropic():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_pair(Path(d), orig=(160, 120), proc=(80, 30))
        sx, sy = proj.annotation_scale(vid)
        assert abs(sx - 0.5) < 1e-9 and abs(sy - 0.25) < 1e-9   # 80/160, 30/120 -- x != y


def test_annotation_scale_identity_without_processed():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        assert proj.annotation_scale(vid) == (1.0, 1.0)


def test_extract_writes_both_frame_sets():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_pair(Path(d))
        written = frames_mod.extract_frames(proj, vid, n=6, mode="uniform")
        orig = sorted(proj.layout.frames_dir(vid, "original").glob("*.png"))
        proc = sorted(proj.layout.frames_dir(vid, "processed").glob("*.png"))
        assert written == orig
        assert [p.name for p in orig] == [p.name for p in proc]     # same indices in both
        # processed frames are actually smaller
        import cv2
        assert cv2.imread(str(proc[0])).shape[1] < cv2.imread(str(orig[0])).shape[1]


def test_annotate_stores_labels_in_the_pixels_they_were_drawn_in():
    """A processed counterpart does not change what annotate stores; training converts."""
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_pair(Path(d), orig=(160, 120), proc=(80, 30))

        def fake_launch(folder):
            # label every frame at a known ORIGINAL-space point, like napari would
            _fake_napari_at(folder, x=100.0, y=80.0)

        ann.annotate_video(proj, vid, n=5, _launch=fake_launch)
        df = pd.read_parquet(proj.layout.labels_parquet(vid))
        assert (df["x"].dropna().round(6) == 100.0).all()          # as placed, not scaled
        assert (df["y"].dropna().round(6) == 80.0).all()
        rec = proj.labels_record(vid)
        assert proj.layout.labels_toml(vid).is_file()
        assert (rec.space, rec.scale_x, rec.scale_y) == ("original", 1.0, 1.0)
        # the anisotropic scale is applied when the processed frames are asked for
        assert proj.labels_scale_to(vid, "processed") == (0.5, 0.25)   # 80/160, 30/120 -- x != y
        assert proj.labels_scale_to(vid, "original") == (1.0, 1.0)
        assert proj.label_frames_kind(vid) == "original"


# ---------------------------------------------- extract-frames --all (CLI)
def _run(argv):
    import contextlib
    import io

    from deeplabcut.workspace import cli

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(argv)
    return code, buf.getvalue()


def _project_with_n_videos(root: Path, ids, *, size=(160, 120)):
    proj = Project.create(root / "ws", task="reach", bodyparts=BODYPARTS)
    for name in ids:
        proj.add_video(_make_video(root / "raw" / f"{name}.mp4", n_frames=30, size=size), link="copy")
    return proj


def test_extract_all_covers_every_video():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project_with_n_videos(d, ["a", "b", "c"])
        code, out = _run(["extract", "--all", "--project", str(d / "ws"), "-n", "5"])
        assert code == 0, out
        assert "3/3 video(s)" in out
        for v in ("a", "b", "c"):
            assert len(list(proj.layout.frames_dir(v, "original").glob("*.png"))) == 5


def test_extract_all_and_video_are_mutually_exclusive():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _project_with_n_videos(d, ["a"])
        code, out = _run(["extract-frames", "a", "--all", "--project", str(d / "ws")])
        assert code == 2 and "not both" in out


def test_extract_requires_video_or_all():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _project_with_n_videos(d, ["a"])
        code, out = _run(["extract-frames", "--project", str(d / "ws")])
        assert code == 2 and "or --all" in out


def test_extract_all_on_empty_project():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        Project.create(Path(d) / "ws", task="reach", bodyparts=BODYPARTS)
        code, out = _run(["extract-frames", "--all", "--project", str(Path(d) / "ws")])
        assert code == 2 and "no registered videos" in out


def test_extract_single_video_still_works():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _project_with_n_videos(d, ["solo"])
        code, out = _run(["extract-frames", "solo", "--project", str(d / "ws"), "-n", "4"])
        assert code == 0 and "solo: extracted 4 frame(s)" in out


# ------------------------------------------- kmeans stride + parallel --jobs
def test_kmeans_stride_decodes_a_sample_not_every_frame():
    # a 300-frame clip; with a stride the sampled set is far smaller than 300
    idx_all = []
    idx_strided = []

    class _Cap:
        def __init__(self, sink):
            self.sink = sink
            self.pos = 0

        def set(self, prop, v):
            self.pos = int(v)
            self.sink.append(self.pos)

        def read(self):
            import numpy as np
            return True, np.zeros((8, 8, 3), np.uint8)

    frames_mod._frame_indices_kmeans(_Cap(idx_all), 300, 5, sample_stride=1, fps=30)
    frames_mod._frame_indices_kmeans(_Cap(idx_strided), 300, 5, sample_stride=30, fps=30)
    assert len(idx_all) == 300               # stride 1 touches every frame
    assert len(idx_strided) == 10            # stride 30 touches ~1/30
    assert len(idx_strided) < len(idx_all)


def test_kmeans_default_stride_is_about_one_per_second():
    # 600 frames at 30 fps -> default stride ~30 -> ~20 sampled, not 600
    touched = []

    class _Cap:
        def set(self, prop, v):
            touched.append(int(v))

        def read(self):
            import numpy as np
            return True, np.zeros((8, 8, 3), np.uint8)

    frames_mod._frame_indices_kmeans(_Cap(), 600, 5, sample_stride=None, fps=30)
    assert 10 <= len(touched) <= 60          # a per-second-ish sample, nowhere near 600


def test_kmeans_is_temporally_spread_despite_a_burst():
    # First 7.5% of the clip is a visually extreme "handling" burst; the rest is a
    # near-static scene. Global appearance k-means bunched picks into the burst
    # (adjacent-in-time frames); temporal stratification must spread them instead.
    total, burst_end, n = 1200, 90, 20

    class _BurstCap:
        def set(self, prop, v):
            self._i = int(v)

        def read(self):
            i = self._i
            if i < burst_end:                          # big fast-moving bright bar -> outliers
                f = np.full((24, 24, 3), 240, np.uint8)
                x = (i * 24) // burst_end
                f[:, max(0, x - 3):x + 3] = 10
                return True, f
            f = np.full((24, 24, 3), 90, np.uint8)     # near-static scene
            f[10:14, 10:14] = 200
            return True, f

    idx = frames_mod._frame_indices_kmeans(_BurstCap(), total, n, sample_stride=10, fps=30)
    assert len(idx) >= n - 2                                      # ~n frames, no collapse
    assert idx == sorted(idx)
    assert sum(i < burst_end for i in idx) <= 2                  # burst can't dominate (was ~5/20)
    assert idx[-1] - idx[0] >= 0.75 * total                      # picks span the timeline
    gaps = [b - a for a, b in zip(idx[:-1], idx[1:], strict=True)]
    assert max(gaps) <= 3 * (total / n)                          # no giant temporal hole


def test_extract_all_parallel_jobs():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project_with_n_videos(d, ["a", "b", "c", "d"])
        code, out = _run(["extract-frames", "--all", "-j", "2", "--project", str(d / "ws"), "-n", "5"])
        assert code == 0, out
        assert "4/4 video(s)" in out and "jobs: 2" in out
        for v in ("a", "b", "c", "d"):
            assert len(list(proj.layout.frames_dir(v, "original").glob("*.png"))) == 5


def test_parallel_and_serial_produce_same_frames():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = _project_with_n_videos(d, ["x", "y"])
        assert _run(["extract-frames", "--all", "-j", "2", "--project", str(d / "ws"), "-n", "6"])[0] == 0
        parallel = {v: sorted(p.name for p in proj.layout.frames_dir(v, "original").glob("*.png"))
                    for v in ("x", "y")}
        # wipe and redo serially
        for v in ("x", "y"):
            for f in proj.layout.frames_dir(v, "original").glob("*.png"):
                f.unlink()
        assert _run(["extract-frames", "--all", "-j", "1", "--project", str(d / "ws"), "-n", "6"])[0] == 0
        serial = {v: sorted(p.name for p in proj.layout.frames_dir(v, "original").glob("*.png"))
                  for v in ("x", "y")}
        assert parallel == serial          # parallelism changes speed, not output


# ------------------------------------------------- frames and links stay intact
def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _self_link(path: Path) -> None:
    """Replace ``path`` with a symlink to itself -- what the old ingest left behind."""
    path.unlink()
    path.symlink_to(path)


def test_annotate_leaves_frames_as_real_files():
    """Regression: ingesting through the old staging view replaced every frame with a self-link."""
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        before = {p.name: _sha(p) for p in frames_mod.extract_frames(proj, vid, n=6)}

        for _session in range(2):                                  # a second session must still open
            ann.annotate_video(proj, vid, _launch=_fake_napari_that_labels)
            frames = sorted(proj.layout.frames_dir(vid, "original").glob("*.png"))
            assert {p.name: _sha(p) for p in frames} == before     # same files, same pixels
            assert not any(p.is_symlink() for p in frames)


def test_annotate_restores_frames_destroyed_by_self_links():
    """A project already damaged by the old ingest heals on the next annotate, labels kept."""
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        ann.annotate_video(proj, vid, n=6, _launch=_fake_napari_that_labels)
        frames = sorted(proj.layout.frames_dir(vid, "original").glob("*.png"))
        before = {p.name: _sha(p) for p in frames}
        labels_before = pd.read_parquet(proj.layout.labels_parquet(vid))
        for p in frames:
            _self_link(p)
        assert not any(p.is_file() for p in frames)

        seen = {}

        def reopen(folder):
            seen["readable"] = sorted(p.name for p in (folder / "frames" / "original").glob("*.png") if p.is_file())
            seen["labels"] = (folder / "labels.parquet").is_file()

        ann.annotate_video(proj, vid, n=99, _launch=reopen)        # n ignored: selection is kept
        assert seen["readable"] == sorted(before)                  # the annotator sees every frame
        assert seen["labels"]                                      # ...and the earlier labels
        frames = sorted(proj.layout.frames_dir(vid, "original").glob("*.png"))
        assert {p.name: _sha(p) for p in frames} == before         # re-read from the same indices
        assert not any(p.is_symlink() for p in frames)
        pd.testing.assert_frame_equal(pd.read_parquet(proj.layout.labels_parquet(vid)), labels_before)


def test_extract_reports_unrestorable_frames():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        for p in frames_mod.extract_frames(proj, vid, n=4):
            _self_link(p)
        for media in proj.video_media_files(vid):                  # the video is gone too
            media.unlink()
        Path(proj.video_record(vid).source_path).unlink()
        try:
            frames_mod.extract_frames(proj, vid, n=4)
        except ValueError as err:
            assert "--overwrite" in str(err)
        else:
            raise AssertionError("expected ValueError")


def test_extract_leaves_external_dangling_links_alone():
    """A link to a missing file elsewhere may come back; it is not silently re-extracted."""
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        frames = frames_mod.extract_frames(proj, vid, n=4)
        elsewhere = Path(d) / "legacy" / frames[0].name
        frames[0].unlink()
        frames[0].symlink_to(elsewhere)
        assert frames_mod.extract_frames(proj, vid, n=4) == frames[1:]
        assert frames[0].is_symlink() and not frames[0].exists()


def test_processed_frames_backfilled_under_original_names():
    """A processed video registered after extraction still gets its frame set."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = Project.create(d / "ws", task="reach", bodyparts=BODYPARTS)
        vid = proj.add_video(_make_video(d / "raw" / "clip.mp4", size=(160, 120)), link="copy")
        orig = frames_mod.extract_frames(proj, vid, n=5)
        assert not proj.layout.frames_dir(vid, "processed").exists()

        proj.add_video(_make_video(d / "small" / "clip.mp4", size=(80, 60)), kind="processed", link="copy")
        assert frames_mod.extract_frames(proj, vid, n=5) == orig   # selection untouched
        proc = sorted(proj.layout.frames_dir(vid, "processed").glob("*.png"))
        assert [p.name for p in proc] == [p.name for p in orig]
        assert proj.label_frames_dir(vid) == proj.layout.frames_dir(vid, "processed")


def test_extract_overwrite_never_writes_through_a_link():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        frames = frames_mod.extract_frames(proj, vid, n=4)
        outside = Path(d) / "outside.png"
        outside.write_bytes(b"keep me")
        frames[0].unlink()
        frames[0].symlink_to(outside)
        redone = frames_mod.extract_frames(proj, vid, n=4, overwrite=True)
        assert outside.read_bytes() == b"keep me"
        assert [p.name for p in redone] == [p.name for p in frames]
        assert not any(p.is_symlink() for p in redone)


def test_resolve_media_ignores_video_toml():
    """``<id>.toml`` sits beside the media; it must never be mistaken for it."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj = Project.create(d / "ws", task="reach", bodyparts=BODYPARTS)
        src = _make_video(d / "raw" / "clip.mp4")
        ref = proj.add_video(src, link="reference", video_id="ref")
        assert frames_mod.resolve_media(proj, ref) == src.resolve()          # nothing materialized
        late = d / "raw" / "late.webm"                                       # sorts after "toml"
        late.write_bytes(src.read_bytes())
        vid = proj.add_video(late, link="symlink")
        assert frames_mod.resolve_media(proj, vid).name == "late.webm"


# ------------------------------------------------ extract --match-original
def _frame_sizes(directory: Path) -> set[tuple[int, int]]:
    import cv2

    return {cv2.imread(str(f)).shape[1::-1] for f in directory.glob("*.png")}


def test_match_original_rereads_processed_frames_from_the_new_video():
    """Replacing the processed video keeps the selection; only its frames are re-read."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj, vid = _project_with_pair(d, orig=(160, 120), proc=(80, 60))
        orig = frames_mod.extract_frames(proj, vid, n=5)
        before = {p.name: p.read_bytes() for p in orig}
        proc_dir = proj.layout.frames_dir(vid, "processed")
        assert _frame_sizes(proc_dir) == {(80, 60)}

        new = _make_video(d / "smaller" / "Clip 01.mp4", n_frames=40, size=(40, 30))
        proj.add_video(new, kind="processed", link="copy", exist_ok=True)

        assert frames_mod.extract_frames(proj, vid) == orig             # complete: nothing to fill in
        assert _frame_sizes(proc_dir) == {(80, 60)}                    # ...but read from the old video
        (proc_dir / "img9999.png").write_bytes(b"left over")           # matches no original

        assert frames_mod.extract_frames(proj, vid, match_original=True) == orig
        assert sorted(p.name for p in proc_dir.glob("*.png")) == sorted(before)
        assert _frame_sizes(proc_dir) == {(40, 30)}
        assert {p.name: p.read_bytes() for p in orig} == before         # originals untouched


def test_processed_frames_follow_a_processed_video_rewritten_at_the_same_size():
    """A video re-preprocessed in place (inverted, say) is newer than its frames: they are re-read on use."""
    import os
    import time

    import cv2

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj, vid = _project_with_pair(d, orig=(160, 120), proc=(80, 60))
        orig = frames_mod.extract_frames(proj, vid, n=5)
        before = {p.name: p.read_bytes() for p in orig}
        proc_dir = proj.layout.frames_dir(vid, "processed")
        media = frames_mod.resolve_media(proj, vid, "processed")
        then = time.time()
        os.utime(media, (then - 200, then - 200))                      # registered, then frames read
        for frame in proc_dir.glob("*.png"):
            os.utime(frame, (then - 100, then - 100))
        assert not frames_mod.processed_frames_outdated(proj, vid)

        # rewritten in place at the same size
        writer = cv2.VideoWriter(str(media), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 60))
        for _ in range(40):
            writer.write(np.full((60, 80, 3), 200, np.uint8))
        writer.release()
        assert frames_mod.processed_frames_outdated(proj, vid)
        code, out = _run(["videos", str(proj.root)])
        assert "newer than its processed frames" in out, out

        assert frames_mod.current_frames_dir(proj, vid, "processed") == proc_dir
        for frame in proc_dir.glob("*.png"):
            assert abs(float(cv2.imread(str(frame)).mean()) - 200) < 3, frame  # read from the new video
        assert not frames_mod.processed_frames_outdated(proj, vid)
        assert _frame_sizes(proc_dir) == {(80, 60)}
        assert {p.name: p.read_bytes() for p in orig} == before         # originals untouched
        assert frames_mod.current_frames_dir(proj, vid, "original") == proj.layout.frames_dir(vid, "original")


def test_match_original_needs_a_processed_video_and_keeps_the_selection():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        frames = frames_mod.extract_frames(proj, vid, n=4)
        try:
            frames_mod.extract_frames(proj, vid, match_original=True)
        except FileNotFoundError as err:
            assert "processed video" in str(err)
        else:
            raise AssertionError("expected FileNotFoundError")
        assert all(p.is_file() for p in frames)

    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_pair(Path(d))
        try:
            frames_mod.extract_frames(proj, vid, match_original=True, overwrite=True)
        except ValueError as err:
            assert "overwrite" in str(err)
        else:
            raise AssertionError("expected ValueError")


def test_match_original_without_frames_is_a_plain_extraction():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_pair(Path(d), proc=(80, 60))
        orig = frames_mod.extract_frames(proj, vid, n=4, match_original=True)
        assert len(orig) == 4
        assert _frame_sizes(proj.layout.frames_dir(vid, "processed")) == {(80, 60)}


def test_extract_match_original_cli():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj, vid = _project_with_pair(d, orig=(160, 120), proc=(80, 60))
        proj.add_video(_make_video(d / "orig" / "alone.mp4", n_frames=30), link="copy")   # no processed
        ws = str(d / "ws")
        assert _run(["extract", "--all", "--project", ws, "-n", "4"])[0] == 0
        proj.add_video(_make_video(d / "smaller" / "Clip 01.mp4", n_frames=40, size=(40, 30)),
                       kind="processed", link="copy", exist_ok=True)
        proc_dir = proj.layout.frames_dir(vid, "processed")

        code, out = _run(["extract", "--all", "--project", ws, "--match-original"])
        assert code == 0, out
        assert "skipping 1 video(s) with no processed video (e.g. alone)" in out
        assert f"{vid}: matched to the original 4 frame(s)" in out and "1/1 video(s)" in out
        assert _frame_sizes(proc_dir) == {(40, 30)}

        code, out = _run(["extract", "alone", "--project", ws, "--match-original"])
        assert code == 2 and "processed video 'alone' is not registered" in out
        code, out = _run(["extract", vid, "--project", ws, "--match-original", "--overwrite"])
        assert code == 2 and "give one" in out
        # the long name still works
        code, out = _run(["extract-frames", vid, "--project", ws, "--match-original"])
        assert code == 0 and str(proc_dir) in out


# ------------------------------------------------ extract --from-run
def _analyze_run(proj, video: Path, likelihood, *, pcutoff=0.6, bodyparts=BODYPARTS):
    """An analyze run whose pose for ``video`` has ``likelihood[frame]`` for every marker."""
    from deeplabcut.workspace.manifest import write_manifest

    run = proj.new_run("analyze", params={"pcutoff": pcutoff})
    out = run.dir / "clip-01"
    out.mkdir(parents=True)
    rows = [(f, "animal", bp, 10.0 + f, 5.0, float(lk)) for f, lks in enumerate(likelihood)
            for bp, lk in zip(bodyparts, lks, strict=True)]
    pd.DataFrame(rows, columns=["frame", "individual", "bodypart", "x", "y", "likelihood"]).to_parquet(
        out / "pose.parquet")
    write_manifest(out / "run.toml", {"run_id": "clip-01", "kind": "analyze", "inputs": [str(video)]})
    run.finish(outputs=[str(out / "pose.parquet")])
    return run


def test_frame_stats_counts_the_markers_a_labeled_video_draws():
    from deeplabcut.workspace import refine

    df = pd.DataFrame({"frame": [0, 0, 1, 1], "individual": "a", "bodypart": ["s", "p", "s", "p"],
                       "x": [1.0, np.nan, 1.0, 1.0], "y": 1.0, "likelihood": [0.9, 0.9, 0.6, 0.59]})
    stats = refine.frame_stats(df, 0.6)
    assert stats["shown"].tolist() == [1, 1]          # NaN position not drawn; 0.6 is drawn, 0.59 not


def test_pick_low_confidence_spreads_over_the_episodes():
    from deeplabcut.workspace import refine

    shown = np.full(1000, 15)
    shown[100:400] = 0                                # one long bad episode
    shown[700:760] = 1                                # and a fifth as long, milder one
    stats = pd.DataFrame({"shown": shown, "likelihood": np.linspace(0, 1, 1000)})
    picks, n_low = refine.pick_low_confidence(stats, 6, max_shown=5)
    assert n_low == 360 and len(picks) == 6
    assert all(100 <= f < 400 or 700 <= f < 760 for f in picks)
    assert min(np.diff(picks)) > 20                   # not six neighbours
    assert sum(700 <= f < 760 for f in picks) == 1     # picks follow how many frames failed

    picks, _ = refine.pick_low_confidence(stats, 400, max_shown=5, exclude=range(100, 400))
    assert picks == list(range(700, 760))             # fewer qualify than asked: all of them
    assert refine.pick_low_confidence(stats, 5, max_shown=-1) == ([], 0)


def test_resolve_run_by_latest_prefix_and_path():
    from deeplabcut.workspace import refine

    with tempfile.TemporaryDirectory() as d:
        proj = Project.create(Path(d) / "ws", task="reach", bodyparts=BODYPARTS)
        try:
            refine.resolve_run(proj, "latest")
        except ValueError as err:
            assert "no analyze runs" in str(err)
        else:
            raise AssertionError("expected ValueError")
        first, second = proj.new_run("analyze"), proj.new_run("analyze")
        latest = max((first, second), key=lambda r: r.run_id)
        assert refine.resolve_run(proj, "latest").run_id == latest.run_id
        assert refine.resolve_run(proj, first.run_id).run_id == first.run_id
        assert refine.resolve_run(proj, str(second.dir)).run_id == second.run_id
        for bad, message in (("2", "fits 2 analyze runs"), ("x", "no analyze run 'x'")):
            try:
                refine.resolve_run(proj, bad)
            except ValueError as err:
                assert message in str(err)
            else:
                raise AssertionError(f"expected ValueError for {bad!r}")
        assert refine.run_pcutoff(first) == 0.6                     # nothing recorded: apply's default


def test_extract_from_run_adds_low_confidence_frames_to_both_sets():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj, vid = _project_with_pair(d, orig=(160, 120), proc=(80, 60))
        before = {p.name: p.read_bytes() for p in frames_mod.extract_frames(proj, vid, n=4)}
        have = frames_mod.extracted_indices(proj, vid)
        likelihood = [(0.9, 0.9)] * 40
        likelihood[10:20] = [(0.1, 0.2)] * 10        # nothing drawn
        likelihood[30:34] = [(0.9, 0.1)] * 4         # one marker drawn
        processed = proj.video_media_files(vid, "processed")[0]
        _analyze_run(proj, processed, likelihood)    # run on the processed video
        ws_root = str(d / "ws")

        code, out = _run(["extract", "--from-run", "latest", "--project", ws_root, "-n", "3",
                          "--best", "0", "--no-propose"])
        assert code == 0, out
        assert "pcutoff 0.6: per video, up to 3 frame(s) showing at most 0 of 2" in out   # a third of 2
        added = frames_mod.extracted_indices(proj, vid) - have
        assert len(added) == 3 and all(10 <= f < 20 for f in added), added
        assert f"{vid}: added 3 unsure (of {10 - len(have & set(range(10, 20)))}, showing 0)" in out
        assert not proj.layout.proposals_parquet(vid).exists()                 # --no-propose
        orig_dir, proc_dir = (proj.layout.frames_dir(vid, k) for k in ("original", "processed"))
        assert sorted(p.name for p in proc_dir.glob("*.png")) == sorted(p.name for p in orig_dir.glob("*.png"))
        assert _frame_sizes(proc_dir) == {(80, 60)} and _frame_sizes(orig_dir) == {(160, 120)}
        assert {n: (orig_dir / n).read_bytes() for n in before} == before        # the old set is untouched

        # again: different frames, and --max-shown widens what qualifies
        code, out = _run(["extract", vid, "--from-run", "latest", "--project", ws_root,
                          "-n", "20", "--max-shown", "1", "--best", "0", "--no-propose"])
        assert code == 0, out
        low = set(range(10, 20)) | set(range(30, 34))
        assert frames_mod.extracted_indices(proj, vid) == have | low           # every one, nothing else
        assert f"added {len(low - have - added)} unsure (of {len(low - have - added)}, showing 0-1)" in out


def test_extract_from_run_reports_what_it_cannot_use():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj, vid = _project_with_pair(d)
        ws_root = str(d / "ws")
        code, out = _run(["extract", "--from-run", "latest", "--project", ws_root])
        assert code == 2 and "no analyze runs" in out
        stranger = _make_video(d / "elsewhere" / "stranger.mp4", n_frames=5)
        _analyze_run(proj, stranger, [(0.1, 0.1)] * 5)
        code, out = _run(["extract", "--from-run", "latest", "--project", ws_root])
        assert code == 2 and "stranger.mp4: no registered video matches; skipped" in out
        code, out = _run(["extract", vid, "--from-run", "latest", "--project", ws_root])
        assert code == 2 and f"has no poses for {vid}" in out and "stranger" not in out
        for extra in (["--overwrite"], ["--match-original"]):
            code, out = _run(["extract", "--from-run", "latest", "--project", ws_root, *extra])
            assert code == 2 and "cannot be combined" in out
        code, out = _run(["extract", vid, "--project", ws_root, "--pcutoff", "0.5"])
        assert code == 2 and "only apply with --from-run" in out
        for extra in (["--best", "4", "-n", "3"], ["--no-propose", "--propose-all"]):
            code, out = _run(["extract", "--from-run", "latest", "--project", ws_root, *extra])
            assert code == 2 and ("--best must be between 0 and --count (3)" in out or "not both" in out), out


def test_add_frames_skips_existing_and_out_of_range_indices():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_pair(Path(d), n_frames=40)
        first = frames_mod.extract_frames(proj, vid, n=2)
        existing = frames_mod.extracted_indices(proj, vid)
        written = frames_mod.add_frames(proj, vid, [*existing, 5, 5, 39, 40, 999])
        assert [frames_mod.frame_index(p.name) for p in written] == [5, 39]
        assert len(first[0].name) == len(written[0].name)                    # same zero padding


def test_pick_confident_takes_the_surest_frame_of_each_run():
    from deeplabcut.workspace import refine

    shown = np.full(100, 15)
    shown[40:60] = 14                                  # not every marker: never "confident"
    lk = np.full(100, 0.8)
    lk[[7, 31, 77]] = 0.99
    stats = pd.DataFrame({"shown": shown, "likelihood": lk})
    picks, n_top = refine.pick_confident(stats, 3)
    assert n_top == 80 and picks == [7, 31, 77]
    picks, _ = refine.pick_confident(stats, 3, exclude=[7])
    assert 7 not in picks and len(picks) == 3
    assert refine.pick_confident(stats, 0) == ([], 0)


def test_collected_data_round_trips_through_long_form():
    from deeplabcut.workspace.annotations import collected_data_to_long_df, long_df_to_collected_data

    with tempfile.TemporaryDirectory() as d:
        proj = Project.create(Path(d) / "ws", task="reach", bodyparts=BODYPARTS)
        long = pd.DataFrame({"image": ["img2.png", "img2.png", "img1.png"], "individual": "single",
                             "bodypart": ["snout", "paw", "snout"], "x": [1.0, 2.0, np.nan],
                             "y": [3.0, 4.0, np.nan]})
        wide = long_df_to_collected_data(long, proj, scorer="me", dataset="clip")
        assert list(wide.columns.names) == ["scorer", "bodyparts", "coords"]
        assert wide.index.tolist() == [("labeled-data", "clip", "img1.png"), ("labeled-data", "clip", "img2.png")]
        back = collected_data_to_long_df(wide).set_index(["image", "bodypart"])
        assert back.loc[("img2.png", "paw"), "x"] == 2.0 and np.isnan(back.loc[("img1.png", "paw"), "x"])

        multi = Project.create(Path(d) / "ma", task="reach", bodyparts=BODYPARTS, multi_animal=True,
                               individuals=["m1", "m2"], unique_bodyparts=["led"])
        long = pd.DataFrame({"image": "img1.png", "individual": ["m2", "single"], "bodypart": ["paw", "led"],
                             "x": [5.0, 6.0], "y": [7.0, 8.0]})
        wide = long_df_to_collected_data(long, multi, scorer="me", dataset="clip")
        assert list(wide.columns.names) == ["scorer", "individuals", "bodyparts", "coords"]
        assert wide[("me", "m2", "paw", "x")].iloc[0] == 5.0 and wide[("me", "single", "led", "y")].iloc[0] == 8.0


def _labels_session(proj, vid):
    """Earlier labels on img0005.png, stored in labels.parquet (original pixels)."""
    from deeplabcut.workspace.annotations import write_labels_parquet
    from deeplabcut.workspace.manifest import write_manifest
    from deeplabcut.workspace.schema import LabelsRecord

    labeled = pd.DataFrame({"image": "img0005.png", "individual": "single", "bodypart": BODYPARTS,
                            "x": [11.0, 12.0], "y": [13.0, 14.0]})
    write_labels_parquet(labeled, proj.layout.labels_parquet(vid))
    write_manifest(proj.layout.labels_toml(vid), LabelsRecord(video_id=vid, space="original").to_dict())
    return labeled


def _accept(proj, vid, frames):
    """Stand in for napari saving the proposals layer: merge those frames' proposals into the labels."""
    from deeplabcut.workspace.annotations import read_proposals

    def launch(folder):
        labels = pd.read_parquet(folder / "labels.parquet")
        proposed = read_proposals(proj, vid)
        accepted = proposed[proposed["image"].isin(list(frames))].drop(columns="likelihood")
        _save_labels(folder, pd.concat([labels, accepted], ignore_index=True))

    return launch


def test_extract_from_run_proposes_the_runs_positions():
    from deeplabcut.workspace.annotations import read_proposals

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        proj, vid = _project_with_pair(d, orig=(160, 120), proc=(80, 60))
        frames_mod.extract_frames(proj, vid, n=4)                           # 5, 15, 25, 35
        labeled = _labels_session(proj, vid)
        likelihood = [(0.9, 0.9)] * 40
        likelihood[10:20] = [(0.7, 0.1)] * 10                              # one marker drawn
        likelihood[12] = (0.65, 0.05)                                       # ...and the least sure
        likelihood[27] = (0.99, 0.98)                                       # the surest frame
        _analyze_run(proj, proj.video_media_files(vid, "processed")[0], likelihood)   # 80x60 px
        ws_root = str(d / "ws")
        proposals = proj.layout.proposals_parquet(vid)

        code, out = _run(["extract", "--from-run", "latest", "--project", ws_root, "-n", "2", "--max-shown", "1"])
        assert code == 0, out
        # 15 is already extracted, so 9 frames qualify as unsure; 5, 25, 35 likewise leave 27 confident
        assert f"{vid}: added 1 unsure (of 9, showing 1) and 1 confident (of 27, showing 2)" in out
        assert f"proposed 3 marker(s) -> {proposals}" in out and "proposals" in out
        assert proposals.is_file()
        assert pd.read_parquet(proj.layout.labels_parquet(vid)).equals(labeled)   # the labels are not touched

        long = read_proposals(proj, vid).set_index(["image", "bodypart"])
        assert set(long.index.get_level_values("image")) == {"img0012.png", "img0027.png"}
        assert long.loc[("img0027.png", "snout"), "x"] == (10 + 27) * 2     # processed -> original px
        assert long.loc[("img0027.png", "paw"), "y"] == 10.0
        assert long.loc[("img0027.png", "paw"), "likelihood"] == 0.98
        assert np.isnan(long.loc[("img0012.png", "paw"), "x"])              # below pcutoff: not placed
        assert long.loc[("img0012.png", "paw"), "likelihood"] == 0.05       # ...its likelihood kept

        # a second pass keeps the first one's proposals; --propose-all places everything
        code, out = _run(["extract", "--from-run", "latest", "--project", ws_root, "-n", "2",
                          "--max-shown", "1", "--propose-all"])
        assert code == 0, out
        assert proposals.with_name(proposals.name + ".bak").is_file()
        long = read_proposals(proj, vid).set_index(["image", "bodypart"])
        images = set(long.index.get_level_values("image"))
        new = sorted(images - {"img0012.png", "img0027.png"})
        assert len(images) == 4 and not long.loc[new, "x"].isna().any()
        assert np.isnan(long.loc[("img0012.png", "paw"), "x"])              # first pass left as it was

        # closing the annotator without accepting them changes nothing...
        ann.annotate_video(proj, vid, _launch=lambda folder: None)
        assert set(pd.read_parquet(proj.layout.labels_parquet(vid))["image"]) == {"img0005.png"}
        assert proposals.is_file()

        # ...accepting some merges them into the labels, and they leave the proposals
        ann.annotate_video(proj, vid, _launch=_accept(proj, vid, ("img0012.png", "img0027.png")))
        assert set(pd.read_parquet(proj.layout.labels_parquet(vid))["image"]) == {
            "img0005.png", "img0012.png", "img0027.png"}
        assert set(read_proposals(proj, vid)["image"]) == set(new)

        ann.annotate_video(proj, vid, _launch=_accept(proj, vid, tuple(new)))
        assert not proposals.exists()                                       # nothing left to propose


# ------------------------------------------- staging left by earlier versions
def _old_staging(proj, vid, labels: pd.DataFrame | None, machine: pd.DataFrame | None) -> Path:
    """The `.annotate/<vid>/` an earlier `fdlc annotate` built, with what napari saved there."""
    from deeplabcut.workspace.annotations import long_df_to_collected_data, write_collected_data

    dataset = proj.layout.staging_dataset_dir(vid)
    dataset.mkdir(parents=True)
    for frame in proj.layout.frames_dir(vid, "original").glob("*.png"):
        (dataset / frame.name).symlink_to(frame)
    (proj.layout.staging_dir(vid) / "config.yaml").write_text("scorer: labeler\n")
    if labels is not None:
        write_collected_data(long_df_to_collected_data(labels, proj, scorer="labeler", dataset=vid),
                             dataset / "CollectedData_labeler.h5")
    if machine is not None:
        write_collected_data(long_df_to_collected_data(machine, proj, scorer="fdlc", dataset=vid, likelihood=True),
                             dataset / ann.MACHINE_LABELS)
    return dataset


def test_labels_and_proposals_an_old_staging_holds_are_taken_in_once():
    import os

    from deeplabcut.workspace.annotations import read_proposals

    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_pair(Path(d), orig=(160, 120), proc=(80, 60))
        frames_mod.extract_frames(proj, vid, n=4)                           # 5, 15, 25, 35
        earlier = _labels_session(proj, vid)                                # img0005, ingested
        saved = pd.concat([earlier, earlier.assign(image="img0015.png", x=earlier["x"] + 1)])  # not ingested
        machine = pd.DataFrame({"image": ["img0015.png", "img0025.png"], "individual": "single",
                                "bodypart": "snout", "x": [1.0, 2.0], "y": [3.0, 4.0], "likelihood": 0.7})
        staging = _old_staging(proj, vid, saved, machine)
        parquet = proj.layout.labels_parquet(vid)
        os.utime(parquet, (1, 1))                                           # older than the staged save

        seen = {}
        ann.annotate_video(proj, vid, _launch=lambda folder: seen.update(labels=pd.read_parquet(
            folder / "labels.parquet"), proposals=read_proposals(proj, vid)))
        labeled = seen["labels"].dropna(subset=["x"]).set_index(["image", "bodypart"])
        assert set(labeled.index.get_level_values("image")) == {"img0005.png", "img0015.png"}
        assert labeled.loc[("img0015.png", "paw"), "x"] == 13.0             # what napari saved there
        assert set(seen["proposals"]["image"]) == {"img0025.png"}           # img0015 is labeled now
        assert proj.labels_record(vid).space == "original"

        assert not proj.layout.staging_dir(vid).exists()
        assert (staging.parent.parent.with_name(vid + ".migrated") / "labeled-data" / vid).is_dir()  # set aside
        assert ann.migrate_staging(proj, vid) == []                         # taken in once


def test_an_old_staging_does_not_replace_newer_workspace_labels():
    with tempfile.TemporaryDirectory() as d:
        proj, vid = _project_with_video(Path(d))
        frames_mod.extract_frames(proj, vid, n=4)
        stale = pd.DataFrame({"image": "img0005.png", "individual": "single", "bodypart": BODYPARTS,
                              "x": [1.0, 2.0], "y": [3.0, 4.0]})
        _old_staging(proj, vid, stale, None)
        current = _labels_session(proj, vid)                                # saved after the staging
        done = ann.migrate_staging(proj, vid)
        assert len(done) == 1 and "set the old annotator staging aside" in done[0]
        pd.testing.assert_frame_equal(pd.read_parquet(proj.layout.labels_parquet(vid)), current)


def test_annotate_needs_a_napari_freedlc_that_opens_workspace_folders():
    import sys

    key = "napari_deeplabcut.core.workspace_reader"
    saved = sys.modules.get(key)
    sys.modules[key] = None  # importing it fails, as with an older napari-freedlc (or none)
    try:
        ann.check_annotator()
    except ImportError as err:
        assert "napari-freedlc 0.4" in str(err)
    else:
        raise AssertionError("expected ImportError")
    finally:
        if saved is None:
            del sys.modules[key]
        else:
            sys.modules[key] = saved


def test_annotate_needs_a_napari_freedlc_that_keeps_the_annotation_contract():
    import sys
    import types

    from deeplabcut.workspace.contract import CONTRACT_VERSION

    keys = ("napari_deeplabcut", "napari_deeplabcut.core", "napari_deeplabcut.core.workspace_reader",
            "napari_deeplabcut.core.workspace_contract")
    saved = {key: sys.modules.get(key) for key in keys}
    for key in keys[:3]:  # a napari-freedlc that opens workspace folders, without importing napari
        sys.modules[key] = types.ModuleType(key)
    old = types.ModuleType(keys[3])
    old.CONTRACT_VERSION = CONTRACT_VERSION - 1
    sys.modules[keys[3]] = old
    try:
        try:
            ann.check_annotator()
        except ImportError as err:
            assert f"keeps annotation contract {CONTRACT_VERSION - 1}" in str(err) and "git pull" in str(err)
        else:
            raise AssertionError("expected ImportError")
        old.CONTRACT_VERSION = CONTRACT_VERSION
        ann.check_annotator()
    finally:
        for key, module in saved.items():
            if module is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = module


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            passed += 1
    print(f"annotate: {passed}/{passed} checks passed")
