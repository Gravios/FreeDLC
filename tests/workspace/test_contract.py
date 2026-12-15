#
# FreeDLC workspace layer -- annotation contract tests
#
"""Tests for the annotation contract shared with napari-freedlc (``workspace/contract.py``).

Needs pandas and pyarrow; no torch. Standalone: ``python tests/workspace/test_contract.py``
-> ``contract: N/N checks passed``.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import pandas as pd

from deeplabcut import workspace as ws
from deeplabcut.workspace import cli, contract
from deeplabcut.workspace.annotate import labeled_frame_names, prune_proposals
from deeplabcut.workspace.annotations import read_proposals
from deeplabcut.workspace.manifest import read_manifest, write_manifest
from deeplabcut.workspace.refine import _slot_number
from deeplabcut.workspace.schema import LabelsRecord

SAMPLE = Path(__file__).with_name("contract_sample")


def _run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(argv)
    return code, buf.getvalue()


def _sample(d: Path) -> Path:
    root = d / "sample"
    shutil.copytree(SAMPLE, root)
    return root


def _lock(annotation_dir: Path, pid: int, host: str | None = None) -> Path:
    path = annotation_dir / contract.ANNOTATOR_LOCK
    path.write_text(json.dumps({"pid": pid, "host": host or socket.gethostname(), "tool": "napari-freedlc"}))
    return path


def _dead_pid() -> int:
    import subprocess

    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _napari_like_process():
    """A running process standing in for napari (its pid holds the lock)."""
    import subprocess

    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


# ---------------------------------------------------------------------------- the sample folder
def test_the_sample_folder_follows_the_contract():
    ann = SAMPLE / "sources" / "annotations" / "clip"
    labels, proposals = pd.read_parquet(ann / contract.LABELS_FILE), pd.read_parquet(ann / contract.PROPOSALS_FILE)
    assert list(labels.columns) == contract.LABEL_COLUMNS
    assert list(proposals.columns) == contract.PROPOSAL_COLUMNS
    assert set(labels["individual"]) == {contract.SINGLE_INDIVIDUAL}
    record = LabelsRecord.from_dict(read_manifest(ann / contract.LABELS_RECORD_FILE))
    assert record.space == "original" and record.schema_version <= ws.schema.SCHEMA_VERSION
    frames = sorted(p.name for p in (ann / "frames" / contract.FRAMES_KIND).glob("*.png"))
    assert frames == ["img0000.png", "img0005.png", "img0010.png"]
    below = proposals[proposals["likelihood"] < contract.DEFAULT_PCUTOFF]
    assert below[["x", "y"]].isna().all().all()  # below the cutoff: no position


def test_freedlc_reads_the_sample_folder():
    with tempfile.TemporaryDirectory() as d:
        project = ws.Project.open(_sample(Path(d)))
        assert labeled_frame_names(project, "clip") == {"img0000.png", "img0005.png"}
        assert list(read_proposals(project, "clip")["image"].unique()) == ["img0010.png"]
        assert project.labels_record("clip").space == "original"


# ---------------------------------------------------------------------------- writing
def test_a_failed_write_leaves_the_old_file_and_no_partial():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "labels.parquet"
        path.write_text("old")

        def broken(partial):
            partial.write_text("half")
            raise OSError("disk full")

        try:
            contract.write_whole(path, broken)
        except OSError:
            pass
        assert path.read_text() == "old" and sorted(p.name for p in Path(d).iterdir()) == ["labels.parquet"]
        contract.write_whole(path, lambda partial: partial.write_text("new"))
        assert path.read_text() == "new"


def test_manifests_and_labels_are_written_whole():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.toml"
        write_manifest(path, {"a": 1})
        try:
            write_manifest(path, {"a": object()})  # not serializable: nothing written
        except TypeError:
            pass
        assert read_manifest(path) == {"a": 1}


def test_the_file_lock_makes_another_writer_wait_and_a_stale_one_is_taken():
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "proposals.parquet"
        order = []

        def other():
            with contract.file_lock(target, timeout=5):
                order.append("other")

        with contract.file_lock(target):
            thread = threading.Thread(target=other)
            thread.start()
            time.sleep(0.2)
            order.append("first")
        thread.join()
        assert order == ["first", "other"]

        lock = Path(f"{target}.lock")
        lock.write_text("1@elsewhere")
        old = time.time() - 600
        os.utime(lock, (old, old))
        with contract.file_lock(target, timeout=0.5):  # left by a process that died
            pass
        lock.write_text("1@elsewhere")
        try:
            with contract.file_lock(target, timeout=0.2):
                raise AssertionError("got a held lock")
        except TimeoutError as err:
            assert "held by another process" in str(err)
        lock.unlink()


# ---------------------------------------------------------------------------- the annotator lock
def test_the_annotator_lock_of_a_live_napari_counts_and_a_dead_ones_goes():
    with tempfile.TemporaryDirectory() as d:
        ann = Path(d)
        assert contract.annotator_lock(ann) is None
        napari = _napari_like_process()
        try:
            _lock(ann, napari.pid)
            assert contract.annotator_lock(ann)["pid"] == napari.pid
            try:
                contract.refuse_if_open(ann, "importing labels")
                raise AssertionError("not refused")
            except contract.AnnotatorOpen as err:
                assert "open in napari" in str(err) and "--force" in str(err)
            contract.refuse_if_open(ann, "importing labels", force=True)
            assert contract.annotator_lock(ann, ignore_pid=napari.pid) is None
        finally:
            napari.kill()
            napari.wait()
        _lock(ann, _dead_pid())
        assert contract.annotator_lock(ann) is None and not (ann / contract.ANNOTATOR_LOCK).exists()
        _lock(ann, 12345, host="another-machine")  # cannot be checked: counts
        assert contract.annotator_lock(ann)["host"] == "another-machine"
        _lock(ann, os.getppid())  # a command napari itself started honours napari's lock too
        assert contract.annotator_lock(ann)["pid"] == os.getppid()
        _lock(ann, os.getpid())  # this process's own lock does not stop it
        assert contract.annotator_lock(ann) is None


def test_purge_refuses_while_napari_has_the_video_open():
    with tempfile.TemporaryDirectory() as d:
        root = _sample(Path(d))
        ann = root / "sources" / "annotations" / "clip"
        project = ws.Project.open(root)
        from deeplabcut.workspace.purge import plan_unlabeled_frames, purge_unlabeled_frames

        plan = plan_unlabeled_frames(project, "clip")
        assert plan.names == ["img0010.png"]
        napari = _napari_like_process()
        try:
            _lock(ann, napari.pid)
            try:
                purge_unlabeled_frames(project, plan)
                raise AssertionError("not refused")
            except contract.AnnotatorOpen:
                pass
            assert (ann / "frames" / "original" / "img0010.png").exists()
            purge_unlabeled_frames(project, plan, force=True)
            assert not (ann / "frames" / "original" / "img0010.png").exists()
        finally:
            napari.kill()
            napari.wait()


def test_import_labels_refuses_while_napari_has_the_video_open():
    with tempfile.TemporaryDirectory() as d:
        root = _sample(Path(d))
        ann = root / "sources" / "annotations" / "clip"
        project = ws.Project.open(root)
        from deeplabcut.workspace.import_markers import import_labels

        long = pd.DataFrame({"frame": [0], "individual": ["single"], "bodypart": ["paw"], "x": [1.0], "y": [1.0],
                             "likelihood": [1.0]})
        napari = _napari_like_process()
        try:
            _lock(ann, napari.pid)
            before = (ann / contract.LABELS_FILE).read_bytes()
            try:
                import_labels(project, long, "clip", "original", [0])
                raise AssertionError("not refused")
            except contract.AnnotatorOpen:
                pass
            assert (ann / contract.LABELS_FILE).read_bytes() == before
        finally:
            napari.kill()
            napari.wait()


def test_proposals_are_pruned_under_the_lock():
    with tempfile.TemporaryDirectory() as d:
        root = _sample(Path(d))
        project = ws.Project.open(root)
        labels = pd.read_parquet(project.layout.labels_parquet("clip"))
        extra = pd.DataFrame([("img0010.png", "single", "snout", 1.0, 1.0)], columns=contract.LABEL_COLUMNS)
        pd.concat([labels, extra]).to_parquet(project.layout.labels_parquet("clip"), index=False)
        lock = Path(f"{project.layout.proposals_parquet('clip')}.lock")
        lock.write_text("held")
        result = []
        thread = threading.Thread(target=lambda: result.append(prune_proposals(project, "clip")))
        thread.start()
        time.sleep(0.2)
        assert not result  # waits for the lock
        lock.unlink()
        thread.join()
        assert result == [1] and not project.layout.proposals_parquet("clip").exists()


def test_model_slots_go_to_the_individuals_in_slot_order():
    assert sorted(["idv10", "idv2", "idv1"], key=_slot_number) == ["idv1", "idv2", "idv10"]


def test_the_contract_and_its_features_are_reported():
    code, out = _run(["version", "--json"])
    info = json.loads(out)
    assert code == 0 and info["contract"] == contract.CONTRACT_VERSION
    assert set(contract.FEATURES) <= set(info["features"])


def test_the_default_marker_size_is_set_and_tables_freedlc_does_not_use_are_kept():
    with tempfile.TemporaryDirectory() as d:
        root = _sample(Path(d))
        toml = root / "project.toml"
        toml.write_text(toml.read_text() + "\n[napari]\npcutoff = 0.4\n")
        code, out = _run(["display", "--dotsize", "9", "--project", str(root)])
        assert code == 0 and "[display] dotsize = 9" in out
        data = read_manifest(toml)
        assert data["display"]["dotsize"] == 9 and data["napari"] == {"pcutoff": 0.4}  # kept
        assert data["skeleton"] == [["snout", "paw"]] and "extra" not in data
        code, out = _run(["display", "--project", str(root)])
        assert code == 0 and out.startswith("dotsize 9")
        code, out = _run(["display", "--dotsize", "0", "--project", str(root)])
        assert code == 2 and "above 0" in out


def _run_smoke() -> int:
    checks = [obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)]
    for chk in checks:
        chk()
    print(f"contract: {len(checks)}/{len(checks)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_smoke())
