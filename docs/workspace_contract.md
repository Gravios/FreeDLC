# The workspace annotation contract

FreeDLC and its annotator, napari-freedlc, share each workspace video's annotation folder,
`sources/annotations/<video_id>/`. This page is what both sides keep to. In code it is
`deeplabcut/workspace/contract.py` (FreeDLC) and `napari_deeplabcut/core/workspace_contract.py`
(napari-freedlc). Both repositories test against the same sample folder,
`tests/workspace/contract_sample/` in FreeDLC and `src/napari_deeplabcut/_tests/contract_sample/`
in napari-freedlc. Change it in both places, and raise `CONTRACT_VERSION`.

Contract version: **2**.

## Files

| File | Who writes it | What it holds |
|---|---|---|
| `project.toml` (project root) | FreeDLC | the markers (`bodyparts`, `unique_bodyparts`), `multi_animal`, `individuals`, `skeleton`, `experimenters`, and the `[display]` table (marker colors and sizes). napari-freedlc reads it and never writes it; `fdlc display --dotsize N` sets the default marker size. Tables FreeDLC does not use, such as `[napari]`, are kept when FreeDLC rewrites the file. |
| `frames/original/img<number>.png` | FreeDLC (`extract`, `annotate`, `import labels`) | the frames to annotate, at the video's original resolution. `<number>` is the frame number, zero-padded to the width of the video's last frame number (at least 4 digits), so the names sort in frame order. |
| `labels.parquet` | both | the labels, long form: `image, individual, bodypart, x, y`. `image` is a frame's file name; `individual` is `single` in a single-animal project and for a multi-animal project's unique bodyparts. A marker not placed has no `x`/`y` (NaN). |
| `labels.toml` | both | which pixels `labels.parquet` is in: `space` (`original` or `processed`), and `scale_x`/`scale_y`, the original-to-processed factors. Without it, the space is inferred: processed when a processed video of another size is registered. napari-freedlc writes original pixels. |
| `proposals.parquet` | FreeDLC (`propose`, `import labels --propose`); napari-freedlc prunes it | a model's proposed markers: the labels' columns plus `likelihood`, always in original pixels. A marker below the likelihood it was proposed at (`--pcutoff`, default 0.6) has no position. Proposals for a frame are dropped once the frame holds a label. |
| `.napari.lock` | napari-freedlc | present while napari has the video open: `pid`, `host`, `started`, `tool`, `version` (JSON). |

## Rules

- **Writing.** Every file is written whole to a temporary name beside it and renamed over the old
  one, so a reader never sees half a file and a failed write leaves the old one.
  `proposals.parquet`, which both sides rewrite, is read and rewritten while holding
  `proposals.parquet.lock` (created exclusively; a lock older than two minutes is taken to be
  left by a process that died).
- **While napari has a video open** (`.napari.lock` held by a live process), commands that
  rewrite `labels.parquet` or remove frames refuse, unless given `--force`: napari would save
  its own copy over theirs. This holds for commands started by napari's own process too (its
  console, say). A lock left on the same machine by a process that is gone is removed; one
  written on another machine always counts. `fdlc propose` only writes proposals, and runs. napari-freedlc also merges when it
  saves: what changed on disk since it read the labels is kept, and only what was changed in
  napari is written over it.
- **Likelihood.** 0.6 is the default cutoff to place a proposed marker, and napari draws markers
  placed below it as rings.

## Commands napari-freedlc runs

napari-freedlc runs FreeDLC from its own Python environment when FreeDLC is installed there
(`python -m deeplabcut.workspace.cli`), else the `fdlc` found on the PATH. Before the first run
it asks `fdlc version --json`:

```json
{"freedlc": "3.0.0", "contract": 2, "features": ["propose-relabel", "propose-images-from", ...]}
```

and refuses a FreeDLC whose contract is older than its own, saying which version is needed.

| Feature | Command |
|---|---|
| `propose-relabel` | `fdlc propose <video_id> --image NAME ... --relabel --pcutoff P [--model-id ID] --project ROOT` |
| `propose-images-from` | `--images-from FILE` (`-` reads standard input): one frame name per line, for many frames |
| `propose-progress` | `propose` prints `progress <done>/<total>` lines while it runs |
| `propose-serve` | `fdlc propose --serve --project ROOT`: one JSON request per line on standard input (`{"video": ..., "images": [...], "pcutoff": ..., "model": ..., "relabel": true}`), one JSON reply per line (`{"ok": true, "placed": N, "target": ..., "model": ...}` or `{"ok": false, "error": ...}`); the model stays loaded between requests |
| `display-dotsize` | `fdlc display --dotsize N --project ROOT` |
| `annotator-lock` | honours `.napari.lock` |

napari-freedlc is launched by `fdlc annotate`, which checks that the installed napari-freedlc
reports at least this contract (`napari_deeplabcut.core.workspace_contract.CONTRACT_VERSION`).
