# Workspace projects from the command line (`fdlc`)

A *workspace* is FreeDLC's project layout: a `project.toml` plus four directories
(`sources/`, `models/`, `runs/`, `derived/`). It replaces the legacy
`config.yaml` + `labeled-data/` + `dlc-models-pytorch/` tree, and is driven from
the `fdlc` command. (`dlc-ws`, its earlier name, still works.)

This page walks the pipeline from an empty directory to a trained, evaluated
model, and then covers the cases that need a decision: which resolution to train
on, what to do when a video has no downscaled counterpart, and how to recover
from broken frame links.

```text
create -> add-video -> extract -> annotate -> train -> evaluate -> apply
   ^                                                                 |
   '------------- extract --from-run (more frames to label) <--------'
```

Installation is described in the [README](../README.md#install).

## Commands at a glance

| Command | Does |
|---|---|
| `create <dir>` | start a project: task, markers, skeleton |
| `list skeletons [name]` | the bundled skeleton configs, or one in detail |
| `export-skeleton <project>` | write the project's markers and skeleton as a reusable config |
| `migrate <legacy> <dest>` | convert a legacy DeepLabCut project (config.yaml tree) |
| `info <project>` | the task and markers, and how many videos, annotated videos, models and runs (`--json`) |
| `add-video <project> <videos...>` | register original (or, with `--processed`, downscaled) videos |
| `videos <project>` | what is registered, labeled and extracted per video; `--register PATH...` pairs processed videos with their originals |
| `extract [<video>] --project P` | frames to annotate; `--from-run` adds frames chosen from a model's results |
| `annotate <video> --project P` | napari on the full-resolution frames |
| `propose <video> --image NAME --project P` | the latest model's markers for that frame, to check in napari (napari's **Label frame with fdlc**) |
| `clean --unlabeled-frames` / `--labeled-videos` | remove extracted frames with no marker placed, or the labeled videos of analyze runs (`purge` is the same command; `-n` lists only, `-y` removes) |
| `train <project>` | train a model on the labeled frames |
| `models <project>` | the trained model bundles; `--import` copies one in from another project |
| `evaluate <project> <model_id>` | pixel error against the annotations |
| `compare A B` | two models on the labeled frames neither trained on, or two `apply` runs with each other |
| `apply <videos...>` | run a model on videos (`--project` + `--model-id`, or `--model <bundle>`) |
| `import labels` / `import run <parquet...>` | markers made elsewhere (another model, a smoother, a measurement): as labels at chosen frames, or as an analyze run |
| `label <video>` | render a labeled video from a pose file |
| `track <pose parquet>` | link multi-animal detections into identities across frames |
| `preprocess --config NAME <dir>` | downscale every video in a folder tree for a model (see "Videos for applying a model") |
| `background` | background plates of the project's training videos, for `preprocess --underlay` (see "Another floor") |
| `display [--dotsize N]` | the `[display]` table's defaults; `--dotsize` sets the size of markers without one of their own |
| `version [--json]` | FreeDLC's version and the annotation contract it keeps with napari-freedlc ([workspace_contract.md](workspace_contract.md)) |
| `upgrade [<project>]` | convert a project made before to the current layout (see "Upgrading a project") |
| `export <bundle>` | write the pose model as ONNX (see [onnx_export.md](onnx_export.md)) |
| `install completion` | tab completion for zsh, bash or PowerShell, set up for your shell (see "Tab completion"; the old `completion install` still works, with a note) |
| `help [command]` | the commands, or one command's help |
| `doctor [--json]` | check the installation: Python, the packages, PyTorch and the GPU, napari, FFmpeg, tab completion, the project here |

Every command has `--help`.

The words, options and exit codes are the ones fdlc shares with fiber-kit's `fk`, neurosuite-3's `ndm`
and mufasa ([cli-lexicon](https://github.com/Gravios/cli-lexicon); `cli-lexicon.toml` at the top of this
repository):

* `-p` is `--project` everywhere; where a command also takes the project as a word (`info`, `train`,
  `evaluate`, …) either works.
* `--count N` is the number of frames (`extract`, `annotate`, `import labels`). `-n N` still is, with a
  warning: `-n` is the dry run in every other command and will become it here too.
* `--force` replaces what exists (`extract`, `preprocess`; `--overwrite` still works); `import labels`
  replaces markers with `--replace` (or `--overwrite`).
* `-n/--dry-run` lists and changes nothing (`clean`, `upgrade`, `preprocess`; `import` takes
  `--dry-run`), `-y/--yes` does it.
* `--json` on `info`, `list`, `version`, `doctor`.

### Tab completion

Set it up once, after installing FreeDLC:

```bash
fdlc install completion
```

Then open a new shell. The tab key then completes commands and their options, option
choices (`--mode <tab>`), and from the project:

```
fdlc annotate <tab>
clip-01  -- 20 frames extracted, labels saved
clip-02  -- 20 frames extracted
clip-03  -- no frames extracted yet
```

`annotate`, `extract`, `propose` and `purge` list the project's videos, with how many
frames each has extracted and whether labels are saved; `--model-id`, `evaluate` and
`compare` list its models; `--run`, `--from-run` and `compare` its runs (and `latest`);
`--project` takes directories. The project is found as the commands find it:
`--project` on the line, else the folder holding `project.toml` at or above the
current one. In bash and zsh completing runs no Python, so it is instant; in PowerShell
it runs a short Python lookup (no FreeDLC command), about a tenth of a second.

`install` sets up your login shell (`$SHELL`; PowerShell on Windows; `--shell zsh`,
`--shell bash` or `--shell powershell` to choose) on Linux, macOS and Windows, making the
folders it needs, and adds a line to the shell's startup
file only when the shell would not find the script otherwise. A startup file is copied
to `<file>.fdlc-backup` before its first change, and `--dry-run` shows what would be
done without doing it.

| Shell | Script | Startup file |
|---|---|---|
| zsh | `~/.zfunc/_fdlc` | `fpath=(~/.zfunc $fpath)` in `~/.zshrc` (`$ZDOTDIR/.zshrc` if set), before compinit or oh-my-zsh is loaded; with neither there, `compinit` too |
| bash, Linux | `~/.local/share/bash-completion/completions/fdlc` (under `$XDG_DATA_HOME` if set) | nothing when bash-completion 2 is installed (it loads the file itself); else a line sourcing it in `~/.bashrc` |
| bash, macOS | the same | a line sourcing it in `~/.bash_profile` (macOS's own bash 3.2 runs the script) |
| PowerShell, Windows (5.1 and 7) | `%LOCALAPPDATA%\cli-lexicon\completions\fdlc.ps1` | a line loading it in the profile PowerShell names (`$PROFILE.CurrentUserAllHosts`, also when Documents is in OneDrive) |
| pwsh, macOS and Linux | `~/.local/share/powershell/completions/fdlc.ps1` | the same |
| Git Bash, Windows | as bash, Linux | as bash, Linux |

PowerShell's script calls the Python that wrote it: install it from the environment
FreeDLC runs in, and again after moving that environment. If PowerShell says running
scripts is disabled, allow your own: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

The script is made from the commands of the FreeDLC that wrote it: after updating
FreeDLC, run `fdlc install completion` again (it rewrites the script and leaves the
startup file as it is). If zsh still completes the old way, run
`rm -f ~/.zcompdump*; exec zsh`. Installing FreeDLC cannot do this itself: pip runs no
code of a package when it installs it.

To place the script yourself, `fdlc completion zsh`, `fdlc completion bash` and
`fdlc completion powershell` print it.
To remove it, delete the script and the lines marked `# fdlc tab completion`.

**The project can be left out.** Run inside a project -- in its root or any folder
below it -- and every command finds it, the way git finds a repository:

```bash
cd ws
fdlc videos
fdlc train --device cuda:0
fdlc evaluate <model_id> --pck 20
fdlc extract --from-run latest --count 10
```

To name it instead, most commands take it as the first positional argument
(`fdlc train ws`), while `extract` and `annotate` take the *video* positionally
and the project as `--project`, and `apply` and `compare` take it as `--project`. Either form
accepts the project root or its `project.toml`. `add-video` tells the two apart
by `project.toml`: inside a project, `fdlc add-video a.mp4 b.mp4` adds both files.
The examples on this page name the project (`ws`) so they work from anywhere.

## Layout

```text
<project>/
|- project.toml
|- sources/
|  |- videos/original/<video_id>.<ext>   (+ <video_id>.toml, its record)
|  |- videos/processed/<video_id>.<ext>  (+ <video_id>.toml)
|  '- annotations/<video_id>/
|     |- frames/original/     frames you annotate on
|     |- frames/processed/    the same frames from the processed video
|     |- labels.parquet       the annotations
|     |- labels.toml          which pixel space labels.parquet is in
|     '- proposals.parquet    markers a model proposed, until accepted (extract --from-run)
|- models/<model_id>/         portable model bundles (model.toml, pose.yaml, snapshots/, train_frames.txt)
|- backgrounds/<name>/        background plates for `preprocess --underlay` (fdlc background)
|- runs/<kind>/<run_id>/      one directory per train / evaluate / analyze run;
|                             an analyze run holds <video>.parquet, .toml, .mp4 per video
|- derived/                   reserved; nothing writes here yet
'- .annotate/<video_id>.migrated/   the annotator staging of earlier versions, set aside
                                     (see "Annotate"); safe to delete
```

## Videos for applying a model

A model works best on videos made the way its training videos were: the same
size, from the same kind of file. `fdlc preprocess` prepares a whole folder tree
at once. Each video is encoded in place, named after the configuration used:
`K3_cam.h264` with `--config triplet` gives `K3_cam-triplet.mp4` beside it.

```bash
fdlc preprocess --config triplet -n /cloud/server/projects/altahini/stanford_cages2   # list
fdlc preprocess --config triplet -j 4 /cloud/server/projects/altahini/stanford_cages2 # encode, 4 at a time
fdlc apply /cloud/server/projects/altahini/stanford_cages2/*/*-triplet.mp4 --model-id <model_id> --beside-video
```

Raw H.264/H.265 streams (`.h264`, `.264`, `.h265`, `.hevc`), as Raspberry Pi
cameras write them, have no container and no usable timestamps: `fdlc apply`
cannot tell how many frames they hold, and a plain `ffmpeg` conversion can put
every frame at time 0 and keep only a few. `preprocess` numbers their frames at
the configuration's frame rate. Videos already in a container keep their own
timing and are only scaled.

It is safe to re-run: finished videos are skipped (`--overwrite` encodes them
again, replacing each only once its new version is complete), and an interrupted
encode leaves nothing behind. `-j N` encodes N videos at a time; each ffmpeg
already uses several cores, so 2-4 is usually plenty. Each output's frame count is checked against its
source's, which reads both once more (`--no-check` skips that); a difference is
reported as `CHECK` and the output kept. A file named after any known
configuration (`*-triplet.mp4`, ...), labeled videos (`*.fdlc.*`) and unfinished
`.part.mp4` files are never taken as input, so outputs are not encoded again.
`fdlc videos --register` matches `K3_cam-triplet.mp4` to the original `K3_cam`. Needs `ffmpeg` and
`ffprobe` on the PATH.

### Configurations

How videos are encoded is a named configuration, a small TOML file:

```toml
description = "Raw camera streams at 25 fps to 640x360, as the processed training videos"
size = "640x360"        # even numbers
fps = 25                # the frame rate raw streams are numbered at
crf = 14                # x264 quality, lower is better
preset = "slow"         # x264 speed/size trade-off
scale_flags = "bicubic" # bicubic, area, lanczos, bilinear, neighbor, spline
raw_only = false        # true: leave videos already in a container alone
channels = "triplet"    # "color": the picture as it is; "gray": grayscale; "triplet": see below
invert = false          # true: every frame's negative (see below)
levels = []             # a tone curve [black, white, gamma, lift] after invert (see below)
stabilize = true        # align every frame to the still scene (refocusing cameras)
frame_log = true        # write <base>-<config>.csv: sharpness and alignment per frame
```

With `channels = "triplet"` each output frame holds three grayscale frames in its
colour channels: red the previous frame, green the frame itself, blue the next one
(the first and last frames repeat for the missing neighbour). Still parts of the
picture are grey; anything moving shows red where it was and blue where it is
going. These are stored with `libx264rgb` (H.264 High 4:4:4, RGB kept as is),
because the usual 4:2:0 encoding would mix the channels and halve two of them.
A model trained on triplet videos must be applied to triplet videos too.

With `invert = true` (`--invert`) every frame becomes its negative as it is
decoded: a dark animal on a light floor turns into a light animal on a dark floor,
so a model trained on light animals (white rats) can be used on, or fine-tuned
with, dark ones (black mice). The negative comes before everything else, so
stabilizing, triplet stacking and the underlay all see the inverted picture: with
an underlay, `floor_max` and `animal_diff` are levels of the negative, where the
floor is now the dark part. `channels = "gray"` (`--channels gray`) drops the
colour; the two combine (`--channels gray --invert`). A model trained on inverted
videos must be applied to inverted videos too.

A negative often comes out too bright: the floor (white bedding) turns dark, but
the dark cage around it turns near-white. `levels = [black, white, gamma, lift]`
(`--levels 0,255,2,75`) applies a tone curve to every value `v` after the negative:
`lift + (255 - lift) * clip((v - black) / (white - black), 0, 1) ** gamma`. A gamma
above 1 darkens the middle tones, so the inverted bedding sinks while the animal
stays light; `lift` raises the blacks so the bedding keeps its texture; `black` and
`white` stretch the range kept. For black mice on white bedding
`--invert --levels 0,255,2,75` gives a light mouse about 70 levels above a mid-dark
floor. Like the negative, the curve comes before stabilizing, the underlay and
triplet stacking; `--no-levels` drops it from a saved configuration.

With `stabilize = true` every frame is aligned to a reference frame of the same
video before it is stacked or written. A camera that refocuses changes the image
scale slightly as its lens moves, and may shift it: every marker moves with it,
and in a triplet video still objects get colour fringes. Each frame's features
are matched to the reference's and a shift, rotation and uniform scale is fitted
in a way the moving animal cannot pull; the frame is then warped back. The
reference is the sharpest of the first 50 frames. A correction of under half a
pixel is fitting noise and is not applied, so a steady camera's frames pass
untouched. A frame with too little to match (darkness, the lid open) keeps the
previous frame's correction. Stabilizing adds roughly half again to the encoding
time.

With `frame_log = true` a table `<base>-<config>.csv` is written beside each
output, one row per frame: `sharpness` (the variance of the Laplacian; dips mark
refocusing and motion blur), and when stabilizing the correction applied --
`scale`, `rotation` (degrees), `dx`/`dy` (output pixels) -- with the number of
matching features (`inliers`) and `held` = 1 where the previous correction was
kept. A run of `scale` away from 1 is the lens refocusing; frames there, and
frames of low sharpness, deserve less trust in their poses. Blur itself cannot be
undone: label some frames from blurry stretches so the model learns them.

The best fix is at the camera: turn autofocus off and fix the focus when
recording (a Raspberry Pi Camera Module 3: `rpicam-vid --autofocus-mode manual
--lens-position <dioptres>`).

`triplet` (the settings above) comes with FreeDLC; `--channels color
--no-stabilize --no-frame-log` makes it a plain downscale. `fdlc list preprocess` lists
every configuration and where it is, `fdlc list preprocess NAME` shows one. They
are looked up, first match wins, in `./.fdlc/preprocess/` (kept with a project or
a data folder), `~/.config/fdlc/preprocess/`, and the bundled ones; `--config`
also takes a path to a `.toml` file.

Any setting can be changed for one run (`--size`, `--fps`, `--crf`, `--preset`,
`--scale-flags`, `--raw-only`, `--channels`, `--[no-]stabilize`, `--[no-]frame-log`, `--underlay`,
`--floor-max`, `--animal-diff`), and `--save-config NAME` saves the result for
later in `~/.config/fdlc/preprocess/NAME.toml`:

```bash
fdlc preprocess --config triplet --fps 30 --save-config cam30         # save only
fdlc preprocess --config cam30 /data/new_cages                        # use it
```

### Another floor: `fdlc background` and `--underlay`

A model learns the floor of its training videos too. Applied to videos filmed on
another floor -- a black track surface, say -- it meets pixels around the animal
it never saw. `--underlay` swaps such a dark floor for one made from the training
videos' own floor, so the model sees what it knows:

```bash
cd /data/proc/fdlc/strohA-xw-radstim
fdlc background                     # plates of every labeled video -> backgrounds/default/
fdlc preprocess --config triplet --underlay backgrounds/default -j 16 /path/to/track/videos
```

`fdlc background` estimates, for each labeled video of the project, the empty
scene -- the per-pixel median of 200 frames spread over the video; the animal is
rarely at the same place, so the median shows the floor without it -- and the
floor region, from where the labeled markers lie. Each video's plate
(`<video>.png`) and floor mask (`<video>-floor.png`) are written to
`backgrounds/<name>/` (`--name`, default `default`); `--frames` picks the frame set
(default `processed`, the one the model was trained on), `--samples` the frames per
video. Look at the plates: a plate showing the animal means it rested in one
place for most of that video, and can simply be deleted from the folder.

With `--underlay DIR`, `preprocess` first takes each video's own median
background (decoding every 5th frame, up to 300 kept), whose dark part -- at most
`--floor-max` (default 40 of 255) -- is the floor. A new floor is stitched from
squares cut out of the plates' floors, overlapping and blended, the same for every
frame of a video (and on every run). Each floor pixel brighter than the background
counts as animal in proportion to how much brighter (fully so at the animal's
brightness; `--animal-diff`, default 25, sets what is animal at all), and only the
rest is swapped: the animal stays, its edge blends into the new floor, and its
shadow becomes a shadow on the new floor. This happens after stabilizing and
before triplet stacking; a still floor is still grey in a triplet. The frame log
gains `floor`, the share of each frame swapped.

This suits a light animal on a dark floor. It changes only the floor: walls,
lighting and the camera's view stay as they are. Compare the results with and
without it (`fdlc apply` on both, or `fdlc compare` on the two runs). `underlay`,
`floor_max` and `animal_diff` can also be kept in a configuration (`--save-config`).

## Original and processed videos

A video can be registered twice under the same id:

- **original** -- the full-resolution recording. Frames for annotation are taken
  from it, so markers are placed on sharp images.
- **processed** -- a downscaled copy. This is the video the model is meant to run
  on, so by default it is also what the model is trained on.

The two are a pair only if they share a **video id**. The id is derived from the
file name, so a downscaled file with a different name must be given the
original's id explicitly:

```bash
fdlc create ws --task reach --bodyparts snout paw tail --experimenters gravio

fdlc add-video ws session1.mp4
fdlc add-video ws session1-320x240.mp4 --processed --video-id session1
```

Without `--video-id`, the second file would be registered as a separate video
`session1-320x240` and nothing would connect it to `session1`.

`fdlc videos <project>` shows, for every id, what is registered, labeled and
extracted under it, and points out what does not fit together:

```text
video id          original   processed  labels in     frames o/p  labeled
session1          1920x1080  192x108    original px   20/20       18/20
session2          1920x1080  -          original px   20/0        20/20
session3-192x108  -          192x108    original px?  0/0         -
  ! session3-192x108: has labels but no original video is registered under this id
  ! session3-192x108: processed video has no original with the same id (see `add-video --video-id`)
```

`labels in` is the pixel space the coordinates are *stored* in -- not which video
was annotated, which is always the original. It does not limit what you can train
on. A trailing `?` means there is no `labels.toml` and the space is inferred from
the current pairing.
`frames o/p` counts the readable frames in `frames/original/` and
`frames/processed/`. `labeled` counts the extracted frames with at least one
marker placed, of all extracted frames (the original ones, or the processed ones
for a video without originals). `fdlc purge --unlabeled-frames` removes the rest.

`--link` controls how the media is stored: `symlink` (default), `copy`, or
`reference` (record the path only). `--exist-ok` re-registers an id; it replaces
the stored media but never writes to the file a previous symlink pointed at.

A processed video is optional. A project with only originals works; see
"Projects without processed videos" under Use cases.

### Registering processed videos by name: `videos --register`

Processed videos usually come as a folder made from the originals -- `reduced/`,
`reduced-640x360/`, `triplet/` -- or sit beside them (`preprocess` writes
`<name>-triplet.mp4` next to `<name>.mp4`). `--register` pairs them with the
originals by name, so no `--video-id` is needed. It takes files, folders and
glob patterns, any number of them:

```bash
fdlc videos ws --register /data/video/reduced-640x360
fdlc videos ws --register /data/video/thakorN/**/*.cam1-triplet.mp4      # the shell expands it
fdlc videos ws --register '/data/video/thakorN/**/*.cam1-triplet.mp4'    # or fdlc does, into subfolders
fdlc extract --all --project ws --match-original
```

Name the project before `--register` (or leave it out inside the project): every
path after `--register` is taken as a video.

A file belongs to an original when its name is the original's name, optionally
followed by a suffix: `Session1_640x360.mp4` and `Session1-triplet.mp4` both
belong to `session1`. Names are compared in slug form -- lower case, every run of
other characters a hyphen -- so an id given by hand with capitals
(`add-video --video-id thakorN-wl-rat1`) still finds `thakorN-wl-rat1-640x360.mp4`;
two ids that differ only in that way (`Rat1`, `rat1`) can't be told apart by name,
and a file fitting both is listed as a mismatch. The files are taken as a whole. If any of them matches no
original, or two match the same one, the mismatches are listed and **nothing is
changed** -- narrow the pattern (`*.cam1-triplet.mp4`, not `*-triplet.mp4`, when
only the cam1 originals are registered). The originals' own files, so a folder
holding both, and labeled `.fdlc.mp4` videos are skipped.

Each matched original gets the file as its processed video, replacing the one it
had; the previous file is not touched, only the link to it. Originals with no
video among them keep what they had. Any number of folders can be kept side
by side and switched between this way -- the project points at one at a time.

The frames in `frames/processed/` were read from the previous videos. Whenever a
video's processed video is newer than its processed frames -- registered again, or
rewritten in place by `fdlc preprocess --overwrite` with other settings (inverted,
a tone curve), at the same size -- `propose`, `train`, `evaluate` and `compare`
read the frames again from it before using them, and say so. To do it at once, run
`extract --match-original` after switching (see "Extract frames"). `videos`
points out frames that are older than their video, and frames whose size no
longer fits:

```text
  ! session1: processed frames are 192x108 but the processed video is 640x360 (run `fdlc extract session1 --match-original`)
```

It also notes a processed video whose frame count differs from its original's.
Frame N of one is then not necessarily frame N of the other, and labels would sit
on the wrong moment; re-encode it without dropping or duplicating frames
(`ffmpeg -fps_mode passthrough`).

## Extract frames

```bash
fdlc extract session1 --project ws --count 20
fdlc extract --all --project ws --count 20 --mode kmeans -j 4
```

(`extract-frames`, the command's earlier name, still works.)

Frames are selected once, on the original video, and written to
`frames/original/`. If a processed video is registered, the same frame indices
are also read from it into `frames/processed/`, under the same file names.

Running it again is safe and **does not select new frames**. It keeps the
existing set and completes it:

- a frame that has become a link to itself is re-read from the video;
- processed frames missing for an original are filled in, which is what happens
  when the processed video was registered after extraction.

`--match-original` reads the whole processed set again, from the processed video
registered now, at the frames already extracted from the original. Use it after
replacing the processed video. The selection, the original frames and the labels
are untouched, so no annotation is lost. With `--all` it skips videos that have
no processed video.

To add frames chosen from where a trained model is unsure or confident, see
`extract --from-run` below.

`--overwrite` discards the set and selects again. Labels are keyed by frame file
name, so after `--overwrite` existing labels may point at frames that no longer
exist. Do not use it on a video you have already annotated unless you intend to
re-annotate.

## Annotate

```bash
fdlc annotate session1 --project ws
```

This opens the napari annotator (the `napari-freedlc` plugin, 0.4 or newer) on the
video's folder, `sources/annotations/<video_id>/`, extracting frames first if there
are none yet (`--count`, `--mode` as for `extract`). napari shows the original frames
and the labels, and saving the keypoints layer (File > Save Selected Layer(s),
Ctrl+S) writes straight into the workspace -- there is one copy of the labels, and
nothing is read back when the window closes:

- `labels.parquet` -- the annotations in long form, in the pixels of the original
  frames you placed them on;
- `labels.toml` -- a record of that pixel space (`space = "original"`).

You can also open a video without `fdlc`: in napari, open the folder
`<project>/sources/annotations/<video_id>` (File > Open Folder, choosing
napari-deeplabcut), or drag it onto the window.

Having a processed video does not change what is stored. The coordinates are
converted to the processed frames when a model is trained or evaluated on them
(see `--frames`), so the labels stay valid if you later replace the processed
video with one of a different size.

Projects annotated with earlier versions may hold labels that were scaled to the
processed video when they were saved (`space = "processed"`, with the scale
used). They keep working: napari shows them in original pixels, and the next save
stores them that way.

Earlier versions showed napari a staging copy of the video, `.annotate/<video_id>/`,
and read the labels back from it when napari closed. The first command to touch
such a video (`annotate`, `extract --from-run`, `import`, `purge`) takes in what
is left there: labels saved there but never read back (a session that did not close
cleanly) go into `labels.parquet`, staged proposals into `proposals.parquet`, and the
folder is renamed `.annotate/<video_id>.migrated`. It is no longer used and can be
deleted.

Marker names are hidden in napari; hold **N** to show them. Marker colors and
sizes come from the project's `[display]` table (see "Marker colors and sizes").

### Removing frames you did not label: `purge --unlabeled-frames`

```bash
fdlc purge --unlabeled-frames                 # list what would go, for every labeled video
fdlc purge --unlabeled-frames --yes           # remove it
fdlc purge session1 --unlabeled-frames --yes  # one video
```

Removes the extracted frames on which no marker is placed: from both frame sets
(`frames/original/` and `frames/processed/`), together with their empty rows in
`labels.parquet`. A frame with even one marker placed stays. Without `--yes`
nothing is removed; the command only says, per video, how many frames would go.

Frames `extract --from-run` added with proposed markers count as unlabeled until
you place or accept a marker, and their proposals go with them; `--keep-proposed`
keeps those frames. A video with no labels at all is left alone unless it is
named, so frames extracted for a video you have not annotated yet are not
removed by accident. A frame that is a link (a migrated project's) loses only
the link. The frames removed can be extracted again later.

## Train

```bash
fdlc train ws --net resnet_50 --epochs 200 --batch-size 8 --device cuda:0
```

Training uses every video that has a `labels.parquet`.

| Option | Default | Meaning |
|---|---|---|
| `--frames` | `processed` | frame set to train on: `processed` or `original` |
| `--net` | `resnet_50` | architecture (with `--from-model`: that model's) |
| `--epochs` | `200` | pose-model epochs (with `--from-model`: 50) |
| `--from-model ID` | - | start from that model's weights, keeping the frames it trained on out of the test set; see "Continuing a model" |
| `--train-list FILE` | - | frames to train on and never test on; see "Keeping frames out of the test set" |
| `--batch-size` | `8` | |
| `--detector-epochs` | `0` | above 0 trains a top-down model (detector, then pose) |
| `--train-fraction` | `0.95` | share of images used for training; the rest are the test set (per group with `[groups]`, see "Mixed groups") |
| `--seed` | `0` | |
| `--device` | auto | e.g. `cuda:0`, `cpu` |
| `--rotate180 [P]` | off | also turn images by 180 degrees, with probability P (0.5 if not given); see Augmentation |
| `--heatmap-radius PX` | `17` | radius of the heatmap targets; see "Heatmap radius" |
| `--mask-unlabeled [W]` | off | markers not labeled in a frame are left out of the loss (or weighed by W) instead of taught as absent; see "Markers labeled in some frames only" |

### Which resolution: `--frames`

`--frames` selects the frame set for the **whole run**, so one dataset never
mixes resolutions.

| `--frames` | Images | Coordinates |
|---|---|---|
| `processed` (default) | `frames/processed/` | in processed pixels |
| `original` | `frames/original/` | in original pixels |

The label coordinates are converted into the chosen set's pixel space when the
dataset is staged. It does not matter which space `labels.parquet` is stored in:
`labels.toml` records that, and the conversion goes whichever way is needed.

Train on the resolution you will run the model on. A model trained on
full-resolution frames performs poorly on downscaled video and the reverse,
because the animal's apparent size differs. See Use cases below for when
`original` is the right choice.

`--frames processed` needs a processed video, with known dimensions, for every
annotated video. If one is missing, training stops before anything is written
and names each video:

```text
cannot use the processed frames for 1 video(s):
  session2: no processed video is registered
register the missing counterpart (`fdlc add-video <project> <video> --processed --video-id <id>`) or choose `--frames original`
```

### What a run produces

Progress is printed while training runs:

```text
Using 57 images and 3 for testing
Starting pose model training...
Epoch 1/200 (lr=0.0005), train loss 0.15812
Epoch 2/200 (lr=0.0005), train loss 0.02725
...
trained -> models/20261007-063121-76fd3f (processed frames)
```

```text
runs/train/<run_id>/
|- run.toml                    parameters, including the frame set
|- dataset/
|  |- annotations/{train,test}.json
|  '- images/<video_id>/       links to the labeled frames
'- train/
   |- train.txt                the same log that was printed
   |- learning_stats.csv       per-epoch numbers
   |- pytorch_config.yaml
   '- snapshot-*.pt
models/<model_id>/             the resulting bundle
```

`models/<model_id>/model.toml` records `frames = "processed"` or `"original"`.

Only frames with at least one labeled keypoint are trained on; frames that were
extracted but never labeled are skipped. Of those, only frames whose image is a
readable file are used. If some are
not, they are left out and the run says so, per video, with the fix:

```text
session1: 3 of 20 labeled frame(s) have no readable image in sources/annotations/session1/frames/original and are left out of training; run `fdlc extract session1` to restore them
```

### Seeing which files are used: `--verbose`

`train`, `apply` and `label` take `-v` / `--verbose`, which lists every file the
command reads and writes, as it gets to them:

```text
$ fdlc train ws --verbose
project /data/ws
frame set: processed
video session1: 20 labeled frame(s)
  labels  /data/ws/sources/annotations/session1/labels.parquet (stored in original pixels, coordinates x0.1 y0.1)
  frames  /data/ws/sources/annotations/session1/frames/processed
dataset /data/ws/runs/train/<run_id>/dataset
  train   /data/ws/runs/train/<run_id>/dataset/annotations/train.json (19 image(s))
  test    /data/ws/runs/train/<run_id>/dataset/annotations/test.json (1 image(s))
  images  /data/ws/runs/train/<run_id>/dataset/images (symlinks to the frames above)
training in /data/ws/runs/train/<run_id>/train
  config     /data/ws/runs/train/<run_id>/train/pytorch_config.yaml
  log        /data/ws/runs/train/<run_id>/train/train.txt
  stats      /data/ws/runs/train/<run_id>/train/learning_stats.csv
  snapshots  /data/ws/runs/train/<run_id>/train/snapshot-*.pt
Using 19 images and 1 for testing
...
model bundle /data/ws/models/<model_id>
  card      /data/ws/models/<model_id>/model.toml
  config    /data/ws/models/<model_id>/pose.yaml
  frames    /data/ws/models/<model_id>/train_frames.txt (the frames it trained on)
  snapshot  /data/ws/models/<model_id>/snapshots/pose-snapshot-best-190.pt  (default)
  from run  /data/ws/runs/train/<run_id>/run.toml
trained -> models/<model_id> (processed frames)
```

Paths are absolute. When the labels are converted for the chosen frame set, the
`labels` line says so (`stored in original pixels, coordinates x0.1 y0.1`). For `apply` the report
names the bundle's config and the snapshot used, each input video (with the file
a symlink resolves to), and the pose file, record and labeled video written for
it. For `label` it names the video, the pose file, where the marker names and
skeleton came from, and the output.

### Continuing a model

```bash
fdlc train --from-model 20261008-180121-f8c7c7              # 50 epochs
fdlc train --from-model 20261008-180121-f8c7c7 --epochs 80 --rotate180
```

`--from-model` starts from an earlier model's weights (its default snapshot)
instead of the ImageNet-pretrained backbone, and trains on all current
annotations, new ones included. The result is a new model; the earlier one is
left as it is.

It is a fresh run, not a resumed one: DeepLabCut's own resume would restore the
optimizer, the epoch counter and the learning rate, which in a finished run has
decayed to 1e-5. Instead the run counts from epoch 1, starts at 1e-4 -- the
middle step of the usual 5e-4 / 1e-4 / 1e-5 schedule, since the model has
learned already -- and steps down to 1e-5 after three quarters of its epochs. The
`--verbose` report shows the model it started from and the schedule.

The earlier model must fit: the same architecture (`--net` defaults to it), the
same markers in the same order, and the same frame set (`--frames`); a top-down
model cannot be continued yet. Otherwise training stops before it starts, saying
what differs.

The frames the earlier model trained on stay in training, so the test set is
drawn only from frames it never saw -- the ones labeled since, and the ones it
was tested on. Its held-out metrics are then honest about the new model. A model
lists the frames it trained on in `models/<model_id>/train_frames.txt`; a model
trained before that file existed is read from its training run's dataset
(`runs/train/<run_id>/dataset/annotations/train.json`). If neither is there,
training stops and asks for `--train-list`.

### A model from another project: `models --import`

```bash
fdlc models --import ../rats                            # that project's latest model
fdlc models --import ../rats --model-id 20261008-180121-f8c7c7
fdlc models --import ../rats/models/20261008-180121-f8c7c7
```

Models are found in the project's own `models/`. To label black mice with a model
trained on white rats in another project, import it: the bundle is copied whole
(snapshots linked into the other project's runs are read through), so it no
longer depends on that project. Its markers must be this project's, in the same
order. After that `propose`, napari's Label frame with fdlc (`--model-id`, or the
latest model), `apply` and `train --from-model` use it like a model trained here.
A model listing no training frames gets `train_frames.txt` from its training run
in the other project. Those frames are the other project's, so a model continued
from it here trains, and is tested, on this project's labels alone.

### Keeping frames out of the test set

```bash
fdlc train --train-list keep.txt
fdlc train --from-model 20261008-180121-f8c7c7 --train-list keep.txt   # both lists together
```

`--train-list` names frames that are always trained on and never tested on, one
`<video_id>/<image>` per line, the form `train_frames.txt` uses; `#` starts a
comment. A model's `train_frames.txt` can be given as it is: a run from scratch
with it tests on the same pool of frames as a continued model, so the two
compare fairly.

The test set stays the usual share of all labeled frames (`--train-fraction`),
drawn from the frames not on the list; when those are fewer, all of them are
tested on. Without a list the split is the same as before. Training reports how
many listed frames it keeps and how many frames the test set is drawn from, and
stops before it starts when every labeled frame is on the list. Listed frames
that are no longer labeled are skipped.

### Mixed groups of animals or setups: `[groups]`

Training picks its test frames per group of videos: every group gives the same share
(`--train-fraction`) of its labeled frames to the test set, and a group with two or
more frames at least one to each set, so the training and the test set both hold
frames of every group -- the Stanford videos and the track data, say. A plain random split over all frames often leaves a small
group out of the test set altogether, and the model's test error then says nothing
about it.

By default video ids are read as `<lab>-<experimenter>-<subject>` and a video's group
is its lab: `stanford-jg-ra14` is in `stanford`, `track-wl-ra02-cam1` in `track` (the
last field takes the rest of the id). Ids that do not follow the scheme form the group
`other`. When all videos are in one group, the split is the one it always was.

The scheme, and the field that names the group, are set in `project.toml`:

```toml
[groups]
naming = "<subject>_<session>_<camera>"   # fields are <name>; the text between them is matched as written
by = "session"                            # without `by`: the first field
```

Or name the groups by patterns of their video ids (`*` any text, `?` one character,
`[ab]` one of the listed); a video belongs to the first group, in the table's order,
that one of its patterns matches, and videos matching none form the group `other` (a
name the table cannot use):

```toml
[groups]
stanford = ["stanford-*"]
track = ["track-*", "*-treadmill-*"]
```

Frames on a `--train-list` stay in training as before, within their group.
`fdlc videos` shows each video's group when there is more than one, and `fdlc train`
says how many frames each group gives to training and to the test set.

### Augmentation

Images are augmented on the fly with DeepLabCut's defaults: rotation up to 30
degrees and rescaling between 0.5x and 1.25x (applied to half the images), a
448x448 keypoint-aware crop, Gaussian noise and motion blur. Horizontal flips
are off. Frames smaller than the crop are padded to it first, so at 640x360 a
training image is a padded full frame and at 192x108 it is mostly padding.
Apart from `--rotate180` below, these are not configurable from `fdlc train`.
`train/pytorch_config.yaml` holds the configuration as trained, with the
options given to `fdlc train` applied; it becomes the model's `pose.yaml`.

`--rotate180` adds a half turn, applied with probability P (0.5 when given
without a value) before that rotation, so the model sees the animal at
orientations around both 0 and 180 degrees, each varied by up to 30 degrees:

```bash
fdlc train --rotate180              # half of the images turned round
fdlc train --rotate180 0.3          # 30 percent of them
```

A half turn is a rotation, not a mirror image, so the animal's left stays its
left and left/right markers (head_left/head_right, hip_left/hip_right) keep their
names. A horizontal or vertical *flip* would swap them and is not offered. The
half turn is exact -- no interpolation, no border -- because it is done as both
flips at once. The setting is recorded in the run's `run.toml` and in the
`augmentation` line of the `--verbose` report.

### Heatmap radius

The model learns each marker as a heatmap: in training, the target for a marker
is a Gaussian blob centred on the label, and the small offsets that refine a
prediction below the heatmap's resolution are learned within the same radius.
`--heatmap-radius` sets that radius; DeepLabCut's default is 17 px.

```bash
fdlc train --heatmap-radius 12     # tighter targets
fdlc train --heatmap-radius 25     # wider ones
```

The radius is in pixels of the image the network is fed: the training frame
(`--frames`), after the rescaling augmentation. The Gaussian's standard
deviation is two thirds of it (11.3 px at 17). A wider target is easier to learn
and tolerates labels that are a little off; a tighter one asks for more precise
predictions and keeps the targets of markers that lie close together apart.

The radius is the same for every marker and everywhere in the frame, and in
pixels, not relative to the animal: where the animal looks larger -- rearing
toward the camera at the walls, or an image enlarged by augmentation -- the
target covers less of it. The radius is recorded in the run's `run.toml` and in
`pose.yaml`, and listed by `--verbose`. Compare a model trained with another
radius to the current one with `fdlc compare` (see "Compare two models or two
runs").

### Markers labeled in some frames only: `--mask-unlabeled`

```bash
fdlc train --mask-unlabeled          # unlabeled markers left out of the loss
fdlc train --mask-unlabeled 0.1      # weighed by 0.1 (DeepLabCut's gradient_masking default)
```

A marker that a frame's labels leave out is, by default, taught as absent: its
heatmap target is all zeros, at full weight. That is right when the marker is
hidden and you labeled everything you could see. It is wrong when the marker is
visible but unknown -- paws placed from a pressure plate are known only while on
the floor, and markers added to a project are missing from every frame labeled
before. Taught as absent there, the model learns to miss them.

`--mask-unlabeled` sets DeepLabCut's `gradient_masking` on the pose heads: in a
frame where a marker is not labeled, its whole heatmap is weighed by `W` (default
0, left out) instead of 1. The marker is then learned only from the frames that
label it. The price is that the model no longer learns from those frames that the
marker is *not* somewhere, so give it enough labeled frames, hidden ones included
where you can tell.

In a multi-animal project it needs a top-down model (`--detector-epochs`):
bottom-up, a marker missing on one animal would mask it on all of them. A model
continued with `--from-model` can use it too. The setting is in `run.toml`'s
training config and in `--verbose`'s log.

## Evaluate

```bash
fdlc evaluate ws <model_id>
fdlc evaluate ws <model_id> --videos session1 session2 --pck 20
```

Runs the model on the labeled frames and reports the error against the
annotations, in pixels. It scores on the frame set the model was trained on,
read from `model.toml`; the annotations are converted to match. The metrics are
printed and stored on the run and the model card. `--videos` limits it to some
videos; by default every annotated video is scored.

**Every labeled frame is scored, including the ones the model was trained on.**
That makes it a check of how well the model fits its own annotations, not of how
well it generalizes; a large error here means the model cannot even reproduce
its training data. The held-out numbers are the test metrics computed during
training, on the frames `--train-fraction` left out, in
`runs/train/<run_id>/train/learning_stats.csv` and printed in the log. To
score two models on frames neither has seen, use `compare` (see "Compare two
models or two runs").
`--pcutoff` (default 0.6) sets which predictions count as confident.

The report gives both the mean and the median error, overall and per marker
(`per_bodypart`, `per_bodypart_median`). Read them together: pose errors are
heavy-tailed, so a marker that is exact in most frames and lost in a few shows a
small median and a large mean. `--pck 20` adds the share of predictions within
20 px, overall and per marker (`per_bodypart_pck`), which says how often a marker
is usable.

`--frames original|processed` overrides the frame set. Errors are then in that
set's pixels, so numbers from different frame sets are not directly comparable:
the same miss is 2x larger in pixels on frames twice the size.

## Apply to videos

```bash
fdlc apply --project ws --model-id <model_id> session1-320x240.mp4 --labeled-video
fdlc apply --project ws --model-id <model_id> reduced-640x360/ --device cuda:0 --batch-size 32
```

`apply` runs on the video files you pass (files, folders or globs), so the
resolution is your choice of file. Pass video of the resolution the model was
trained on: processed-size video for a model trained with `--frames processed`,
full-resolution video for one trained with `--frames original`.

Where the results go:

- with `--project`, to an analyze run, `runs/analyze/<run_id>/`. Each video's
  files are named after it and sit side by side: `session1.parquet` (the pose),
  `session1.toml` (a record naming the video and model), and with
  `--labeled-video` `session1.mp4`. This is what `extract --from-run` and
  `compare` read (see below). The run records the `--pcutoff` its labeled videos
  were drawn with (default 0.6: a marker is drawn when its likelihood reaches it).
  `--out DIR` writes the files into `DIR` instead; the run still lists them.

  Two videos with the same file name in one `apply` would overwrite each other's
  files, so `apply` refuses them before it starts; apply them in separate runs.
  It also refuses `--out` the videos' own folder together with `--labeled-video`,
  where `session1.mp4` would replace the video itself, and a video named `run`.
  Runs made before this layout keep a folder per video (`<video>/pose.parquet`,
  `run.toml`, `labeled.mp4`); every command still reads them.
- with `--beside-video`, next to each video as `<stem>.fdlc.parquet`,
  `<stem>.fdlc.toml` and `<stem>.fdlc.mp4`. No run is made, so these cannot be
  used with `extract --from-run`.
- with `--model <bundle>` instead of `--project`, a model bundle is used on its
  own, without a project, and the results go to `--out` (default
  `dlc-predictions/`).

A pose parquet has one row per frame, individual and marker: `frame, individual,
bodypart, x, y, likelihood`, in the pixels of the video it was run on.

### Animals filmed larger or smaller: `--scale`

```bash
fdlc apply --project ws --model-id <model_id> runway-640x360/ --scale 0.77
```

A model finds animals best at the size it learned them. Footage from another rig
can show them larger or smaller at the same resolution -- a camera nearer the
floor, another lens -- and `--scale` makes up for it: every frame is resized by
the factor before the model sees it (and the detector, for a top-down model),
and the positions are written in the video's own pixels all the same, so the
pose lines up with the video and `label`, `compare` and `extract --from-run` work
as usual. The record and `run.toml` keep the factor (`params.scale`).

The factor is the ratio of the sizes: the animal's length in the training videos
over its length in the new ones, in pixels. A rat 200 px from nose to tail base
where the training rats were 155 px wants `--scale 0.77` (155 / 200). To measure
it, take one stretched body length (a high percentile of nose to tail base over a
session, which favours the animal walking straight) from a run on each kind of
footage. Training with scale augmentation (`affine: scaling: [0.5, 1.25]` in
the default) covers part of the difference; the factor is for footage outside it.

A model whose own inference transforms resize its input (`resize`,
`longest_max_size`), and a top-down model, which crops each animal to a fixed
size, sees the animals at about the same size whatever `--scale` is; `apply` warns
when it is given to one.

## More frames from a model's own results: `extract --from-run`

```bash
fdlc apply --project ws --model-id <model_id> reduced/*.mp4 --labeled-video
fdlc extract --from-run latest --project ws --count 10
fdlc annotate session1 --project ws
fdlc train ws
```

`--from-run` reads the poses of an analyze run and adds up to `--count` frames to each
video's frame set, with the model's marker positions proposed for them:

- **unsure** frames, in which few or none of the markers would be drawn in the
  labeled video -- what the model handles worst, and where the labeled set lacks
  coverage;
- **confident** frames, in which the most markers are drawn with the highest
  likelihood -- where the model looks right. Checking those shows whether its
  confident predictions really are accurate.

`--best K` sets how many of the `--count` are confident (default: half, rounded down,
so `--count 10` gives 5 of each and `--count 5` gives 2 confident, 3 unsure); `--best 0`
adds unsure frames only. The run is named by its id, a unique start of it,
`latest`, or its directory. Give a video to limit it to that one.

A frame is unsure when at most `--max-shown` markers reach the pcutoff (default:
a third of the markers, rounded down; 5 of 15), and confident when it shows as
many markers as any frame does. The pcutoff is the run's own unless `--pcutoff`
is given. The picks are spread over each group: its frames are split, in time
order, into as many runs of equal length as there are picks, and the best of
each run is taken -- for unsure frames the fewest markers drawn, then the lowest
mean likelihood; for confident ones the highest mean likelihood. A long episode
therefore gets more picks than a short one, but never neighbouring frames of it.

The frames already extracted, and their labels, are kept; frames already in the
set are not picked again. The new frames are read from the original video and,
when one is registered, from the processed video, under the same names. A run
on either video serves, since both have the same frame numbers.

### The proposed markers

The run's positions are written as proposals, `proposals.parquet` beside the
video's `labels.parquet`, scaled to original pixels and with their likelihoods. Only
markers that reach the pcutoff -- those the labeled video draws -- are placed;
`--propose-all` places every marker, and `--no-propose` none. Proposals already
there for other frames are kept, and the previous file is kept beside it as `.bak`.
Your labels and `labels.parquet` are not touched.

In napari the proposals are a layer of their own, `<video> proposals`, drawn as `x`
beside your labels layer (`<video> labels`). They become labels only when you save
**that layer**: napari then merges it into `labels.parquet` -- adding its points,
never deleting a label you already have. So:

1. select the `<video> proposals` layer and go through every proposed frame:
   move the markers that are wrong, delete those you cannot place, place the
   missing ones;
2. save that layer (Ctrl+S); every frame in it is added to your labels, so do
   this only once you have checked them all.

Closing without saving that layer leaves the proposals where they are, as
proposals, for the next session. Frames that hold labels are dropped from the
proposals file when labels are saved (and when `annotate` closes), and it is removed
once none are left.

```text
run 20261008-094012-3fa2c1, pcutoff 0.6: per video, up to 5 frame(s) showing at most 5 of 15 marker(s) and 5 showing the most
session1: added 5 unsure (of 1312, showing 0-4) and 5 confident (of 80211, showing 15) -> ws/sources/annotations/session1/frames/original
  proposed 87 marker(s) -> ws/sources/annotations/session1/proposals.parquet
```

Every individual's markers count towards the total, so in a multi-animal
project a frame in which one animal is seen well is not unsure even if another
is missed. Proposed positions go to the project's individuals in the order the
model numbers them.

### The frame on screen: `propose`, and napari's Label frame with fdlc

```bash
fdlc propose session1 --image img0042.png --project ws
fdlc propose session1 --frame 42 --frame 77 --project ws
```

Runs a trained model on extracted frames -- the project's latest, or `--model-id` --
and writes its markers as proposals, as `extract --from-run` does (see "The proposed
markers"), without needing an analyze run of the whole video. The model runs on the
frame set it was trained on (the processed frames, by default), and its markers are
scaled to original pixels. `--pcutoff` sets the likelihood a marker needs to be
placed (default 0.6), `--all` places every marker. A frame that already holds labels
is left alone: proposals are for frames not labeled yet. `--relabel` proposes for
labeled frames too; their saved labels are not changed by it.

For many frames, `--images-from FILE` reads their names from a file, one per line
(`-`: standard input). The frames run eight at a time; after each eight the proposals
so far are written and a `progress <done>/<total>` line is printed. A frame number
(`--frame 42`) is named as the extracted frame of that number is, however many digits
the video's frame numbers have.

In napari, a workspace video's Keypoint controls have a **Label frame with fdlc**
button, also on **Shift+L** (rebindable in *Customize shortcuts…*). It runs
`fdlc propose --relabel` on the frame on screen, in the background, and replaces
that frame's markers in the video's labels layer with the model's, as one undo step
(Ctrl+Z brings yours back; when the model places no marker, yours stay). Correct
them, then save the labels. **Label all unlabeled frames** does the same for every frame
of the video with no marker yet, showing its progress; a run can be stopped.

The button needs FreeDLC installed. napari uses FreeDLC from its own Python
environment first, else the `fdlc` on its `PATH`, and checks `fdlc version --json`
before the first run: a FreeDLC older than napari-freedlc's annotation contract is
refused, saying what to update. It starts `fdlc propose --serve` once and keeps it
running, so the model is loaded once, not on every click (see
[workspace_contract.md](workspace_contract.md)).

## Markers from elsewhere: `import labels` and `import run`

```bash
fdlc import run   session1.smoothed.parquet --kind processed            # a whole pose, as an analyze run
fdlc import labels session1.paws.parquet --kind processed --count 20          # markers at 20 frames, as labels
fdlc import labels session1.paws.parquet --kind processed --labeled-frames   # added to the frames you have
fdlc import labels other.parquet --rename nose=head_nose --drop-unknown --propose
```

Markers made outside the project -- by another project's model, by a smoother that
cleaned a model's output (Mufasa's Kalman smoother), or by a measurement (paw
positions from a pressure plate) -- come in from a parquet file in either layout:

- **long**, FreeDLC's own (what `apply` writes): one row per frame and marker, with
  `frame`, `bodypart`, `x`, `y` and, optionally, `individual` and `likelihood`;
- **wide**, Mufasa's: one row per frame, with `<marker>_x`, `<marker>_y` and,
  optionally, `<marker>_p`. A `frame` column, else the row number, is the frame.
  Other columns (a smoother's `<marker>_var_x`, say) are left out, and Mufasa's
  `0, 0` with likelihood 0 is read as a missing point.

**The markers must be the project's.** They are matched by name, never by position.
A marker the project doesn't have stops the import, with its name;
`--rename FILE=PROJECT ...` maps names, `--drop-unknown` leaves the others out, or
add the markers to `project.toml`. In a one-animal project the file must hold one
animal; in a multi-animal one its individuals must be the project's (a model's
numbered `idv0`, `idv1`... go to them in order).

**The video.** Each file belongs to a registered video, found from its name the way
`videos --register` matches names (`session1.parquet`, `session1-triplet.parquet` and
`session1.cam1.fdlc.parquet` all belong to `session1`), or given with `--video FILE`
or `--video-id ID` (one file at a time). The coordinates are in the pixels of the
video the markers were made on. When only one of the original and processed videos
is registered, that is the one; otherwise coordinates beyond the processed video
mean the original, and when they fit both, `--kind original|processed` says which.

### As an analyze run: `import run`

The whole pose becomes an analyze run, written as `apply` writes one -- the file
named after the video (its registered media), beside a record whose `inputs` name
that video -- so `compare`, `extract --from-run` and `label` take it like a model's.
Several files make one run, one pose per video. The coordinates are kept in the
video's pixels; `run.toml` lists where they came from (`params.imported_from`), and
`--note` adds a note. This is how a smoothed pose is compared with the model's:

```bash
fdlc apply --project ws --model-id <model_id> reduced/session1-640x360.mp4
fdlc import run session1_smoothed_v2.parquet --project ws --kind processed --note "Kalman v2"
fdlc compare <apply run> latest --project ws
```

### As labels: `import labels`

The markers at the frames chosen are added to the video's labels, ready to check in
`annotate`:

- `--count N` (default 20): N frames spread evenly over those with markers;
- `--frames 120,450,900-910`: these;
- `--all`: every frame with markers;
- `--labeled-frames`: the frames already labeled -- adding new markers (paws, say)
  to the labels you have.

`--min-likelihood` places only markers at least that likely. Frames not extracted
yet are extracted, from the original video and, when one is registered, the
processed one. The positions are converted to original pixels, as labels made in
`annotate` are (or to the pixels older labels of the video are stored in).

A marker already labeled in a frame keeps its position; `--overwrite` replaces it.
The labels go into `labels.parquet`, whose previous version is kept as `.bak`.
`--dry-run` says which frames would be labeled and changes nothing.

**Not while napari has the video open.** napari would save its own labels over the
imported ones, so `import labels` refuses while napari-freedlc has the video open
(it keeps `.napari.lock` in the video's folder), and says so. Save and close the video
in napari first; `--force` imports anyway. `purge --unlabeled-frames` refuses likewise.
`--propose` is not refused: proposals are a file of their own.

`--propose` writes the markers as proposals instead (`proposals.parquet`), as
`extract --from-run` does (see "The proposed markers"): a layer to check in napari
and accept by saving it. Then `labels.parquet` is not touched, and frames already
labeled are left out.

## Compare two models or two runs

```bash
fdlc compare <model_A> <model_B>                       # against the labels
fdlc compare <run_A> <run_B>                           # two `apply` runs, no labels needed
fdlc compare 20261012-0901 latest --top 10 --far 15    # run ids may be shortened; `latest` is the newest
```

`compare` tells from the names whether it is given models or analyze runs: a
model id (or a prefix unique among the models), else a run as `extract --from-run`
takes one -- its id, a unique prefix, `latest`, or its directory. Both must be of
one kind. `--json` prints the full result instead of the table.

### Two models

Both models are scored against the labels on the labeled frames **neither of
them trained on**, read from each model's `train_frames.txt` (see "Continuing a
model"). A model continued with `--from-model` keeps the earlier model's frames in
training, so its test frames are among these. Each model runs on the frame set
it was trained on, and both are reported in the same pixels: the frame set both
were trained on, else the original frames (`--frames` chooses).

```
scored on 80 of 440 labeled frame(s), the ones neither model trained on (A trained on 360, B on 400)
A = 20261008-180121-f8c7c7
B = 20261012-090114-3a1d22
errors in processed pixels; PCK within 10 px; closer: share of labeled markers each model put nearer the label

                          median          mean           RMSE            PCK          closer
marker               n       A      B       A      B       A      B       A      B       A      B
-------------------------------------------------------------------------------------------------
all               1200    1.52   1.31    6.48   4.02   29.80  17.10     93%    96%     41%    55%
head_nose           80    1.10   1.02    2.31   2.20    4.10   3.92     99%    99%     46%    50%
...
```

Per marker it gives each model's median, mean and RMSE error, the share within
`--pck` pixels (default 10), and under *closer* how often each model put the
marker nearer the label than the other did (the rest are ties). `n` counts the
labeled markers scored. The fewer frames are left over, the less the
difference between the models means: with a few dozen frames, label more before
reading much into a difference of a pixel.

A model without `train_frames.txt` whose training run is gone cannot say which
frames it saw; `--all-frames` scores both on every labeled frame instead, which
flatters both. `--videos` limits the comparison to some labeled videos.

### Two runs

Two `apply` runs of different models on the same videos are compared with each
other; no labels are needed, and every frame of every video both runs analyzed
counts. A run on a processed video and one on its original pair up, as they do
for `extract --from-run`; positions are compared in the pixels of the kind both
ran on, else the original (`--frames` chooses).

```
A = run 20261012-101500-5c1e0a (model 20261008-180121-f8c7c7), pcutoff 0.6
B = run 20261012-103020-77b9d4 (model 20261012-090114-3a1d22), pcutoff 0.6
2 video(s) in both, 216000 frame(s); distances in processed pixels, where both runs draw the marker
drawn: share of frames the marker is drawn (likelihood at or above pcutoff); differ: share drawn by one run only, or by both more than 10 px apart

                     drawn       likelihood      distance
marker                 A      B       A      B  median    p95  differ
---------------------------------------------------------------------
all                  88%    93%    0.86   0.91    0.84    6.2      9%
back_L2              71%    84%    0.72   0.83    1.40   14.8     22%
...

session1: the runs differ on 9412 of 108000 frame(s)
    frame       time  differing  mean distance
     3150    1:45.00          6           18.3
    ...
```

Per marker: how often each run draws it (likelihood at or above the run's own
`pcutoff`, or `--pcutoff`), its mean likelihood, how far apart the runs put it
where both draw it (median and 95th percentile), and *differ*, the share of
frames where one run draws it and the other does not, or both draw it more than
`--far` pixels (default 10) apart.

Which model is right cannot be told without labels, but where the two disagree
at least one is wrong. For every video `compare` lists `--top` frames (default
5) where they disagree most -- the most markers differing, then the largest mean
distance -- spread over the video's disagreeing frames the way
`extract --from-run` spreads its picks. Those are good frames to label next.

Runs of a multi-animal project are not compared yet: the two runs' individuals
are not matched to each other.

## Labeled videos and tracking

```bash
fdlc label session1.mp4                                  # from session1.fdlc.parquet beside it
fdlc label session1.mp4 --parquet runs/analyze/<run_id>/session1.parquet --project ws --model-id <model_id>
fdlc track session1.fdlc.parquet --max-distance 50 --max-gap 10
```

`label` draws a pose file onto its video: markers at or above `--pcutoff` and
the skeleton between them. The marker names and skeleton come from `--model`
or `--project`/`--model-id` when given, and otherwise from the `.fdlc.toml`
beside the pose file. `track` is for multi-animal output: it links each frame's detections
into identities by centroid distance and writes `<base>.tracked.fdlc.parquet`.


### Removing labeled videos: `purge --labeled-videos`

```bash
fdlc purge --labeled-videos                      # list them, with their sizes
fdlc purge --labeled-videos --yes                # remove them
fdlc purge session1 --labeled-videos --yes       # only session1's
fdlc purge --labeled-videos --run <run_id> --yes # one run's (--run may be repeated)
```

Removes the labeled videos `apply --labeled-video` wrote for analyze runs --
`session1.mp4` beside `session1.parquet`, or `labeled.mp4` in runs made before --
wherever `--out` put them. A run's source video is never taken for one. The poses stay, so
`extract --from-run` and `compare` keep working, and a labeled video can be drawn
again from a pose when it is wanted:

```bash
fdlc label session1.mp4 --parquet runs/analyze/<run_id>/session1.parquet --project ws --model-id <model_id>
```

Labeled videos written beside the source videos (`apply --beside-video`,
`fdlc label`) do not belong to the project and are left alone. `--labeled-videos`
and `--unlabeled-frames` can be given together; `--yes` then removes both.

## Marker colors and sizes

A `[display]` table in `project.toml` sets how markers are drawn in the annotator
and in labeled videos, and how skeleton lines are drawn in labeled videos (the
annotator draws no lines):

```toml
[display]
dotsize = 6            # markers without a size of their own
colormap = "tab20"     # colors for markers without a color of their own
line_color = "white"   # skeleton lines without a color of their own
line_width = 1

[display.bodyparts]
head_nose = { color = "red", size = 10 }
head_mid  = { color = "orange" }
back_T4   = { color = "#00c0ff", size = 8 }

[[display.edges]]
between = ["head_nose", "head_mid"]
color = "red"
width = 2

[[display.edges]]
between = ["back_T4", "back_T8"]
color = "#00c0ff"
```

Every key is optional. Colors are names (`red`, `orange`, `tab:blue`) or hex
codes. Sizes are dot diameters in pixels of the image they are drawn on: the
full-resolution frame in the annotator, the video in a labeled video -- so the
same size looks three times larger on a 640x360 video than on 1920x1080 frames.
An edge is named by its two markers, in either order, and must be in the
skeleton.

Markers without a color of their own take one from `colormap`, in the order of
`bodyparts`. A palette (`tab10`, `tab20`, `Set3`, `Dark2`, ...) gives its colors in
order, which keeps neighbouring markers distinct; a gradient (`viridis`,
`plasma`, ...) is sampled evenly across its range. Without `colormap`, the
annotator uses `viridis` and labeled videos a hue wheel.

The table is checked whenever the project is opened: a misspelled marker, an
edge not in the skeleton, an unreadable color or an unknown key stops the
command with a list of what is wrong.

`fdlc display` shows the table's defaults, and `fdlc display --dotsize N` sets the
size of markers without a size of their own. In napari, the Keypoint controls' Point
size sets it too, through `fdlc display --dotsize` when you let go of the slider:
napari-freedlc never writes `project.toml` itself. Rewriting the file keeps the tables
FreeDLC does not use (napari-freedlc's `[napari]`), but not comments. `fdlc
label --dotsize R` draws every marker with radius `R`, overriding the table.
`apply --beside-video` stores the table in the `.fdlc.toml` sidecar, so a later
`fdlc label` draws the same style.

## Skeleton configs

```bash
fdlc list skeletons                      # the bundled configs
fdlc list skeletons RodentH5B7T3         # one config's markers, edges and segments
fdlc create ws --task reach --skeleton-config RodentH5B7T3
fdlc export-skeleton ws --name MyRig     # this project's markers and edges as a config
```

A skeleton config names a rig's markers, its skeleton edges and its kinematic
tree (segments), in the table layout mufasa's `project.toml` uses. Bundled:
`RodentH5B7T3` (5 head, 7 back and hip, 3 tail markers), `RodentH5B7T3G1` (and the
`testes`) and `RodentH5B7T3G1P4` (and the paws, `paw_LF` … `paw_RH`, the names
mufasa's gait model and its tactile_paws.py use).
`--skeleton-config` takes the markers and edges from one; `export-skeleton`
writes one from a project, to `.fdlc/skeletons/` by default.

## Upgrading a project

```bash
fdlc upgrade              # list the moves
fdlc upgrade --yes        # make them
```

Projects made before kept every registered video in a folder of its own
(`sources/videos/<kind>/<video_id>/video.<ext>` and `video.toml`). Now a video's
files sit side by side, named by its id: `sources/videos/<kind>/<video_id>.<ext>`
and `<video_id>.toml`. Every command refuses a project in the old layout and says
to run `fdlc upgrade`, which moves the files into place.

Nothing is moved while anything is in the way -- another file in a video's
folder, or a file already at the new name; `upgrade` lists them instead. A
symlink is moved as a link, so the source videos it points at are never touched.
Annotations, models and runs stay as they are. Runs of `apply` made before keep
their folder per video and are still read as they are.

## Legacy projects

```bash
fdlc migrate /path/to/legacy-project ws
```

Converts a DeepLabCut project (`config.yaml`, `labeled-data/`,
`dlc-models-pytorch/`) into a workspace: its videos, annotations and trained
models. `--link` sets how files are brought across (`symlink` by default),
and `--no-videos`, `--no-annotations`, `--no-models` leave parts out. The
legacy project is only read.

## Use cases

### Train at the processed resolution (the default)

Register both videos under one id, annotate, train:

```bash
fdlc add-video ws session1.mp4
fdlc add-video ws session1-320x240.mp4 --processed --video-id session1
fdlc annotate session1 --project ws
fdlc train ws
```

You annotate on full-resolution frames; the model learns from, and is later run
on, the downscaled video.

### Adding markers known only in some frames (paws from a pressure plate)

New markers need a new model: `--from-model` needs the same markers. Paw
positions from Mufasa's `scripts/tactile_paws.py` (`<stem>.cam1-triplet.paws.fdlc.parquet`,
markers `paw_LF`, `paw_RF`, `paw_LH`, `paw_RH`) exist only while a paw is on the
floor, so the frames say nothing about a paw in the air:

```bash
# 1. add paw_LF paw_RF paw_LH paw_RH to `bodyparts` in ws/project.toml (and edges, if wanted)
# 2. the paws at frames already labeled, then at new frames spread over the plate sessions
fdlc import labels plates/*.paws.fdlc.parquet --project ws --labeled-frames --dry-run
fdlc import labels plates/*.paws.fdlc.parquet --project ws --labeled-frames
fdlc import labels plates/*.paws.fdlc.parquet --project ws --count 40
# 3. check them, and label paws in the air where you can (napari: Shift+L proposes the rest)
fdlc annotate <video_id> --project ws
# 4. a new model; paws not labeled in a frame are left out of the loss, not taught as absent
fdlc train ws --mask-unlabeled --rotate180 --epochs 200
```

Without `--mask-unlabeled`, every frame labeled before the paws were added, and
every frame with a paw in the air, would teach the model that the paws are not
there. The plates tie each paw to the right foot (132 of 141 against blind labels
on five sessions); check the frames in `annotate` before training.

### Train at the original resolution

```bash
fdlc train ws --frames original
```

Works whether or not processed videos exist. Use it when the model will be
applied to full-resolution video, or to check whether the downscaling is what
limits accuracy. Compare the two models by applying each to its own resolution,
not by their pixel errors.

### Projects without processed videos

There are no processed frames to train on, so the
default cannot be used. Pass the flag on every run:

```bash
fdlc train ws --frames original
```

This is also the right command when the only videos you have are already small
and were registered as originals: "original" means "the frames you annotated
on", not "high resolution".

### Adding a processed video after annotating

```bash
fdlc add-video ws session1-320x240.mp4 --processed --video-id session1
fdlc extract session1 --project ws      # fills in frames/processed/
fdlc train ws
```

No re-annotation is needed. `labels.toml` says the labels are in original
pixels, and training scales them down.

This relies on `labels.toml`. Labels ingested before that file existed have no
record, and their space is then inferred from the videos registered *now* --
which would wrongly read original-space labels as processed once a processed
video is added. If `sources/annotations/<video_id>/labels.toml` is missing,
write it first by opening and closing the annotator **before** registering the
processed video:

```bash
fdlc annotate session1 --project ws    # save, close
```

### Replacing the processed video with one of another size

```bash
fdlc add-video ws session1-640x360.mp4 --processed --video-id session1 --exist-ok
fdlc extract session1 --project ws --match-original
fdlc train ws
```

For a folder of them, `fdlc videos ws --register <folder>` replaces the first
command for every video at once, followed by `fdlc extract --all --project ws
--match-original`.

The labels need no attention: they are converted to whatever processed video is
registered when you train, including labels that an earlier version stored
already scaled for the old size.

The processed *frames* do need replacing, since the ones on disk were read from
the old video: `--match-original` re-reads the same frame indices from the new
video. It never reselects frames.

The conversion is a pure scale. The processed video must show the same field of
view as the original; a processed video that is *cropped* is not supported.

### Which space are my labels in?

```bash
cat ws/sources/annotations/session1/labels.toml
```

```toml
video_id = "session1"
space = "original"
scale_x = 1.0
scale_y = 1.0
```

## Troubleshooting

### The model predicts nothing: likelihoods near 0, points on a regular grid

Look at `runs/train/<run_id>/train/learning_stats.csv`. If
`losses/train.bodypart_locref` is exactly `0.0` and the heatmap loss falls to
around `1e-9` within a few epochs, the model was trained without labels: every
target was blank, and it learned to output zeros. Versions before the fix wrote
an empty bounding box for each annotation, which DeepLabCut's loader discards
without a message. Models from those versions are unusable; update and retrain.
A healthy run shows a non-zero locref loss and a heatmap loss that decreases
gradually. Training now refuses to start if the loader keeps fewer labeled
images than the dataset holds.

### `cannot use the processed frames for N video(s)`

The default `--frames processed` needs, for every annotated video, an original
and a processed video registered under the same id. The message names each video
and what is missing; `fdlc videos <project>` shows the whole picture. Register
the missing counterpart under the same id (`--processed --video-id`), or train
with `--frames original`. The usual cause is a downscaled file that was
registered under its own id instead of the original's.

### `N of M labeled frame(s) have no readable image ... left out of training`

Frame files are missing or are broken links. Run
`fdlc extract <video> --project <project>` (without `--overwrite`) and
train again.

### Frames that are symlinks to themselves (`Too many levels of symbolic links`)

Left behind by `fdlc annotate` in versions before the link fix, which
replaced each frame with a link to itself when the annotator closed. The
labels are intact. `fdlc extract` or `fdlc annotate` re-reads those
frames from the video at the index in their file name. Do not use
`--overwrite`.

### napari: `No supported images were found`

The frames are links that point at missing files (a migrated project's); newer
`napari-freedlc` versions say how many and show one. Same fix as above: re-run
`fdlc annotate`, which restores the frames.

### `cannot open the annotator (the installed napari-deeplabcut cannot open a workspace project's folder ...)`

`fdlc annotate` opens the video's folder in napari, which needs napari-freedlc 0.4
or newer; an older one, or the PyPI napari-deeplabcut, does not know the workspace
layout. Update the clone and reinstall it (`git -C napari-freedlc pull`,
`pip install -e ./napari-freedlc`).

### Training prints nothing between the dataset warnings and `trained -> ...`

An older version that attached no log handler. Per-epoch numbers are still in
`runs/train/<run_id>/train/learning_stats.csv`.

### `File .../dataset/annotations/train.json does not exist`, or `analyze_images() got an unexpected keyword argument 'detector_runner'`

Bugs in older versions of `fdlc train` and `fdlc evaluate`; update.

### napari-freedlc: `needs Qt 6 (PySide6 or PyQt6), but napari is running on PyQt5`

napari-freedlc is Qt 6 only, and napari started on a Qt 5 binding: when several
are installed, qtpy, through which napari picks one, prefers PyQt5 (still the
default of `napari[all]`). `fdlc annotate` asks for PySide6 (it sets
`QT_API=pyside6` unless you have set it). For napari started some other way,
`export QT_API=pyside6`, or remove PyQt5: `pip uninstall pyqt5 pyqt5-qt5 pyqt5-sip`.
(Older versions failed here with `super-class __init__() of type KeypointControls
was never called`.)

### Qt: `Could not load the Qt platform plugin "xcb"`

Qt 6.5 and later need the `xcb-cursor` system library on Linux with X11 (also
over SSH X forwarding): `sudo apt install libxcb-cursor0`.

### napari-freedlc fails to import with `cannot import name 'SYMBOL_TRANSLATION_INVERTED'`

napari 0.9 removed a name the plugin uses. napari-freedlc requires `napari<0.9`,
so this usually means napari was upgraded by another install, or the PyPI
napari-deeplabcut replaced napari-freedlc (re-installing `FreeDLC[gui]` does
that; see the README's Install section). Check with `pip show napari-deeplabcut`:
the location should be your napari-freedlc checkout. Re-run
`pip install -e ./napari-freedlc`.
