# Caliper Stable Diffusion

This demo runs one 50-step Stable Diffusion 1.5 generation and records 51 U-Net evaluations.
It streams 18 U-Net activation slabs, clean-image `x0` previews, and DAAM attribution maps into Caliper App.
The repository also provides three Caliper App instruments, a LoRA fine-tune script, an unattended demo command, and a local web viewer.

## Requirements

The producer requires Python 3.12.
Live capture, offline capture, and LoRA training use CUDA when PyTorch detects it.
If CUDA is unavailable, the producer checks for MPS.
If neither GPU is available, capture stops before the model download and LoRA training uses the CPU.

CUDA support applies to the producer only.
The native derive shaders for Model 3D and Word Attribution still require Metal on the producer.
The full demo requires an Apple Silicon Mac with Metal support.
Caliper App and Caliper Py require commit `b8f42403b` or newer for complete capture history and exact scheduled forks.
Demo Manager creates an isolated virtual environment for Python 3.12 automatically.

The first capture downloads about `2.7 GB` for `stable-diffusion-v1-5/stable-diffusion-v1-5` fp16 safetensors at revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.
Plan for about `4.5 GB` of total disk space for the virtual environment, cached weights, and capture outputs.
The download needs no Hugging Face account or token.

The demo code uses the `Apache-2.0` license in `LICENSE`.
The Stable Diffusion 1.5 weights use the [CreativeML OpenRAIL-M](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/LICENSE) license.
You accept the model license when you install the demo through Demo Manager.
Standalone checkouts require license acceptance before the first download.

## Demo Manager Installation

Caliper Demo Manager installs, updates, and removes this demo in a dedicated folder under Application Support.

### CLI Commands

Run these commands from a terminal to manage the demo:

```sh
caliper demo install stable-diffusion
caliper demo install stable-diffusion --accept-license
caliper demo list
caliper demo update stable-diffusion
caliper demo remove stable-diffusion
```

The `install` command clones the repository and sets up the virtual environment.
Pass `--accept-license` to accept `CreativeML OpenRAIL-M` without an interactive prompt.
The `list` command shows the install status and disk usage.
The `update` command moves the demo to the commit that the installed Caliper version pins.
The `remove` command deletes the repository, the virtual environment, and the `2.7 GB` cached weights.

### App Settings

Open **Settings** (`Cmd+,`) in Caliper App and select **Demos**.
Select **Install** and then **Accept & Install** beside **Stable Diffusion** to install the demo.
Use **Update** or **Remove** in the same row to update or delete the installation.

### Installer Script

Pass `--demos` to the packaged Caliper installer to install this demo alongside Caliper:

```sh
./install.sh --demos stable-diffusion --accept-license
```

### First-Run Model Download

Demo Manager stores all files for this demo in `~/Library/Application Support/Caliper/demos/stable-diffusion/`.
That directory contains `repo/`, `venv/`, `models/hf/`, `env.sh`, and `demo.json`.

The `caliper demo install` command installs only the repository and Python dependencies.
On the first run, `caliper-diffusion` checks for a GPU, reads license acceptance from `demo.json`, and downloads the `2.7 GB` fp16 weights into `models/hf/`.
Direct calls to `venv/bin/caliper-diffusion` also detect `demo.json` and cache weights inside `models/hf/`.
As a result, `caliper demo remove stable-diffusion` reclaims all downloaded weights.

## Caliper App Views

Open Caliper App, then open **Stable Diffusion** under **Projects** on Home.
If the row shows **Update required**, click **Update** before launch.
Caliper opens the demo workspace and **Model 3D**, then shows the run review card.
Approve the capture to collect all 51 evaluations, including DAAM maps.
The first run uses the license receipt and downloads any missing model files into the demo cache.

Open **Word Attribution** from **Instruments** during or after the capture to inspect its retained steps.
Model 3D and Word Attribution share one capture in that workspace session.
Both views retain draw resources for every evaluation, including step 1.
The step cursor selects the corresponding image and GPU resources after the capture ends.
You can reopen Word Attribution after Fine-Tune and return to the same capture.
Retained runs share the app history budget.
Caliper removes the oldest inactive run when that budget is full.
Open **Fine-Tune** to review a 200-step LoRA run with samples every 50 steps.
The card includes a fork at step 100 with a learning rate of `1e-3`.
After approval, Caliper starts the parent and its scheduled fork.
The parent retains checkpoint 100 before the optimizer update, and Caliper waits for that exact checkpoint.

The terminal commands below remain available for scripted sessions and exports.

The repository ships three Caliper App instruments under `instruments/` and five custom pieces under `pieces/`.
Each instrument opens one full-panel view in Caliper App.
The `U-Net` view (`Model 3D`) renders all 18 activation slabs, 12 skip arcs, the `x0` preview, and a pinned slab card.
The `Word Attribution` view renders seven DAAM word layers over the `x0` image with continuous word focus.
The `Fine-Tune` view compares parent and fork samples side by side with Frobenius LoRA norms and a smoothed loss trace.

| View | Blueprint | Pieces | Purpose |
|---|---|---|---|
| `U-Net` (`unet`) | `instruments/unet/unet.blueprint.toml` | `unet_slabs@1`, `unet_stage@1` | 18 Viridis activation slabs across 51 evaluations |
| `Word Attribution` (`word_attribution`) | `instruments/word_attribution/word_attribution.blueprint.toml` | `word_attribution_layers@1`, `word_attribution_stage@1` | 3-D DAAM word stack over the 512-pixel image |
| `Fine-Tune` (`finetune`) | `instruments/finetune/finetune.blueprint.toml` | `finetune_stage@1` | Paired parent and fork samples, LoRA norms, and loss |

## Live Inference Stream

Pass `--live` and `--with-daam` to `caliper-diffusion` to stream each U-Net evaluation to Caliper App as inference runs.
The producer publishes 18 activation slabs, `slabs_packed`, `slab_stats`, `x0`, `x0_full`, `eval_meta`, and cumulative DAAM maps after every evaluation.
Pass `--wait-viewer` to hold evaluation 1 until Caliper App connects.
Pass `--hold-seconds` to keep the stream open after evaluation 51.

```sh
source "$HOME/Library/Application Support/Caliper/demos/stable-diffusion/env.sh"
caliper-diffusion --live --with-daam --wait-viewer 30 --hold-seconds 60 \
  --output "$HOME/caliper-sd-live"
```

The live process prints its stream URL to standard output.
Open any view against that URL with `python -m caliper_diffusion.app`:

```sh
python -m caliper_diffusion.app \
  --caliper-bin /Applications/Caliper.app/Contents/MacOS/caliper \
  --workspace "$HOME/caliper-sd-ws" \
  --data-dir "$HOME/caliper-sd-data" \
  --url "http://127.0.0.1:<port>/?token=<token>" \
  --view unet --check --out "$HOME/unet.png"
```

Pass `--view word_attribution` or `--view finetune` to load the other views with the same launcher.
The launcher validates all five pieces with `piece.check`, installs them into the workspace, and loads the selected blueprint.

## Hosted LoRA Fine-Tune

The script `src/caliper_diffusion/finetune.py` trains a rank-4 LoRA adapter on 24 reef photos from NOAA inside Caliper App.
The script downloads the photos automatically, then verifies each original file before use.
Pass `--noaa-dir DIR` or `--data DIR` to use local photos offline.
Caliper App runs the script as a managed run (`finetune-1`) and streams `loss`, `lr`, `grad_norm`, `sample`, `sample_128`, `photo`, and `lora_norms`.

Caliper App forks a second run (`finetune-2`) from `finetune-1` through `run.fork` with an adapter-only checkpoint.
The checkpoint saves only the LoRA weights and AdamW state, thus each file stays under 10 MB.
Use `python -m caliper_diffusion.hosted_finetune` to start `finetune-1` and fork `finetune-2` through Caliper API or `caliper-mcp`:

```sh
python -m caliper_diffusion.hosted_finetune \
  --api-file "$HOME/caliper-sd-data/api.json" \
  --steps 200 --fork-step 100 --fork-lr 1e-3 --sample-every 50
```

You can also run the standalone shell script to record parent and fork folders outside Caliper App:

```sh
"$HOME/Library/Application Support/Caliper/demos/stable-diffusion/repo/finetune/run.sh" \
  "$HOME/caliper-sd-finetune" 200 100 1e-3 50
```

The shell script finds the Demo Manager Python automatically and writes parent and fork outputs into the target folder.
It downloads the photos automatically and reuses them for the fork.
Append `--noaa-dir DIR` to use local photos instead.

## Unattended Demo Script

The `caliper-diffusion-demo` command runs the entire three-view demo in one hidden Caliper session without manual input.
It streams 51 real U-Net evaluations live across `U-Net` and `Word Attribution`, then runs or replays a forked LoRA run in `Fine-Tune`.
The script verifies every view with `blueprint.check` and writes nine PNG screenshots, a real-speed `demo-live.mp4` video, and `demo-summary.json`.

After installation and the environment script, run the entire demo with one command:

```sh
caliper demo install stable-diffusion --accept-license
source "$HOME/Library/Application Support/Caliper/demos/stable-diffusion/env.sh"
caliper-diffusion-demo --output-dir "$HOME/caliper-sd-demo"
```

The command downloads the 24 NOAA reef photos automatically before it starts the live demo.
Pass `--finetune-replay-dir` to replay recorded `finetune-1` and `finetune-2` folders instead of a new GPU fine-tune.
Pass `--synthetic` to test all three views offline without model weights or Metal.
Pass `--accept-license` on standalone checkouts before the first download.
Pass `--caliper-bin` when the `caliper` executable is not on `PATH`.

### NOAA Photo Cache

The 24 original JPEG files total **133,346,987 bytes**, about **133.35 MB** (127.17 MiB), at the time of verification.
The manifest is `finetune/noaa-photos.json`.
The downloader gets each original URL, SHA-1, and size from the [Wikimedia Commons API](https://www.mediawiki.org/wiki/API:Imageinfo).
It downloads one file at a time, pauses between files, and retries errors up to three attempts with longer delays.
Each accepted file must match the reported SHA-1 and size.

The unattended demo stores photos in `<output-dir>/.demo-work/data/noaa-photos/`.
With `--work-dir`, the cache is `<work-dir>/data/noaa-photos/`.
The hosted launcher uses `noaa-photos/` beside its `api.json` file.
The standalone training and export scripts use `$CALIPER_DATA_DIR/noaa-photos/` when that environment variable is set.
Otherwise, they use `~/Library/Caches/caliper-stable-diffusion/noaa-photos/`.

Each rerun verifies cached files against saved metadata and skips their downloads.
A complete cache needs no network connection for the photos.
The downloader prints one line per photo and the total size, and writes each credit and license to `CREDITS.txt` beside the photos.
It replaces incomplete or corrupt files only after a successful download and verification.

Pass `--noaa-dir DIR` to the demo, training script, hosted launcher, shell script, or `python -m caliper_diffusion.export_finetune` for local photos.
The training script and hosted launcher also retain `--data DIR`.
`CALIPER_SD_NOAA_DIR` supplies the same override when no photo directory is specified.
An incomplete cache needs network access or an explicit local directory.
Synthetic and recorded replay demos need no photo download.

## Offline Capture and Web Export

Load `env.sh` and pass a new folder to `--output` for an offline capture and web export:

```sh
source "$HOME/Library/Application Support/Caliper/demos/stable-diffusion/env.sh"
caliper-diffusion --output "$HOME/caliper-sd-capture"
```

You can also run `"$HOME/Library/Application Support/Caliper/demos/stable-diffusion/venv/bin/caliper-diffusion"` directly without `env.sh`.
For standalone checkouts without `demo.json`, pass `--accept-license` before the first download.
The command refuses an output folder that already contains capture files.

The command checks for a CUDA or MPS GPU before any model download.
It then logs 51 U-Net evaluations for prompt `a coral reef, underwater photograph, soft light` with seed 42 and guidance 7.5.
The shipped PNDM scheduler executes 51 evaluations for 50 inference steps because its startup correction repeats timestep 961.
After inference completes, the command writes `recording.calrec`, `final.png`, `proof.png`, `capture.npz`, `run.json`, `REPORT.md`, and `export/`.

Open `$HOME/caliper-sd-capture/recording.calrec` in Caliper App to replay all 18 activation slabs across evaluations.
To inspect the web preview locally, serve the demo repository folder with Python and open `/viewer/`:

```sh
python3 -m http.server --directory "$HOME/Library/Application Support/Caliper/demos/stable-diffusion/repo" 8000
```

The repository ships a pre-recorded `export/` bundle that `viewer/` loads directly at `http://127.0.0.1:8000/viewer/`.
Copy `viewer/` beside a new `export/` folder to preview a fresh capture in a browser.

Run DAAM attribution into a new folder with this command:

```sh
python -m caliper_diffusion.attribution --output "$HOME/caliper-sd-attribution"
```

## Output Files

Each offline capture writes these files into the output folder:

| File | Contents |
|---|---|
| `recording.calrec` | Original Caliper stream frames for all 18 slab maps |
| `final.png` | Final 512-pixel RGB image after the safety checker |
| `proof.png` | Steps 1, 10, 25, and 50 beside six Viridis slab heatmaps |
| `capture.npz` | Float32 maps, channel stats, all 77 attention tokens, `x0` latents, and RGB frames |
| `run.json` | Model revision, parameters, package versions, and evaluation metadata |
| `REPORT.md` | Capture summary, actual file sizes, and proof sheet reference |
| `export/scene.json` | Slabs, skip slots, token labels, scalar ranges, timesteps, and atlas layout |
| `export/slab-*.png` | 18 grayscale activation atlases |
| `export/attention-*.png` | Five grayscale cross-attention atlases |
| `export/x0.png` | RGB atlas of clean-image `x0` previews |
| `export/channel-stats.npz` | 54 float32 arrays with evaluation and channel axes |

## Development

The capture hooks record 18 U-Net slabs from the conditional half of the classifier-free guidance batch.
Each spatial map stores the float32 L2 norm across channels.
Float32 channel statistics store spatial mean, population standard deviation (`correction=0`), and signed maximum.
Each `x0` preview uses the guided epsilon before the PNDM multistep update.
The VAE decodes each preview at 512 pixels in float32, then Lanczos resizes it to 128 pixels.
Cross-attention hooks follow the [Prompt-to-Prompt reference](https://github.com/google/prompt-to-prompt/blob/main/prompt-to-prompt_stable.ipynb) on the five 16 by 16 modules in `down2` and `up1`.

Each cross-attention map averages post-softmax probabilities across the eight conditional heads.
The `capture.npz` archive keeps all 77 token positions, while the exported atlases keep only prompt and special tokens.
Every slab or attention module uses one fixed scalar range across the run.
Decode a scalar with `min + pixel / 255 * (max - min)`.
The maximum quantization error is half one code interval.
Read scalar atlases as linear textures with nearest filters, no mipmaps, and top-origin PNG rows.

Rebuild web bundles offline from saved archives with these commands:

```sh
caliper-diffusion --export-only export-rebuilt
python -m caliper_diffusion.attribution --export-web attribution-web
```

PyPI hosts an unrelated `caliper` 0.0.23 package, thus standalone checkouts must install Caliper from a bundled or local wheel first.
Create a Python 3.12 environment with `uv`, install `caliper[torch]` from your wheel, and install this package in editable mode:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "/path/to/caliper-*.whl[torch]"
uv pip install --python .venv/bin/python -e ".[test]"
```

Run the offline test suite with local scratch folders:

```sh
mkdir -p scratch/tmp scratch/matplotlib
TMPDIR="$PWD/scratch/tmp" MPLCONFIGDIR="$PWD/scratch/matplotlib" \
  .venv/bin/python -m pytest --basetemp="$PWD/scratch/pytest"
rm -rf scratch
```

Set `CALIPER_BIN` to include the hidden view tests and synthetic demo test.
See `REPORT.md` for reference run timings, output sizes, and verification details.
