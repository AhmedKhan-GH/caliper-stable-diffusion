# Caliper Stable Diffusion

This demo runs one 50-step Stable Diffusion 1.5 generation on Apple Silicon and records 51 U-Net evaluations.
It captures 18 U-Net activation slabs, clean-image `x0` previews, and cross-attention maps for Caliper App and a local web viewer.
The repository also provides DAAM word attribution and a forked LoRA fine-tune script.

## Requirements

The demo needs an Apple Silicon Mac with Metal (`mps`) support, Caliper 0.6.0 or newer, and Python 3.12.
Demo Manager creates an isolated virtual environment for Python 3.12 automatically.

The first capture downloads about `2.7 GB` for `stable-diffusion-v1-5/stable-diffusion-v1-5` fp16 safetensors at revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.
Plan for about `4.5 GB` of total disk space for the virtual environment, cached weights, and capture outputs.
The download needs no Hugging Face account or token.

The demo code uses the `Apache-2.0` license in `LICENSE`.
The Stable Diffusion 1.5 weights use the [CreativeML OpenRAIL-M](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/LICENSE) license.
You accept the model license when you install the demo through Demo Manager.
Standalone checkouts require license acceptance before the first-run download.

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
The `update` command moves the demo to the commit that your installed Caliper version pins.
The `remove` command deletes the repository, the virtual environment, and the cached `2.7 GB` model weights.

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

The `caliper demo install` step installs only the repository and Python dependencies.
On the first run, `caliper-diffusion` checks Metal, reads license acceptance from `demo.json`, and downloads the `2.7 GB` fp16 weights into `models/hf/`.
Direct calls to `venv/bin/caliper-diffusion` also detect `demo.json` and cache weights inside `models/hf/`.
As a result, `caliper demo remove stable-diffusion` reclaims all downloaded weights.

## Demo Execution

Load `env.sh` and pass a new folder to `--output`:

```sh
source "$HOME/Library/Application Support/Caliper/demos/stable-diffusion/env.sh"
caliper-diffusion --output "$HOME/caliper-sd-capture"
```

You can also invoke `"$HOME/Library/Application Support/Caliper/demos/stable-diffusion/venv/bin/caliper-diffusion"` directly without `env.sh`.
For standalone checkouts without `demo.json`, pass `--accept-license` for non-interactive runs before the model is in the cache.
The command refuses an output folder that already contains capture files.

The command checks Metal before any model download.
It then logs 51 U-Net evaluations for prompt `a coral reef, underwater photograph, soft light` with seed 42 and guidance 7.5.
The shipped PNDM scheduler executes 51 evaluations for 50 inference steps because its startup correction repeats timestep 961.
After inference completes, the command writes `recording.calrec`, `final.png`, `proof.png`, `capture.npz`, `run.json`, `REPORT.md`, and `export/`.

Open `$HOME/caliper-sd-capture/recording.calrec` in Caliper App to replay all 18 activation slabs across evaluations.
To inspect the web preview locally, serve the demo repository folder with Python and open `/viewer/`:

```sh
python3 -m http.server --directory "$HOME/Library/Application Support/Caliper/demos/stable-diffusion/repo" 8000
```

The repository ships a pre-recorded `export/` bundle that `viewer/` loads directly at `http://127.0.0.1:8000/viewer/`.
Copy `viewer/` beside a new capture's `export/` folder if you want to preview that capture in the browser.

Run DAAM word attribution into a new folder with this command:

```sh
python -m caliper_diffusion.attribution --output "$HOME/caliper-sd-attribution"
```

Run the forked LoRA fine-tune script after you place the 24 NOAA photos from `finetune/noaa-photos.json` in `finetune/data/noaa`:

```sh
"$HOME/Library/Application Support/Caliper/demos/stable-diffusion/repo/finetune/run.sh" \
  "$HOME/caliper-sd-finetune" 200 100 1e-3 50
```

The script finds the Demo Manager Python automatically and writes parent and fork runs into the target folder.

## Output Files

Each capture writes these files into the output folder:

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

See `REPORT.md` for reference run timings, output sizes, and verification details.
