# Caliper Diffusion

This project captures Stable Diffusion 1.5 activations for the Caliper site and a later Caliper Web replay.
The model is `stable-diffusion-v1-5/stable-diffusion-v1-5` with its fp16 variant.
Its license is [CreativeML OpenRAIL-M](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/LICENSE).
The checkpoint revision is `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.

The capture uses the public model without a login. It preserves the shipped PNDM scheduler and default classifier-free guidance of 7.5.
The prompt is `a coral reef, underwater photograph, soft light`. The seed is 42, and the requested step count is 50.

## Installation

Use Python 3.12, uv, and an Apple silicon Mac with accessible Metal hardware.
The Caliper source must be at `../../.worktrees/caliper/main`, relative to this project.
The project installs Caliper from that local checkout. It does not change the checkout.

```sh
mkdir -p scratch/tmp
TMPDIR="$PWD/scratch/tmp" uv sync
```

Caliper uses its documented Python network sender. The package build omits native modules through the official `wheel.cmake=false` setting.
This capture needs no native viewer and opens no windows.
PyPI has an unrelated `caliper` package. The local source and version floor prevent its use.

## Capture

Run the command in this project folder:

```sh
mkdir -p scratch/tmp logs
"$HOME/.worktrees/caliper/scratch/agy-tl/heavy.sh" \
  "GPU diffusion capture" "$PWD/logs/capture.log" \
  env TMPDIR="$PWD/scratch/tmp" \
  .venv/bin/caliper-diffusion
```

The command checks MPS before any model download. All model files and caches stay in the ignored `.cache` folder.
The default scheduler makes 51 U-Net evaluations for 50 inference steps because its startup correction repeats timestep 961.
The export retains all evaluations and labels the correction. It does not change the scheduler to force 50 calls.

The capture refuses existing output files. Each run needs a folder without prior capture outputs.
After a successful run, the command writes `REPORT.md` with actual file sizes and the proof sheet.
Remove `scratch/` after the run and checks. The `.cache` folder preserves the model for later runs.

## Data Files

The hook for each block captures its last activation before its sampler. Separate hooks capture sampler outputs.
The latent slab uses an identity module at the U-Net input. Every map uses the conditional half of the guidance batch.
The reductions use float32 arithmetic. Channel statistics use spatial mean, population standard deviation, and signed maximum.

The x0 estimate uses the current guided epsilon and the current noisy latent before the PNDM update.
The VAE decodes at 512 pixels in float32. Lanczos reduction produces 128-pixel frames.
This estimate precedes the combination of noise predictions in the PNDM history.

Cross-attention maps contain post-softmax probabilities, averaged across the eight conditional heads.
The five 16 by 16 modules belong to `down2` and `up1`.
The raw archive preserves all 77 text positions. The site atlases preserve prompt and special positions without another normalization.
The raw `attention_mean` averages modules and evaluations, as the [Prompt-to-Prompt reference](https://github.com/google/prompt-to-prompt/blob/main/prompt-to-prompt_stable.ipynb) does.

| File | Contents |
|---|---|
| `export/scene.json` | Slabs, skip slots, token labels, ranges, timesteps, and atlas layout |
| `export/slab-*.png` | 18 grayscale activation atlases |
| `export/attention-*.png` | Five grayscale attention atlases |
| `export/x0.png` | RGB atlas of the clean predictions |
| `export/channel-stats.npz` | 54 float32 arrays with evaluation and channel axes |
| `recording.calrec` | Original Caliper stream frames for all slab maps |
| `capture.npz` | Float32 maps, statistics, all attention tokens, x0 latents, and RGB frames |
| `run.json` | Model revision, parameters, package versions, and evaluation metadata |
| `final.png` | Final 512-pixel image after the pipeline safety checker |
| `proof.png` | Steps 1, 10, 25, and 50, beside six slab heatmaps |

The export uses one scalar range per slab or attention module across the run.
Decode a scalar with `min + pixel / 255 * (max - min)`. The maximum quantization error is half one code interval.
Use linear texture data, nearest filters, and no mipmaps. PNG rows start at the top, thus the page must use matching UV coordinates.
The proof sheet uses Viridis. The scalar PNGs preserve a choice of colormap on the page.

`viewer/` contains a local preview with an evaluation slider, token selection, and a Viridis or grayscale choice.
Serve the project folder through a local HTTP server, then load `/viewer/` after the capture.
The preview uses no remote assets. The external site remains unchanged.

## Caliper Integration

The adapter feeds real float32 observations to `caliper.show` and `caliper.step` after inference.
It sets each view to the full-run scalar range and saves the received stream frames without changes.
It waits for every snapshot and verifies the values and step labels.
Caliper has no public Python `.calrec` writer, thus the adapter uses its private wire codec for handshake and validation.
The replay contains slab maps. The companion export holds the statistics, image sequence, and token associations.

## Validation

```sh
mkdir -p scratch/tmp scratch/matplotlib
TMPDIR="$PWD/scratch/tmp" MPLCONFIGDIR="$PWD/scratch/matplotlib" \
  .venv/bin/python -m pytest --basetemp=scratch/pytest
```

See `REPORT.md` for the actual run status, validation results, output sizes, and product gaps.
