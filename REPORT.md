# Diffusion Capture Report

The capture completed on MPS with the fp16 Stable Diffusion 1.5 checkpoint.
The prompt was `a coral reef, underwater photograph, soft light`. The seed was 42.
The pipeline used its shipped PNDM scheduler and default guidance of 7.5.
The 50 inference steps required 51 U-Net evaluations, including the PNDM startup correction.
The capture log records 108.923 seconds and exit code 0. A subsequent CPU audit checked the real outputs against `capture.npz`.

## Recorded Data

Each evaluation contains all 18 slabs, with a conditional spatial map and per-channel mean, population standard deviation, and signed maximum.
The spatial map is the L2 norm across channels in float32. Slab names, resolutions, channels, 16 attention transformers, and 12 skips match the site.
Caliper received 918 float32 maps through `caliper.show` and consecutive `caliper.step` calls.
The adapter checked every received value and step label before it closed `recording.calrec`.
The recorded frame headers identify the format as Caliper Wire Protocol 3.1 frames.

Each evaluation also contains a guided x0 estimate before the PNDM update.
The VAE decoded each estimate at 512 pixels in float32. Lanczos reduction produced the 128-pixel frames.
This estimate uses the current guided epsilon, before PNDM combines its history.
The final image used the pipeline safety checker.

Cross-attention observations cover the five 16 by 16 modules. Each map averages the eight conditional attention heads after softmax.
The raw archive preserves all 77 token positions. The site atlases contain prompt and special tokens.
The raw `attention_mean` also averages the five modules and all evaluations, as the reference display aggregation does.

## CPU Verification

The audit checked all 18 slab names, their order, resolutions, channels, attention flags, and 12 skip connections against the site definitions.
The scene metadata matches `run.json`. The exported timesteps match the shipped PNDM configuration for 50 inference steps.
All 51 evaluation labels are consecutive. The second evaluation is the startup correction, and the proof selects evaluations 2, 11, 26, and 51.

Every scalar atlas code matches the raw data after the specified quantization.
The check covers 918 slab tiles and 2,805 attention tiles, with 2,245,632 scalar samples in total.
Each range equals the minimum and maximum over all evaluations and the exported spatial or token positions.
Reconstruction errors stay within half one 8-bit code interval, with floating-point tolerance at the boundary.
The atlases use grayscale PNG data without color profiles. Their tile orientation, dimensions, order, and counts match the scene metadata.

All 51 x0 tiles match the raw RGB frames exactly. All 54 channel-statistic arrays match the raw archive exactly.
The archive contains finite x0 latents with shape `(51, 4, 64, 64)` and RGB frames with shape `(51, 128, 128, 3)`.
All 28 image tiles in the proof match the selected raw frames and Viridis maps after the specified resize.
The final image is 512 by 512 pixels, and the recorded safety result is false.

The recording contains 921 valid frames: one welcome frame, two view catalogs, and 918 tensor snapshots.
All 1,527,552 float32 map values match the raw archive exactly. Every view contains evaluations 1 through 51 and the correct fixed range.
An independent energy check compares the spatial mean of the squared L2 norm with the channel sum of variance plus squared mean.
This identity holds for all 918 slab and evaluation pairs, with a maximum relative difference of `9.943e-8`.

All five attention arrays have shape `(51, 77, 16, 16)` and finite probabilities between zero and one.
Token sums differ from one by at most `0.00018058`, consistent with fp16 probability rounding.
The exported 11 positions match the prompt and special-token labels. The export preserves their probabilities without another normalization.
The saved `attention_mean` equals the float32 average over all five modules and 51 evaluations exactly.

## Corrected Defect

The recording summary incorrectly labeled the file as Caliper Wire Protocol 3.2.
All 921 frame headers identify version 3.1. The timeline stamps remain valid under the sender's negotiated extension.
The inspector now reads the version from each header and lists all observed versions.
Tests cover version 3.1, version 3.2, mixed versions, and the real Python sender.

The corrected summary appears in `run.json` and `export/scene.json`.
The CPU export regenerated all atlases and the proof from `capture.npz`, with the corrected metadata.
SHA-256 comparisons confirm that every PNG and the channel-statistics archive remain byte-identical to the original outputs.
The raw archive, final image, and Caliper recording also remain byte-identical. No pixel defect required a change.

## Down2 Corner Outlier

The bright cell is a real outlier in the recorded activation map. It is not an artifact of atlas layout, quantization, or Viridis.
The raw map and Caliper snapshot contain the same value at zero-based row 0, column 15.
That cell is the frame maximum in 31 of 51 evaluations.

| Inference Step | Evaluation | Corner L2 Norm | Frame Median |
|---|---:|---:|---:|
| 1, Initial Estimate | 1 | 279.597778 | 33.963089 |
| 1, Startup Correction | 2 | 262.307953 | 34.437630 |
| 10 | 11 | 230.443207 | 34.506683 |
| 25 | 26 | 117.168968 | 39.108017 |
| 50 | 51 | 51.328968 | 45.324516 |

In the first proof column, the corner is 7.62 times the frame median and 4.45 times the next largest cell.
The full-run range is `22.190521` to `279.597778`. Under this fixed linear range, that corner receives code 238 and the median receives code 12.
This explains the bright corner beside the dark field. The export preserves the outlier and does not clip it or change the range per frame.
At step 50, the maximum moves to row 4, column 0, with value `64.990509`.

The saved observations establish that the outlier precedes export. They do not establish which channel or model operation causes it.
Full channel activations were not retained, and this audit did not repeat inference.

## File Sizes

The site bundle totals 9,348,275 bytes. The budget is approximately 15 MB, with a 15,000,000-byte export limit.
Scalar PNGs contain 8-bit grayscale values. The scene records a fixed range per slab or attention module across the run.
The page applies Viridis through a lookup table, and it can switch to grayscale.

| File | Bytes |
|---|---:|
| `final.png` | 579,781 |
| `proof.png` | 450,214 |
| `recording.calrec` | 6,616,270 |
| `capture.npz` | 31,499,252 |
| `run.json` | 20,024 |
| `export/attention-0783d06d24e9.png` | 52,377 |
| `export/attention-1f09d0a3366a.png` | 29,090 |
| `export/attention-6b805b087529.png` | 45,600 |
| `export/attention-9afba86bb077.png` | 38,754 |
| `export/attention-a7772966e5d9.png` | 34,618 |
| `export/channel-stats.npz` | 6,547,813 |
| `export/scene.json` | 43,389 |
| `export/slab-conv_in.png` | 162,964 |
| `export/slab-down0.png` | 165,129 |
| `export/slab-down1.png` | 16,785 |
| `export/slab-down2.png` | 7,341 |
| `export/slab-down3.png` | 3,071 |
| `export/slab-ds0.png` | 40,336 |
| `export/slab-ds1.png` | 10,408 |
| `export/slab-ds2.png` | 3,115 |
| `export/slab-latent.png` | 189,745 |
| `export/slab-mid.png` | 3,130 |
| `export/slab-out.png` | 173,747 |
| `export/slab-up0.png` | 2,807 |
| `export/slab-up1.png` | 7,762 |
| `export/slab-up2.png` | 30,377 |
| `export/slab-up3.png` | 148,439 |
| `export/slab-us0.png` | 9,818 |
| `export/slab-us1.png` | 20,888 |
| `export/slab-us2.png` | 76,055 |
| `export/x0.png` | 1,484,717 |

## Proof Sheet

The sheet shows inference steps 1, 10, 25, and 50. Their evaluations are 2, 11, 26, and 51.
Step 1 uses the startup correction. Each slab uses the same color range across all four columns.
A visual check confirmed that the x0 panels progress from soft underwater forms to detailed coral structures.

![Activation Proof Sheet](proof.png)

## Caliper Python Gaps

Caliper has no public Python file writer for `.calrec`. The adapter saves its existing binary stream frames without changes.
The tensor calls use the public API. The stream handshake and validation use the private `caliper._wire` codec.
The package uses the documented Python network sender and needs no native viewer or visible window.

The replay holds slab maps. Channel statistics, x0 images, attention maps, token labels, and model metadata remain in the companion export.
Caliper has generic views, but this phase does not define a combined diffusion replay with those associations.

## Viewer Checks and Open Items

The viewer uses evaluation indices for slab and x0 tiles, and `evaluation_index * token_count + token_index` for attention tiles.
Static review confirmed the source paths, 51-frame slider range, five layers, 11 token labels, and startup-correction label.
The page's 256-entry Viridis table matches the proof colormap exactly. Numeric checks verified every tile that the viewer reads.
Both JavaScript modules passed syntax checks, and all 17 Python tests passed.

Headless Chromium could not start because the sandbox denied its Mach port registration.
Thus live slider events, token selection, grayscale selection, and browser canvas output remain unverified.
The attempted browser process exited, and its local server closed. No visible windows were opened.

Caliper's Python codec decoded every recording frame. The Caliper Web replay parser and browser replay did not run in this audit.
The local Web checkout has no built parser, and the supplied Node tools lack its bundler.
These browser checks remain open. The data and CPU export checks passed.

The archive supports export checks but does not contain full channel activations or the original guided epsilon tensors.
Thus this audit cannot independently recompute per-channel maxima or each original x0 estimate.
The saved arrays are internally consistent, and the capture code supplies their provenance.
No GPU work or model download occurred during the audit. No commit was attempted.

## Run Command

Run from the project folder:

```sh
mkdir -p scratch/tmp logs
"$HOME/.worktrees/caliper/scratch/agy-tl/heavy.sh" \
  "GPU diffusion capture" "$PWD/logs/capture.log" \
  env TMPDIR="$PWD/scratch/tmp" \
  .venv/bin/caliper-diffusion
```

## References

The checkpoint and license are in the [model repository](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14).
The attention procedure follows the [Prompt-to-Prompt reference](https://github.com/google/prompt-to-prompt/blob/main/prompt-to-prompt_stable.ipynb).
The capture preserves the shipped scheduler. The reference notebook uses a different sampling schedule, thus image equality is not expected.
