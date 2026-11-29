# Diffusion Capture Report

The capture completed on MPS with the fp16 Stable Diffusion 1.5 checkpoint.
The prompt was `a coral reef, underwater photograph, soft light`. The seed was 42.
The pipeline used its shipped PNDM scheduler and default guidance of 7.5.
The 50 inference steps required 51 U-Net evaluations, including the PNDM startup correction.

## Recorded Data

Each evaluation contains all 18 slabs, with a conditional spatial map and per-channel mean, population standard deviation, and signed maximum.
The spatial map is the L2 norm across channels in float32. Slab names, resolutions, channels, 16 attention transformers, and 12 skips match the site.
Caliper received 918 float32 maps through `caliper.show` and consecutive `caliper.step` calls.
The adapter checked every received value and step label before it closed `recording.calrec`.

Each evaluation also contains a guided x0 estimate before the PNDM update.
The VAE decoded each estimate at 512 pixels in float32. Lanczos reduction produced the 128-pixel frames.
This estimate uses the current guided epsilon, before PNDM combines its history.
The final image used the pipeline safety checker.

Cross-attention observations cover the five 16 by 16 modules. Each map averages the eight conditional attention heads after softmax.
The raw archive preserves all 77 token positions. The site atlases contain prompt and special tokens.
The raw `attention_mean` also averages the five modules and all evaluations, as the reference display aggregation does.

## File Sizes

The site bundle totals 9,348,223 bytes. The budget is approximately 15 MB, with a 15,000,000-byte export limit.
Scalar PNGs contain 8-bit grayscale values. The scene records a fixed range per slab or attention module across the run.
The page applies Viridis through a lookup table, and it can switch to grayscale.

| File | Bytes |
|---|---:|
| `final.png` | 579,781 |
| `proof.png` | 450,214 |
| `recording.calrec` | 6,616,270 |
| `capture.npz` | 31,499,252 |
| `run.json` | 19,978 |
| `export/attention-0783d06d24e9.png` | 52,377 |
| `export/attention-1f09d0a3366a.png` | 29,090 |
| `export/attention-6b805b087529.png` | 45,600 |
| `export/attention-9afba86bb077.png` | 38,754 |
| `export/attention-a7772966e5d9.png` | 34,618 |
| `export/channel-stats.npz` | 6,547,813 |
| `export/scene.json` | 43,337 |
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

![Activation Proof Sheet](proof.png)

## Caliper Python Gaps

Caliper has no public Python file writer for `.calrec`. The adapter saves its existing binary stream frames without changes.
The tensor calls use the public API. The stream handshake and validation use the private `caliper._wire` codec.
The package uses the documented Python network sender and needs no native viewer or visible window.

The replay holds slab maps. Channel statistics, x0 images, attention maps, token labels, and model metadata remain in the companion export.
Caliper has generic views, but this phase does not define a combined diffusion replay with those associations.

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
