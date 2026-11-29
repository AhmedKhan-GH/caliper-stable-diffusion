"""Report for a completed capture."""

from pathlib import Path

RUN_COMMAND = '''mkdir -p scratch/tmp logs
"$HOME/.worktrees/caliper/scratch/agy-tl/heavy.sh" \\
  "GPU diffusion capture" "$PWD/logs/capture.log" \\
  env TMPDIR="$PWD/scratch/tmp" \\
  .venv/bin/caliper-diffusion'''


def write_report(root: Path, metadata: dict, bundle: dict):
    """Save actual output sizes after all required artifacts pass validation."""
    files = ["final.png", "proof.png", "recording.calrec", "capture.npz", "run.json"]
    rows = [f"| `{name}` | {(root / name).stat().st_size:,} |" for name in files]
    rows.extend(f"| `export/{name}` | {size:,} |" for name, size in bundle["files"].items())
    count = len(metadata["steps"])
    text = f'''# Diffusion Capture Report

The capture completed on MPS with the fp16 Stable Diffusion 1.5 checkpoint.
The prompt was `{metadata['prompt']}`. The seed was {metadata['seed']}.
The pipeline used its shipped PNDM scheduler and default guidance of 7.5.
The 50 inference steps required {count} U-Net evaluations, including the PNDM startup correction.

## Recorded Data

Each evaluation contains all 18 slabs, with a conditional spatial map and per-channel mean, population standard deviation, and signed maximum.
The spatial map is the L2 norm across channels in float32. Slab names, resolutions, channels, 16 attention transformers, and 12 skips match the site.
Caliper received {18 * count} float32 maps through `caliper.show` and consecutive `caliper.step` calls.
The adapter checked every received value and step label before it closed `recording.calrec`.
The recorded frame headers identify the format as {metadata['caliper']['format']}.

Each evaluation also contains a guided x0 estimate before the PNDM update.
The VAE decoded each estimate at 512 pixels in float32. Lanczos reduction produced the 128-pixel frames.
This estimate uses the current guided epsilon, before PNDM combines its history.
The final image used the pipeline safety checker.

Cross-attention observations cover the five 16 by 16 modules. Each map averages the eight conditional attention heads after softmax.
The raw archive preserves all 77 token positions. The site atlases contain prompt and special tokens.
The raw `attention_mean` also averages the five modules and all evaluations, as the reference display aggregation does.

## File Sizes

The site bundle totals {bundle['total_bytes']:,} bytes. The budget is approximately 15 MB, with a 15,000,000-byte export limit.
Scalar PNGs contain 8-bit grayscale values. The scene records a fixed range per slab or attention module across the run.
The page applies Viridis through a lookup table, and it can switch to grayscale.

| File | Bytes |
|---|---:|
{chr(10).join(rows)}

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
{RUN_COMMAND}
```

## References

The checkpoint and license are in the [model repository](https://huggingface.co/{metadata['model']}/tree/{metadata['model_revision']}).
The attention procedure follows the [Prompt-to-Prompt reference](https://github.com/google/prompt-to-prompt/blob/main/prompt-to-prompt_stable.ipynb).
The capture preserves the shipped scheduler. The reference notebook uses a different sampling schedule, thus image equality is not expected.
'''
    (root / "REPORT.md").write_text(text)
