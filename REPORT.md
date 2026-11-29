# Diffusion Capture Report

Phase 1 is incomplete because this session blocks GPU access and the required job runner.
The implementation and CPU checks are complete. No reef image, activation dataset, final recording, site bundle, or proof sheet was produced.
The source files remain in this project. The Caliper checkouts and site files remain unchanged.

## Execution Limits

PyTorch 2.15.0 reports that MPS is built but unavailable. An MPS tensor allocation raised an error that no supported Metal GPU was found.
macOS reports an Apple M5 Max with Metal support. Thus the session lacks access to hardware that the host reports.

The required `heavy.sh` runner also failed. Its attempt to create `$HOME/.worktrees/caliper/gpu.lock` raised `PermissionError: Operation not permitted`.
The runner failed before it started the child command. Model download and generation did not start.
The task needs a session with Metal access and permission for the shared runner locks.

Git cannot create `.git/index.lock` because the session treats `.git` as read-only.
The scaffold commit failed before and after the user repeated the incremental commit requirement.
No commit was created, and nothing was pushed. This is an environment limit, not a missing Git identity.
The attempts used the required `Codex Astra` agent identity.

## Implementation

`uv sync` created a Python 3.12 environment with locked dependencies.
Caliper came from the local source checkout at commit `46ec2927803ac143686fdf0c94754e163b72436f`.
All 49 top-level Python modules match that checkout byte for byte.
The official `wheel.cmake=false` setting omitted native modules. The adapter uses the documented Python network sender and opens no window.

The capture uses `stable-diffusion-v1-5/stable-diffusion-v1-5`, revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`, with the fp16 variant.
Its license is CreativeML OpenRAIL-M. Requests use `token=False`, with implicit credentials and telemetry disabled.
The prompt is `a coral reef, underwater photograph, soft light`. The seed is 42, and the requested step count is 50.
The pipeline retains the shipped PNDM scheduler and default guidance of 7.5.

The shipped scheduler requires 51 U-Net evaluations for 50 inference steps. Timestep 961 occurs twice because of the startup correction.
The capture keeps all 51 evaluations and identifies the correction. It preserves the requested scheduler rather than changing its schedule.
Proof steps 1, 10, 25, and 50 use evaluations 2, 11, 26, and 51.

Hooks capture the conditional branch for all 18 slabs at their specified resolutions.
Block hooks capture the last activation before each sampler. Separate hooks capture sampler outputs, and an identity module exposes the latent input.
The reductions use float32 channel L2 norms and per-channel spatial mean, population standard deviation, and signed maximum.
The architecture includes the exact site names, 16 cross-attention transformers, and 12 skip connections.

The x0 estimate uses current guided epsilon before the PNDM update.
The VAE decodes each estimate at 512 pixels in float32. Lanczos reduction produces 128-pixel frames.
This estimate precedes PNDM history combination. The final image uses the original pipeline safety checker.

The five 16 by 16 attention modules provide post-softmax probabilities averaged across eight conditional heads.
The raw archive preserves all 77 token positions. The site atlases preserve prompt and special positions.
The raw `attention_mean` also averages modules and evaluations, as the reference display aggregation does.
The capture retains the shipped PNDM schedule. The reference notebook uses a different schedule, thus image equality is not an acceptance check.

The exporter writes grayscale scalar atlases with fixed ranges, RGB x0 frames, channel statistics, and scene metadata.
The PNGs use 8-bit values. The scene records ranges, tile order, image orientation, and sampling requirements.
The page applies the Viridis lookup table, with a grayscale option. The scalar PNGs contain no baked colors.

## Validation

All 14 CPU tests passed. JavaScript syntax checks passed for both viewer modules, and the command help check passed.
The tests check conditional reductions, x0 arithmetic, real Diffusers hook paths, attention output equivalence, and the reference attention average.
The U-Net graph test uses meta parameters. It downloads no weights and performs no SD image generation.

The Caliper integration test sent six test maps through the public API.
The saved stream preserved every float32 value and step label. The adapter also rejects malformed input and truncated frames.
The export tests check exact slab names, skip slots, quantization error, atlas orientation, statistics, and proof frame selection.

A synthetic 51-evaluation bundle with five 13-token attention modules totals 12,646,639 bytes.
This fixture tests the 15,000,000-byte export limit. It is not a measurement of reef data.
The proof layout passed a visual check with test data. Temporary test images and recordings were removed with `scratch/`.

The real model run, MPS numerical behavior, reef image quality, and full browser replay remain unverified.
The site viewer passed syntax checks but no browser interaction check.
The saved validation output is in `logs/validation.log`. The preflight results are in `logs/preflight.log`.

## Output Status

No synthetic data substitutes for the required model observations. The following capture outputs do not exist:

| Output | Actual Size |
|---|---:|
| `final.png` | Not produced |
| `recording.calrec` | Not produced |
| `capture.npz` | Not produced |
| `run.json` | Not produced |
| `export/scene.json` | Not produced |
| `export/` texture atlases and statistics | Not produced |
| `proof.png` | Not produced |

After a successful capture, the command replaces this report with measured file sizes and a link to the real proof sheet.

## Caliper Python Gaps

Caliper has no public Python `.calrec` file writer. The adapter saves the binary frames from its public stream without changes.
The tensor calls use `caliper.show` and `caliper.step`. The stream handshake and validation use the private `caliper._wire` codec.
This dependency on a private codec needs review when the Caliper protocol changes.

The recorder waits for each snapshot and verifies its values and step label. It records the real float32 observations after inference.
This order permits a fixed full-run range for each Caliper view. The saved steps represent U-Net evaluations.

The replay contains slab maps. Channel statistics, x0 images, cross-attention maps, token labels, and model metadata remain in companion files.
Caliper has generic views for other data. This phase does not define a combined diffusion replay with those associations.

## Exact Run Command

Run this command from the project folder in a session with Metal and shared-lock access:

```sh
mkdir -p scratch/tmp logs
"$HOME/.worktrees/caliper/scratch/agy-tl/heavy.sh" \
  "GPU diffusion capture" "$PWD/logs/capture.log" \
  env TMPDIR="$PWD/scratch/tmp" \
  .venv/bin/caliper-diffusion
```

The command checks MPS before a model download and refuses prior capture outputs.
After the capture and checks, remove `scratch/`. Preserve `.cache` if the model will be used again.

## References

The checkpoint revision and license are in the [model repository](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14).
The attention procedure follows the [Prompt-to-Prompt reference notebook](https://github.com/google/prompt-to-prompt/blob/main/prompt-to-prompt_stable.ipynb).
The Caliper API and replay format were checked against the local Python documentation, MNIST example, and `web/src/client/replay.ts`.
