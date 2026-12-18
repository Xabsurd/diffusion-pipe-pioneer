# Anatomy reward training (Krea 2)

This experimental trainer aligns a Krea 2 text-to-image LoRA to a human-anatomy
reward. It can start a new LoRA or continue from an existing Pioneer LoRA of the
same rank. The backbone is frozen, and exported adapters use Pioneer's existing
ComfyUI weight format.

## Algorithm

The trainer uses [DiffusionNFT](https://arxiv.org/abs/2509.16117) for online
reward optimization:

1. Generate several images for the same prompt with an EMA copy of the trainable
   LoRA, using the Krea 2 training layers and a shifted Euler flow sampler.
2. Score the decoded images for human anatomy and prompt adherence. Normalize
   rewards within the group and map them to probabilities between 0 and 1.
3. Re-noise the sampled clean latents and calculate the old and reference
   velocities. Train with DiffusionNFT's positive/negative flow-matching loss
   and detached adaptive clean-latent weighting.
4. Update the EMA sampling adapter and generate the next group.

A velocity-matching penalty anchors the policy to its initial LoRA. This is
controlled by `reference_weight`. Only LoRA parameters are copied for the
current, old and reference policies. Their snapshots stay on the CPU and the
same Krea 2 backbone is reused for prediction. Groups with identical rewards
are logged and skipped.

The implementation is intended for one GPU, with sequential sampling,
activation checkpointing, block swapping and gradient accumulation across
the group. The initial configuration uses 512×512, four samples per prompt
and two training timesteps per sample. The sampling and training forward
passes use the same Pioneer Krea 2 layer implementations. By default training
uses CFG-free sampling, following the DiffusionNFT paper. A higher
`guidance_scale` is supported for collecting guided samples.

## Setup

Copy [the example configuration](../examples/krea2_anatomy_rl.toml) and set the
local base model, VAE, text encoder and output paths. A standard Krea 2
checkpoint is required. For quantized checkpoints, omit `diffusion_model_dtype`
to preserve the native quantization. Increase `blocks_to_swap` if the sample
or training phases need more free VRAM.

```bash
python tools/train_anatomy_rl.py --config examples/krea2_anatomy_rl.toml --validate-config
python tools/train_anatomy_rl.py --config examples/krea2_anatomy_rl.toml
```

The model weights and prompt JSONL files must exist before running. For existing
LoRA training, set `[adapter].init_from_existing` to its export directory and
use its original `rank`. Training uses FP32 LoRA parameters and AdamW with BF16
model compute. During this experimental post-training, start with a small
learning rate such as 1e-5.

The trainer generates PNGs, clean latents, scores, and metrics for each prompt
group. The newest checkpoint includes the optimizer, current LoRA, EMA old
LoRA, and initial reference LoRA. Continue with:

```bash
python tools/train_anatomy_rl.py --config examples/krea2_anatomy_rl.toml --resume
```

Use `--rounds N` to extend or shorten the total round count without changing the
saved configuration. Load `adapter-NNNNN/adapter_model.safetensors` in ComfyUI
as a normal LoRA.

## Reward and manual correction

The built-in scorer uses a local
[Qwen3-VL Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) model via
Transformers on CPU. Set `reward.model` to a compatible local checkpoint or
Hugging Face model ID. Transformers downloads the weights if they are missing.
A larger instruction-tuned vision model may improve scoring. Alternatively set
the backend to `chat_completions` and configure a vision-capable local
OpenAI-compatible endpoint. A separate server can run on another GPU or
machine if explicitly configured.

Every prompt specifies the expected number of people and required visible
regions. The judge grades each visible region from 0 to 4, encompassing limb
count, alignment, connections and proportions, hands and fingers, feet, and
facial anatomy. Required but hidden regions count as zero, optional unobservable
regions are excluded, and a wrong person count reduces the final score.
Prompt adherence accounts for 15% of the pre-count reward. The rubric permits
natural occlusion, varied body types, and illustration styles. A close-up may
specify only hands or face as required.

Each round stores a `scores.json` next to the generated images. Inspect the
explanations and change any rating or set `reward_override` to a number in
[0, 1]. The automatic reward remains in the file for auditing. Changing only
the override changes the training reward, while editing the ratings also
changes region-level metrics.

To generate and score one group, review the results at your own pace, and
then optimize it:

```bash
python tools/train_anatomy_rl.py --config examples/krea2_anatomy_rl.toml --score-only
python tools/train_anatomy_rl.py --config examples/krea2_anatomy_rl.toml --resume --rounds 1
```

For interactive review before each update, add `--review`. The scorer rejects
malformed responses and retries once before stopping, preserving any completed
scores so that resuming can continue.

## Evaluation

[Example training prompts](../examples/krea2_anatomy_prompts.jsonl) cover full
bodies, hands, multiple people, and poses. Expand them with the intended
image domains. Keep [evaluation prompts](../examples/krea2_anatomy_eval.jsonl)
separate from training prompts.

Evaluate the starting adapter before training and the updated adapter afterward
using the same held-out prompts, seed groups, sampler and judge:

```bash
python tools/train_anatomy_rl.py --config examples/krea2_anatomy_rl.toml --evaluate
python tools/train_anatomy_rl.py --config examples/krea2_anatomy_rl.toml --resume
python tools/train_anatomy_rl.py --config examples/krea2_anatomy_rl.toml --resume --evaluate
```

Each evaluation includes mean reward, correct person count, and the proportion
of images with a severe error or hidden required region. Also inspect fixed
samples by eye. The VLM score is a proxy that can overlook fingers, subtle
distortions, or unusual poses. Calibrate it against manual ratings, since a
higher judge reward alone cannot establish improved anatomy.
Anatomy-focused human preference learning for diffusion models has been
studied in [We Still See Broken Limbs](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/papers/Kas_We_Still_See_Broken_Limbs_Towards_Anatomical_Realism_in_GenAI_WACVW_2026_paper.pdf).

The included configuration is an initial experiment. The complete RL loop
has not yet been benchmarked on a full-size Krea 2 checkpoint.
