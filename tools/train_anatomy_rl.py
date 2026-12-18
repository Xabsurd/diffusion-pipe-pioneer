"""Online, prompt-conditioned anatomy reward training for Krea 2 LoRA."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors.torch import load_file, save_file

from utils.anatomy_reward import (
    audit_reward_pairs, create_judge, effective_reward, pending_reviews,
    read_prompts, score_candidate, validate_judge_config,
)
from utils.anatomy_rl import forward_noise, group_probabilities, nft_loss, shifted_timesteps


def read_config(path):
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    model, adapter, rl = config["model"], config["adapter"], config["rl"]
    if model["type"] != "krea2" or adapter["type"] != "lora":
        raise ValueError("Anatomy RL currently supports Krea 2 with a standard LoRA")
    if model["dtype"] != "bfloat16":
        raise ValueError("The Krea 2 RL trainer uses BF16 compute")
    if adapter.get("dropout", 0) != 0 or "alpha" in adapter:
        raise ValueError("Use zero LoRA dropout and omit alpha (alpha equals rank)")
    if type(adapter["rank"]) is not int or adapter["rank"] < 1:
        raise ValueError("LoRA rank must be positive")
    defaults = {
        "width": 512, "height": 512, "sampling_steps": 20, "sampling_shift": 1.15,
        "guidance_scale": 1.0, "group_size": 4, "train_timesteps": 2,
        "rounds": 100, "seed": 1234, "learning_rate": 1e-5, "beta": 1.0,
        "reward_scale": 0.25, "reference_weight": 0.05, "old_policy_ema": 0.5,
        "gradient_clipping": 1.0, "save_every": 10,
    }
    for key, value in defaults.items():
        rl.setdefault(key, value)
    for key in ("width", "height", "sampling_steps", "group_size", "train_timesteps", "rounds", "save_every"):
        if type(rl[key]) is not int or rl[key] < 1:
            raise ValueError(f"rl.{key} must be a positive integer")
    if rl["width"] % 16 or rl["height"] % 16:
        raise ValueError("Krea 2 width and height must be multiples of 16")
    if rl["group_size"] < 2:
        raise ValueError("At least two generated images are required per prompt")
    if type(rl["seed"]) is not int or not 0 <= rl["seed"] < 2**32:
        raise ValueError("rl.seed must be an integer in [0, 2^32)")
    for key in ("sampling_shift", "learning_rate", "beta", "reward_scale", "gradient_clipping"):
        if not math.isfinite(rl[key]) or rl[key] <= 0:
            raise ValueError(f"rl.{key} must be positive and finite")
    if not 0 < rl["beta"] <= 1 or not 0 <= rl["old_policy_ema"] < 1:
        raise ValueError("beta must be in (0, 1] and old_policy_ema in [0, 1)")
    if not math.isfinite(rl["guidance_scale"]) or rl["guidance_scale"] < 1:
        raise ValueError("guidance_scale must be finite and at least 1")
    if not math.isfinite(rl["reference_weight"]) or rl["reference_weight"] < 0:
        raise ValueError("reference_weight must be finite and nonnegative")
    validate_judge_config(config["reward"])
    config.setdefault("blocks_to_swap", 16)
    if type(config["blocks_to_swap"]) is not int or config["blocks_to_swap"] < 0:
        raise ValueError("blocks_to_swap must be a nonnegative integer")
    for key in ("diffusion_model", "vae"):
        if not Path(model[key]).is_file():
            raise FileNotFoundError(model[key])
    if len(model["text_encoders"]) != 1:
        raise ValueError("Krea 2 expects one text encoder")
    for encoder in model["text_encoders"]:
        paths = encoder.get("paths", [encoder.get("path")])
        if isinstance(paths, str):
            paths = [paths]
        for encoder_path in paths:
            if not encoder_path or not Path(encoder_path).is_file():
                raise FileNotFoundError(encoder_path)
    if adapter.get("init_from_existing"):
        source = Path(adapter["init_from_existing"])
        if not source.is_dir() or len(list(source.glob("*.safetensors"))) != 1:
            raise ValueError("init_from_existing must contain exactly one LoRA safetensors file")
    return config


def prepare_model_config(config):
    from utils.common import DTYPE_MAP

    model, adapter = config["model"], config["adapter"]
    model["dtype"] = DTYPE_MAP[model["dtype"]]
    if "diffusion_model_dtype" in model:
        model["diffusion_model_dtype"] = DTYPE_MAP[model["diffusion_model_dtype"]]
    adapter.update(alpha=adapter["rank"], dropout=0.0, dtype=torch.float32)
    config["reentrant_activation_checkpointing"] = True


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def config_fingerprint(config, prompts, eval_prompts):
    value = {
        "config": config,
        "prompts": [prompt.__dict__ for prompt in prompts],
        "eval_prompts": [prompt.__dict__ for prompt in eval_prompts],
    }
    encoded = json.dumps(value, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def prompt_for_round(prompts, index, seed):
    cycle, position = divmod(index, len(prompts))
    order = list(range(len(prompts)))
    random.Random(seed + cycle).shuffle(order)
    return prompts[order[position]]


def collect_group(policy, judge, prompt, directory, seeds, review=False):
    directory.mkdir(parents=True, exist_ok=True)
    latent_file = directory / "latents.safetensors"
    metadata_file = directory / "group.json"
    ratings_file = directory / "scores.json"
    metadata = {
        "prompt": prompt.text, "people": prompt.people,
        "required_regions": list(prompt.required_regions), "seeds": seeds,
    }
    images = [directory / f"sample-{i:02}.png" for i in range(len(seeds))]
    if latent_file.exists():
        if json.loads(metadata_file.read_text()) != metadata:
            raise RuntimeError(f"Stored rollout does not match prompt or seed group: {directory}")
        latents = load_file(latent_file)["latents"].unbind(0)
        if len(latents) != len(seeds):
            raise RuntimeError("Stored rollout has the wrong sample count")
        latents = [latent.unsqueeze(0) for latent in latents]
        if not all(path.is_file() for path in images):
            policy.decode(latents, images)
    else:
        policy.inference()
        latents = []
        for index, seed in enumerate(seeds):
            print(f"Generating {index + 1}/{len(seeds)} with seed {seed}", flush=True)
            latent = policy.sample(prompt.text, seed)
            if not torch.isfinite(latent).all():
                raise RuntimeError("Krea 2 rollout produced a non-finite latent")
            latents.append(latent)
        policy.decode(latents, images)
        atomic_json(metadata_file, metadata)
        temporary = latent_file.with_suffix(".tmp")
        save_file({"latents": torch.cat(latents)}, temporary)
        temporary.replace(latent_file)

    def read_rows():
        if not ratings_file.exists():
            return []
        rows = json.loads(ratings_file.read_text())
        if not isinstance(rows, list) or len(rows) > len(seeds):
            raise ValueError(f"Invalid score list: {ratings_file}")
        for index, row in enumerate(rows):
            if row["image"] != images[index].name or row["seed"] != seeds[index]:
                raise ValueError(f"Score row does not match sample {index}")
            effective_reward(prompt, row)
        return rows

    rows = read_rows()
    for index in range(len(rows), len(seeds)):
        result = score_candidate(judge, images[index], prompt)
        rows.append({"image": images[index].name, "seed": seeds[index], **result})
        atomic_json(ratings_file, rows)
        print(f"{images[index].name}: reward={result['automatic_reward']:.3f} "
              f"{result['ratings']['notes']}", flush=True)
        if result.get("judge_disagreement"):
            print(f"Judges disagree on {images[index].name}; see {ratings_file}", flush=True)

    if review:
        input(f"Review {ratings_file}; edit ratings or reward_override, then press Enter here. ")
        rows = read_rows()
        if len(rows) != len(seeds):
            raise ValueError("All rollout images must retain a score")
        for row in rows:
            row["reviewed"] = True
        atomic_json(ratings_file, rows)
    return latents, rows


@torch.no_grad()
def prepare_examples(policy, latents, probabilities, prompt, rl, seed, old, reference):
    """Re-noise the clean samples once and cache frozen policy predictions on CPU."""
    generator = torch.Generator().manual_seed(seed)
    examples = []
    policy.set_snapshot(old)
    policy.inference()
    for clean, probability in zip(latents, probabilities):
        for _ in range(rl["train_timesteps"]):
            t = shifted_timesteps(torch.rand(1, generator=generator).clamp(0.001, 0.999), rl["sampling_shift"])
            noise = torch.randn(clean.shape, generator=generator)
            noisy = forward_noise(clean, noise, t)
            velocity = policy.predict(noisy, t, prompt).cpu()
            examples.append((clean, noisy, t, velocity, probability.reshape(1)))
    if rl["reference_weight"]:
        policy.drain_swaps()
        policy.set_snapshot(reference)
        policy.inference()
        reference_predictions = [
            policy.predict(noisy, t, prompt).cpu()
            for _, noisy, t, _, _ in examples
        ]
    else:
        reference_predictions = [None] * len(examples)
    policy.drain_swaps()
    return [(*example, ref) for example, ref in zip(examples, reference_predictions)]


def update_policy(policy, optimizer, examples, prompt, rl):
    policy.training()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for clean, noisy, t, old, probability, reference in examples:
        prediction = policy.predict(noisy, t, prompt, training=True)
        loss = nft_loss(
            prediction, old, reference, noisy, clean, t, probability,
            beta=rl["beta"], reference_weight=rl["reference_weight"],
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite DiffusionNFT loss")
        (loss / len(examples)).backward()
        total += loss.detach().item() / len(examples)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        list(policy.parameters.values()), rl["gradient_clipping"], error_if_nonfinite=True
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    policy.drain_swaps()
    return total, float(grad_norm)


def score_summary(rows, prompt):
    rewards = [effective_reward(prompt, row) for row in rows]
    ratings = [row["ratings"] for row in rows]
    return {
        "mean_reward": sum(rewards) / len(rewards),
        "judge_disagreement_rate": sum(bool(row.get("judge_disagreement")) for row in rows) / len(rows),
        "correct_person_count": sum(r["people"] == prompt.people for r in ratings) / len(ratings),
        "severe_or_hidden_required_region": sum(
            any(r[region] is None or r[region] <= 1 for region in prompt.required_regions)
            for r in ratings
        ) / len(ratings),
    }


def evaluate(policy, judge, prompts, directory, rl):
    results = []
    for index, prompt in enumerate(prompts):
        seeds = [rl["seed"] + 1_000_000_000 + index * rl["group_size"] + i
                 for i in range(rl["group_size"])]
        _, rows = collect_group(policy, judge, prompt, directory / f"prompt-{index:04}", seeds)
        results.append({"prompt": prompt.text, **score_summary(rows, prompt)})
    aggregate = {key: sum(result[key] for result in results) / len(results)
                 for key in ("mean_reward", "judge_disagreement_rate", "correct_person_count", "severe_or_hidden_required_region")}
    atomic_json(directory / "summary.json", {"aggregate": aggregate, "prompts": results})
    print(json.dumps(aggregate, indent=2))


def train(policy, judge, config, prompts, run_dir, fingerprint, args, eval_prompts):
    rl = config["rl"]
    checkpoint_path = run_dir / "checkpoint.pt"
    optimizer = torch.optim.AdamW(
        list(policy.parameters.values()), lr=rl["learning_rate"], weight_decay=0.0, foreach=False
    )
    if args.resume:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Configuration or prompts changed since the saved checkpoint")
        policy.set_snapshot(state["current"])
        optimizer.load_state_dict(state["optimizer"])
        reference, old = state["reference"], state["old"]
        completed = state["completed"]
        del state
    else:
        reference = policy.snapshot()
        old = {name: parameter.clone() for name, parameter in reference.items()}
        completed = 0

    def save():
        atomic_checkpoint(checkpoint_path, {
            "fingerprint": fingerprint, "completed": completed,
            "current": policy.snapshot(), "old": old, "reference": reference,
            "optimizer": optimizer.state_dict(),
        })

    if not args.resume:
        save()
    if not (run_dir / "config.toml").exists():
        shutil.copyfile(args.config, run_dir / "config.toml")

    if args.evaluate:
        if not eval_prompts:
            raise ValueError("Set rl.eval_prompts to a held-out prompt list")
        evaluate(policy, judge, eval_prompts, run_dir / f"eval-{completed:05}", rl)
        return

    rounds = args.rounds if args.rounds is not None else rl["rounds"]
    if completed > 0 and (completed % rl["save_every"] == 0 or completed == rounds):
        policy.export(run_dir / f"adapter-{completed:05}")
    for index in range(completed, rounds):
        prompt = prompt_for_round(prompts, index, rl["seed"])
        directory = run_dir / f"round-{index + 1:05}"
        seeds = [rl["seed"] + index * rl["group_size"] + i for i in range(rl["group_size"])]
        current = policy.snapshot()
        policy.set_snapshot(old)
        latents, rows = collect_group(policy, judge, prompt, directory, seeds, args.review)
        policy.drain_swaps()
        policy.set_snapshot(current)
        if args.score_only:
            print(f"Review {directory / 'scores.json'} and resume this run to optimize the rollout.")
            return
        if pending := pending_reviews(rows, config.get("reward", {})):
            print(f"Review required for {', '.join(pending)}. Set reviewed=true or a manual "
                  f"reward_override in {directory / 'scores.json'}, then resume.")
            return

        rewards = [effective_reward(prompt, row) for row in rows]
        probabilities = group_probabilities(rewards, rl["reward_scale"])
        metrics = score_summary(rows, prompt)
        if probabilities.max() != probabilities.min():
            examples = prepare_examples(
                policy, latents, probabilities, prompt.text, rl,
                rl["seed"] + 2_000_000_000 + index, old, reference,
            )
            policy.set_snapshot(current)
            loss, grad_norm = update_policy(policy, optimizer, examples, prompt.text, rl)
            current = policy.snapshot()
            for name in old:
                old[name].lerp_(current[name], 1 - rl["old_policy_ema"])
            metrics.update(loss=loss, grad_norm=grad_norm, updated=True)
        else:
            metrics.update(updated=False, reason="all rewards identical")
        completed = index + 1
        atomic_json(directory / "metrics.json", {**metrics, "rewards": rewards})
        save()
        if completed % rl["save_every"] == 0 or completed == rounds:
            policy.export(run_dir / f"adapter-{completed:05}")
        print(f"Round {completed}: {json.dumps(metrics)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume the run in output_dir")
    parser.add_argument("--rounds", type=int, help="Override the total number of RL rounds")
    parser.add_argument("--review", action="store_true", help="Wait for manual correction each round")
    parser.add_argument("--score-only", action="store_true", help="Generate and score the next group, then exit")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the current policy on held-out prompts")
    parser.add_argument("--validate-config", action="store_true", help="Check paths and settings without loading models")
    parser.add_argument("--audit-rewards", action="store_true", help="Compare saved automatic and human scores without CUDA")
    parser.add_argument("--test-judge", type=Path, help="Score one image without loading Krea 2")
    parser.add_argument("--prompt-index", type=int, default=0, help="Training prompt index for --test-judge (zero-based)")
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.score_only and args.evaluate:
        parser.error("--score-only and --evaluate cannot be combined")

    if args.audit_rewards:
        with args.config.open("rb") as stream:
            run_dir = Path(tomllib.load(stream)["output_dir"])
        report = audit_reward_pairs(run_dir)
        print(json.dumps(report or {"message": "No independently scored human preference pairs"}, indent=2))
        return

    if args.test_judge:
        with args.config.open("rb") as stream:
            raw_config = tomllib.load(stream)
        prompts = read_prompts(raw_config["rl"]["prompts"])
        if not 0 <= args.prompt_index < len(prompts):
            parser.error("--prompt-index is outside the prompt list")
        result = score_candidate(create_judge(raw_config["reward"]), args.test_judge,
                                 prompts[args.prompt_index])
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    config = read_config(args.config)
    prompts = read_prompts(config["rl"]["prompts"])
    eval_prompts = read_prompts(config["rl"]["eval_prompts"]) if config["rl"].get("eval_prompts") else []
    if set(prompt.text for prompt in prompts) & set(prompt.text for prompt in eval_prompts):
        raise ValueError("Training and evaluation prompts must be disjoint")
    fingerprint = config_fingerprint(config, prompts, eval_prompts)
    if args.validate_config:
        print(f"Configuration valid: {len(prompts)} training prompts, {len(eval_prompts)} evaluation prompts")
        return
    run_dir = Path(config["output_dir"])
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("The anatomy RL runner currently uses one GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Krea 2 anatomy RL")

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is using {run_dir}") from error
        if args.resume:
            if not (run_dir / "checkpoint.pt").is_file():
                raise FileNotFoundError(run_dir / "checkpoint.pt")
        elif any(path.name != ".lock" for path in run_dir.iterdir()):
            raise RuntimeError("output_dir is not empty. Choose a fresh directory or use --resume.")
        launch(config, prompts, eval_prompts, run_dir, fingerprint, args)


def launch(config, prompts, eval_prompts, run_dir, fingerprint, args):
    prepare_model_config(config)
    from utils import common
    common.AUTOCAST_DTYPE = config["model"]["dtype"]
    torch.cuda.set_device(0)
    torch.manual_seed(config["rl"]["seed"])
    import torch._functorch.config as functorch_config
    functorch_config.donated_buffer = False

    # Reuse the standard trainer's PEFT and ComfyUI compatibility patches.
    from utils.patches import apply_patches
    apply_patches()
    from utils.krea2_rl import Krea2RLPolicy

    judge = create_judge(config["reward"])
    all_prompts = prompts + eval_prompts
    policy = Krea2RLPolicy(config, all_prompts)
    train(policy, judge, config, prompts, run_dir, fingerprint, args, eval_prompts)


if __name__ == "__main__":
    main()
