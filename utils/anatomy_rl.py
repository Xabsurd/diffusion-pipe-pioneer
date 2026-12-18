"""Forward-process reward optimization for rectified-flow image models."""
import torch


def group_probabilities(rewards, reward_scale=0.25):
    """DiffusionNFT optimality probabilities, normalized within a prompt group."""
    if reward_scale <= 0:
        raise ValueError("reward_scale must be positive")
    rewards = torch.as_tensor(rewards, dtype=torch.float32).detach()
    if rewards.ndim != 1 or len(rewards) < 2:
        raise ValueError("A prompt group requires at least two rewards")
    if not torch.isfinite(rewards).all() or (rewards < 0).any() or (rewards > 1).any():
        raise ValueError("Rewards must be finite numbers in [0, 1]")
    return 0.5 + 0.5 * ((rewards - rewards.mean()) / reward_scale).clamp(-1, 1)


def shifted_timesteps(timesteps, shift):
    if shift <= 0:
        raise ValueError("shift must be positive")
    return timesteps * shift / (1 + (shift - 1) * timesteps)


def forward_noise(clean, noise, timestep):
    expanded = timestep.reshape((-1,) + (1,) * (clean.ndim - 1))
    return (1 - expanded) * clean + expanded * noise


def nft_loss(velocity, old_velocity, reference_velocity, noisy, clean, timestep,
             probability, beta=1.0, reference_weight=0.05):
    """DiffusionNFT Eq. 5 with detached adaptive clean-latent weighting.

    A velocity-matching penalty anchors the current policy to its starting LoRA.
    """
    if not 0 < beta <= 1:
        raise ValueError("beta must be in (0, 1]")
    if reference_weight < 0:
        raise ValueError("reference_weight must be nonnegative")
    current = velocity.float()
    old = old_velocity.detach().to(current)
    noisy = noisy.detach().to(current)
    clean = clean.detach().to(current)
    t = timestep.detach().to(current).reshape((-1,) + (1,) * (current.ndim - 1))
    probability = probability.detach().to(current).reshape(-1)

    positive = old + beta * (current - old)
    negative = old - beta * (current - old)

    def adaptive_error(prediction):
        error = (noisy - t * prediction - clean).flatten(1)
        return error.square().mean(dim=1) / error.detach().abs().mean(dim=1).clamp_min(1e-6)

    loss = (probability * adaptive_error(positive) + (1 - probability) * adaptive_error(negative)).mean()
    if reference_weight:
        reference = reference_velocity.detach().to(current)
        loss = loss + reference_weight * (current - reference).square().mean()
    return loss
