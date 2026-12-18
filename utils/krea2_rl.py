"""Single-device Krea 2 policy for DiffusionNFT. Uses the normal Pioneer layers."""
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from PIL import Image

from utils.anatomy_rl import shifted_timesteps


def forward_layers(layers, features, checkpointable, training):
    for layer in layers:
        if training and type(layer).__name__ in checkpointable:
            def run(*values, layer=layer):
                return layer(values)
            features = checkpoint(run, *features, use_reentrant=True)
        else:
            features = layer(features)
    return features


class Krea2RLPolicy:
    def __init__(self, config, prompts):
        from models.krea2 import Krea2Pipeline
        import comfy.model_management as model_management
        import comfy.ops

        self.device = torch.device("cuda")
        self.pipeline = Krea2Pipeline(config)
        self.rl = config["rl"]
        self.conditions = {}
        with torch.no_grad():
            encoder, = self.pipeline.get_text_encoders()
            encoder.load_model_if_needed()
            encode = self.pipeline.get_call_text_encoder_fn(encoder)
            texts = {prompt.text for prompt in prompts}
            if self.rl["guidance_scale"] > 1:
                texts.add("")
            for text in sorted(texts):
                inputs = encode([text], is_video=[False])
                self.conditions[text] = tuple(
                    value.detach().cpu().clone() for value in self.pipeline.get_conds(inputs)
                )
            model_management.unload_all_models()
            encoder._model = None
            torch.cuda.empty_cache()

        self.pipeline.load_diffusion_model()
        self.pipeline.configure_adapter(config["adapter"])
        if initial := config["adapter"].get("init_from_existing"):
            self.pipeline.load_adapter_weights(Path(initial))

        # The native SDPA priority can select cuDNN on Ampere even for masks it
        # cannot execute. Existing PyTorch kernels provide gradients for this path.
        if torch.cuda.get_device_capability()[0] == 8:
            from torch.nn.attention import SDPBackend
            if hasattr(comfy.ops, "SDPA_BACKEND_PRIORITY"):
                comfy.ops.SDPA_BACKEND_PRIORITY = [
                    backend for backend in comfy.ops.SDPA_BACKEND_PRIORITY
                    if backend != SDPBackend.CUDNN_ATTENTION
                ]
            torch.backends.cuda.enable_cudnn_sdp(False)

        if config["blocks_to_swap"]:
            self.pipeline.enable_block_swap(config["blocks_to_swap"])
        else:
            self.pipeline.diffusion_model.to(self.device)
        self.layers = nn.ModuleList(self.pipeline.to_layers())
        self.parameters = {
            parameter.original_name: parameter for parameter in self.layers.parameters()
            if parameter.requires_grad
        }
        if not self.parameters:
            raise RuntimeError("Krea 2 LoRA has no trainable parameters")

    @torch.no_grad()
    def snapshot(self):
        return {name: parameter.detach().cpu().clone() for name, parameter in self.parameters.items()}

    @torch.no_grad()
    def set_snapshot(self, state):
        if state.keys() != self.parameters.keys():
            raise ValueError("LoRA snapshot parameters differ from the active adapter")
        for name, parameter in self.parameters.items():
            parameter.copy_(state[name])

    @torch.no_grad()
    def drain_swaps(self):
        offloader = self.pipeline.offloader
        for index in list(offloader.futures):
            offloader.wait_for_block(index)

    def inference(self):
        self.drain_swaps()
        self.layers.eval()
        self.pipeline.prepare_block_swap_inference()

    def training(self):
        self.drain_swaps()
        self.layers.train()
        self.pipeline.prepare_block_swap_training()

    def predict(self, latent, timestep, prompt, training=False):
        x = latent.to(self.device)
        if training:
            x = x.detach().requires_grad_(True)
        features = (x, timestep.to(self.device), *(
            value.to(self.device) for value in self.conditions[prompt]
        ))
        return forward_layers(
            self.layers, features, self.pipeline.checkpointable_layers, training
        ).float()

    @torch.no_grad()
    def sample(self, prompt, seed):
        h, w = self.rl["height"], self.rl["width"]
        compression = self.pipeline.spatial_compression
        shape = (1, self.pipeline.channels, 1, h // compression, w // compression)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        latent = torch.randn(shape, generator=generator, device=self.device)
        guidance = self.rl["guidance_scale"]
        sigmas = shifted_timesteps(
            torch.linspace(1, 0, self.rl["sampling_steps"] + 1, device=self.device),
            self.rl["sampling_shift"],
        )
        for t, next_t in zip(sigmas[:-1], sigmas[1:]):
            timestep = t.reshape(1)
            velocity = self.predict(latent, timestep, prompt)
            if guidance > 1:
                uncond = self.predict(latent, timestep, "")
                velocity = uncond + guidance * (velocity - uncond)
            latent = latent + (next_t - t) * velocity
        return latent.detach().cpu()

    @torch.no_grad()
    def decode(self, latents, destinations):
        import comfy.model_management as model_management

        self.drain_swaps()
        vae = self.pipeline.get_vae()
        vae.load_model_if_needed()
        try:
            for latent, destination in zip(latents, destinations):
                pixels = self.pipeline.vae_decode(latent.to(self.device))
                if pixels.ndim == 5:
                    pixels = pixels.squeeze(1)
                if pixels.ndim != 4 or pixels.shape[0] != 1 or pixels.shape[-1] != 3:
                    raise RuntimeError(f"Expected one RGB image, got VAE output {pixels.shape}")
                image = (pixels[0].float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
                Image.fromarray(image).save(destination)
        finally:
            model_management.unload_all_models()
            torch.cuda.empty_cache()

    def export(self, directory, save_dtype=torch.bfloat16):
        if directory.exists():
            if (directory / "adapter_model.safetensors").is_file():
                return
            raise RuntimeError(f"Incomplete adapter export: {directory}")
        temporary = directory.with_name(directory.name + ".tmp")
        temporary.mkdir(parents=True, exist_ok=True)
        state = {
            name.replace(".default", "").replace(".modules_to_save", ""):
                parameter.detach().to(device="cpu", dtype=save_dtype).contiguous()
            for name, parameter in self.parameters.items()
        }
        self.pipeline.save_adapter(temporary, state)
        temporary.rename(directory)
