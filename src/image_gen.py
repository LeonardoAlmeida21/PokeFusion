"""Fuse the two sprite latents and let the existing LoRA draw the hybrid."""

from threading import Lock

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from PIL import Image

from src.sprites import ROOT, load_sprite, render_sprite

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LORA_PATH = ROOT / "models" / "pokemon-lora"


class PokemonGenerator:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU and a CUDA build of PyTorch are required.")

        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            BASE_MODEL, variant="fp16", torch_dtype=torch.float16, use_safetensors=True
        )
        self.pipe.load_lora_weights(str(LORA_PATH), weight_name="pytorch_lora_weights.safetensors")
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config, use_karras_sigmas=True
        )
        self.pipe.to("cuda")
        self.lock = Lock()  # Streamlit sessions share the scheduler.

    def _mix_parents(self, first: str, second: str, alpha: float) -> torch.Tensor:
        parents = [
            load_sprite(name).resize((512, 512), Image.Resampling.NEAREST)
            for name in (first, second)
        ]
        pixels = self.pipe.image_processor.preprocess(parents).to("cuda", torch.float16)
        vae = self.pipe.vae
        # Use the distribution modes so the seed only controls the redraw.
        latents = vae.encode(pixels).latent_dist.mode() * vae.config.scaling_factor
        return (1 - alpha) * latents[:1] + alpha * latents[1:]

    @torch.inference_mode()
    def generate_fusion(
        self, pokemon_a: str, pokemon_b: str, alpha: float = 0.5, seed: int = 1337
    ) -> Image.Image:
        if not 0 <= alpha <= 1:
            raise ValueError("Dominance must be between 0 and 1.")
        prompt = (
            f"pixel_art style, a single {pokemon_a} {pokemon_b} pokemon fusion, "
            "full body, white background"
        )
        with self.lock:
            result = self.pipe(
                prompt,
                image=self._mix_parents(pokemon_a, pokemon_b, alpha),
                strength=0.82,
                negative_prompt="two creatures, multiple views, cropped, text, watermark, shadow, scenery, 3d",
                num_inference_steps=30,
                guidance_scale=5.0,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            )
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            raise ValueError("Image filtered. Try another seed.")
        return render_sprite(result.images[0])
