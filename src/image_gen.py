"""Generate complementary designs using one pixel-art diffusion model."""

from threading import Lock

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from PIL import Image

from src.sprites import DESIGNS, FUSION_WEIGHTS, MODEL_SIZE, load_sprite, render_sprite

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SPRITE_LORA = "inmortalkaktus/pokemon-sprite-pixelart-768"


class PokemonGenerator:
    def __init__(self, *, load_pilot: bool = True):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU and a CUDA build of PyTorch are required.")

        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            BASE_MODEL, variant="fp16", torch_dtype=torch.float16, use_safetensors=True
        )
        self.pipe.load_lora_weights(
            SPRITE_LORA, weight_name="pksp768_V2-1.safetensors", adapter_name="pixel"
        )
        self.has_pilot = load_pilot and FUSION_WEIGHTS.is_file()
        if self.has_pilot:
            self.pipe.unet.load_lora_adapter(
                str(FUSION_WEIGHTS.parent), weight_name=FUSION_WEIGHTS.name,
                prefix=None, adapter_name="fusion",
            )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config, use_karras_sigmas=True
        )
        self.pipe.to("cuda")
        self.lock = Lock()  # Streamlit sessions share the scheduler.

    def _starting_image(self, parents, alpha, design):
        if design == "Blend":
            return Image.blend(*parents, alpha), 0.70

        pixels = self.pipe.image_processor.preprocess(parents).to("cuda", torch.float16)
        vae = self.pipe.vae
        codes = vae.encode(pixels).latent_dist.mode() * vae.config.scaling_factor
        if design == "Remix":
            return (1 - alpha) * codes[:1] + alpha * codes[1:], 0.75

        # Most parents face left. Bias the upper left towards the head parent.
        axis = torch.linspace(-1, 1, codes.shape[-1], device=codes.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        transition = torch.tanh((y + 0.55 * x + 0.08) * 5)
        if design == "B head":
            transition = -transition
        influence = alpha + 0.7 * min(alpha, 1 - alpha) * transition
        weight = influence.to(codes.dtype)
        return (1 - weight) * codes[:1] + weight * codes[1:], 0.69

    @torch.inference_mode()
    def generate_fusion(
        self, pokemon_a: str, pokemon_b: str, alpha: float = 0.5, seed: int = 1337,
        design: str = "Blend", details: str = "", *, use_fusions: bool = False,
    ) -> Image.Image:
        if not 0 <= alpha <= 1 or design not in DESIGNS:
            raise ValueError("Invalid influence or design.")
        parents = [
            load_sprite(name).resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.NEAREST)
            for name in (pokemon_a, pokemon_b)
        ]
        prompt = f"{pokemon_a} {pokemon_b} pokemon fusion, one creature, pixel art, full body, white background"
        if details.strip():
            prompt = f"{details.strip()}, {prompt}"

        if use_fusions and not self.has_pilot:
            raise ValueError("The optional fusion LoRA is missing. Install it and restart the app.")
        with self.lock:
            # Switch only the extra UNet adapter, keeping the style and seed identical.
            if self.has_pilot:
                adapters = ["pixel", "fusion"] if use_fusions else ["pixel"]
                self.pipe.unet.set_adapters(adapters)
            image, strength = self._starting_image(parents, alpha, design)
            result = self.pipe(
                prompt,
                image=image,
                strength=strength,
                negative_prompt="two creatures, multiple views, cropped, text, watermark, shadow, scenery, 3d",
                num_inference_steps=26,
                guidance_scale=5.0,
                cross_attention_kwargs={"scale": 0.9},
                generator=torch.Generator(device="cuda").manual_seed(seed),
            )
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            raise ValueError("Image filtered.")
        return render_sprite(result.images[0])
