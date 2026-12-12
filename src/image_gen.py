"""Generate complementary designs using one pixel-art diffusion model."""

from contextlib import contextmanager
from threading import Lock

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline
from PIL import Image

from src.sprites import (
    BALANCED_WEIGHTS, DESIGNS, FUSION_WEIGHTS, MODEL_SIZE, load_sprite, render_sprite,
)

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SPRITE_LORA = "inmortalkaktus/pokemon-sprite-pixelart-768"


@contextmanager
def catalog_mode(pipe, enabled, details):
    """Only for local catalog prompts. Caller holds the pipeline lock."""
    if not enabled or details.strip():
        yield
        return
    checker = pipe.safety_checker
    try:
        pipe.safety_checker = None
        yield
    finally:
        pipe.safety_checker = checker


class PokemonGenerator:
    def __init__(self, *, load_pilot: bool = True, balanced_weights=BALANCED_WEIGHTS):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU and a CUDA build of PyTorch are required.")

        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            BASE_MODEL, variant="fp16", torch_dtype=torch.float16, use_safetensors=True
        )
        self.pipe.load_lora_weights(
            SPRITE_LORA, weight_name="pksp768_V2-1.safetensors", adapter_name="pixel"
        )
        self.adapters = set()
        if load_pilot:
            for name, path in [("fusion", FUSION_WEIGHTS), ("balanced", balanced_weights)]:
                if path.is_file():
                    self.pipe.unet.load_lora_adapter(
                        str(path.parent), weight_name=path.name, prefix=None, adapter_name=name
                    )
                    self.adapters.add(name)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config, use_karras_sigmas=True
        )
        self.pipe.to("cuda")
        self.visual = None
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
        transition = head_bias(codes.shape[-1], design, codes.device)
        influence = alpha + 0.7 * min(alpha, 1 - alpha) * transition
        weight = influence.to(codes.dtype)
        return (1 - weight) * codes[:1] + weight * codes[1:], 0.69

    def _visual_inputs(self, parents, alpha, design, strength):
        if not strength:
            if self.visual is not None:
                self.pipe.unload_ip_adapter()
                self.visual = None
            return {"cross_attention_kwargs": {"scale": 0.9}}
        if self.visual is None:
            from src.visual import ParentEncoder

            self.visual = ParentEncoder(self.pipe)
        mask = torch.zeros(96, 96, device="cuda")
        if design in ("A head", "B head"):
            mask = head_bias(96, design, "cuda")
        second = alpha + 0.85 * min(alpha, 1 - alpha) * mask
        masks = torch.stack([1 - second, second]).unsqueeze(0)
        self.pipe.set_ip_adapter_scale(strength)
        return {
            "ip_adapter_image_embeds": [self.visual(parents)],
            "cross_attention_kwargs": {"scale": 0.9, "ip_adapter_masks": [masks]},
        }

    @torch.inference_mode()
    def generate_fusion(
        self, pokemon_a: str, pokemon_b: str, alpha: float = 0.5, seed: int = 1337,
        design: str = "Blend", details: str = "", *, use_fusions: bool = False,
        balanced: bool = False, visual_strength: float = 0.0, local_catalog: bool = False,
    ) -> Image.Image:
        if not 0 <= alpha <= 1 or design not in DESIGNS or not 0 <= visual_strength <= 1:
            raise ValueError("Invalid influence or design.")
        sprites = [load_sprite(name) for name in (pokemon_a, pokemon_b)]
        parents = [im.resize((MODEL_SIZE, MODEL_SIZE), Image.Resampling.NEAREST) for im in sprites]
        prompt = fusion_prompt(pokemon_a, pokemon_b, design, balanced)
        if details.strip():
            prompt = f"{details.strip()}, {prompt}"

        adapter = "balanced" if balanced else "fusion"
        if use_fusions and adapter not in self.adapters:
            raise ValueError("The optional fusion LoRA is missing. Install it and restart the app.")
        with self.lock:
            if self.adapters:
                self.pipe.unet.set_adapters(["pixel", adapter] if use_fusions else ["pixel"])
            image, strength = self._starting_image(parents, alpha, design)
            options = self._visual_inputs(sprites, alpha, design, visual_strength)
            with catalog_mode(self.pipe, local_catalog, details):
                result = self.pipe(
                    prompt,
                    image=image,
                    strength=strength,
                    negative_prompt="two creatures, multiple views, cropped, text, watermark, shadow, scenery, 3d",
                    num_inference_steps=26,
                    guidance_scale=5.0,
                    generator=torch.Generator(device="cuda").manual_seed(seed),
                    **options,
                )
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            raise ValueError("Image filtered by the Stable Diffusion safety checker.")
        return render_sprite(result.images[0])


def fusion_prompt(a, b, design, balanced):
    if balanced:
        head, body = (b, a) if design == "B head" else (a, b)
        pair = f"{head} head, {body} body,"
    else:
        pair = f"{a} {b}"
    return f"{pair} pokemon fusion, one creature, pixel art, full body, white background"


def head_bias(size, design, device):
    axis = torch.linspace(-1, 1, size, device=device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    transition = torch.tanh((y + 0.55 * x + 0.08) * 5)
    return -transition if design == "B head" else transition
