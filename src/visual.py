"""Two separate parent references for IP-Adapter Plus on an 8 GB GPU."""

import torch
from transformers import CLIPVisionModelWithProjection

MODEL = "h94/IP-Adapter"


class ParentEncoder:
    def __init__(self, pipe):
        # Keep the large vision encoder on CPU to leave VRAM for diffusion.
        self.encoder = CLIPVisionModelWithProjection.from_pretrained(
            MODEL, subfolder="models/image_encoder", use_safetensors=True,
        ).eval()
        self.processor = pipe.feature_extractor
        pipe.load_ip_adapter(
            MODEL, subfolder="models", weight_name="ip-adapter-plus_sd15.safetensors",
            image_encoder_folder=None,
        )

    def __call__(self, sprites):
        pixels = self.processor(images=sprites, return_tensors="pt").pixel_values
        inputs = torch.cat([torch.zeros_like(pixels[:1]), pixels])
        features = self.encoder(inputs, output_hidden_states=True).hidden_states[-2]
        # Guidance axis first, with both parents kept separate for spatial masks.
        empty = features[:1].expand_as(features[1:])
        return torch.stack([empty, features[1:]]).to("cuda", torch.float16)
