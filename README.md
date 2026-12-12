# PokéFusion

Choose two Pokémon, set their relative influence and download a transparent **96 × 96 PNG**. The app includes regular and shiny sprites. Image generation runs locally on an NVIDIA GPU. Gemini is optional.

![Eight pairs with both source sprites, the original output and the new fusion](comparison.png)

## Run locally

Tested with Python 3.12, PyTorch 2.6.0 + CUDA 12.6 and an RTX 4070 Laptop GPU with 8 GB of VRAM. The first fusion downloads the [Stable Diffusion 1.5 weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5). The repository already contains the sprite archive and LoRA.

```sh
git clone https://github.com/LeonardoAlmeida21/PokeFusion.git
cd PokeFusion
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Install a CUDA build of PyTorch compatible with your GPU. These are the versions used for the comparison.

```sh
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Try **Charmander × Piplup** at 50% with seed **2028**. Keep the seed fixed while moving the slider to compare the influence of each sprite. A different seed redraws the fusion. The preview is enlarged with nearest-neighbor scaling. The download keeps the original pixel grid.

### Optional Pokédex entry

Copy `.env.example` to `.env`, set `GOOGLE_API_KEY` and enable **Include Pokédex entry**. Only this option sends the parents' names and Pokédex information to Gemini. Keep the key out of Git.

## How fusion works

1. Read the selected PNGs directly from `dataset/images.zip`. All 2,665 sprites are available, including 43 forms without a separate CSV entry.
2. Encode both sprites with the Stable Diffusion VAE. At 25% influence, the initial latent is 75% of A plus 25% of B. Both names remain in the prompt, even at the ends of the slider.
3. Redraw the combined latent with the existing sprite LoRA and a DPM-Solver scheduler. The generator uses 30 scheduled steps and 0.82 strength, giving 24 denoising steps.
4. Remove the outer background, keep enclosed highlights, fit the creature within 80 × 80 pixels and reduce it to at most 24 visible colors on a transparent 96 × 96 canvas.

## Comparison

The chart shows **all eight held-out pairs**, at 50% influence with seeds 2026–2033 in row order. The original generator from [ae2196a](https://github.com/LeonardoAlmeida21/PokeFusion/tree/ae2196a) used the same SD 1.5 FP16 weights and LoRA, with the PyTorch seed reset before each call. The new generator uses the same seed for that pair. Model loading is excluded from timings.

| Measure | Original | Sprite fusion |
| --- | ---: | ---: |
| Median generation time on this GPU | 5.58 s | 2.54 s |
| Mean similarity to both parents | 0.656 | 0.772 |
| Mean similarity to the less similar parent | 0.624 | 0.745 |

Similarity is the cosine between [DINOv2-small](https://huggingface.co/facebook/dinov2-small) class-token embeddings. Each sprite was placed on white at 96 × 96 and resized to 224 × 224 without cropping. The lower of the two similarities increased for all eight pairs. Background and framing affect these scores. They cannot establish whether a fusion looks convincing.

Detailed shapes can look busy or lose color, especially Arcanine × Gyarados. Some seeds trigger the model's image filter. If that happens, try a different seed. Results may vary across hardware and library versions.

Run the catalog, rendering and interface tests without loading model weights or contacting Gemini.

```sh
python -m unittest discover -s tests -v
```

This is an educational fan project. Pokémon and the original sprites belong to their respective rights holders.
