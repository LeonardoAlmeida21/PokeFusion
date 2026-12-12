# PokéFusion

Combine two Pokémon sprites on a local NVIDIA GPU. Compare four designs, steer the result with a short description and download transparent PNGs at **96 × 96** or **288 × 288**. The larger file repeats each pixel exactly three times on each axis.

![Ten pairs showing the previous version and a selected new design with its mode and seed](comparison.png)

## Run locally

Tested with Python 3.12 and an RTX 4070 Laptop GPU with 8 GB of VRAM.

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

The first generation downloads [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and [titansteng's Pokémon Sprite PixelArt 768 LoRA, hosted by inmortalkaktus](https://huggingface.co/inmortalkaktus/pokemon-sprite-pixelart-768). The older LoRA in `models/` is retained for earlier experiments.

### Use the detailed references from the comparison

The bundled ZIP covers all 2,665 forms. To reproduce the examples, download [Pokémon Showdown's sprites.zip](https://pokemonshowdown.com/files/resources/sprites.zip) and run this command from the project root, substituting the path to your copy.

```sh
python -m utils.import_sprites path/to/sprites.zip
```

The importer copies matching regular and shiny front sprites into `dataset/gen5/`. Restart the app after importing. The local comparison used 2,454 readable Showdown references. The other 211 forms fall back to the original archive. No community fusion sprites are required.

## Try a fusion

Start with **Charmander × Piplup**, 50% influence, seed **2028**. Choose **B head** for the design in the gallery. **Compare all** runs all four methods sequentially with the same seed. On the test GPU, one design usually took 5–6 seconds after loading.

| Design | How the starting image is built |
| --- | --- |
| Blend | Mix the source colors before encoding. |
| A head | Favor A in the upper left and B in the lower right. |
| B head | Reverse the spatial weighting. |
| Remix | Combine the encoded sprites uniformly and give the model more freedom to redraw them. |

The spatial bias works best on left-facing Pokémon. It does not locate anatomical landmarks. Both names remain in the prompt at every slider position. Use **Features to emphasize** for short visual cues such as `blue wings, flame tail`. The app samples the centers of the model's 8 × 8 pixel blocks, restores a dark outline and limits the result to 24 visible colors.

### Optional A/B comparison

If you have a compatible local fusion adapter, put it at `models/fusion-pilot.safetensors` and restart Streamlit. The file must contain PEFT UNet LoRA weights for this base model (unprefixed keys, rank and alpha 8). The experimental weights and training images are kept local.

Under **Training**, select **Compare A/B** to draw the same pair twice. **A · Original** keeps the standard pixel-art LoRA. **B · Fusion LoRA** adds the experimental adapter. The parents, design, seed, influence and feature prompt stay fixed. A filtered output is reported without retrying. You can also use either version alone with **Compare all**.

To browse your own reference archive, set `POKEFUSION_ARCHIVE` to its path or use `dataset/fusoes.zip`. Include PNG files and a UTF-8 `index.csv` with columns `file,head,body,artist`. Use the names in the local catalog. **Show community references** displays both directions when available, with artist credits and the original PNGs. Browsing does not load the diffusion model.

### What the comparison shows

The gallery compares [the previous generator](https://github.com/LeonardoAlmeida21/PokeFusion/tree/77a5c76) with **one manually selected design per pair**. Both versions use the same pair, seed and 50% influence, without extra feature prompts. Across these ten pairs, the model's image filter withheld 17 of 40 attempts. Each pair had at least one result. The results describe these ten development examples only.

Some designs still have awkward anatomy or favor one parent too strongly. Arcanine × Gyarados, for example, retains much more of Arcanine. Try another design or a new seed if the output is filtered or the fusion is hard to read.

### Optional Pokédex entry

Copy `.env.example` to `.env`, set `GOOGLE_API_KEY` and enable **Include Pokédex entry**. Only this option sends the parents' names and Pokédex information to Gemini. Keep the key out of Git.

Run the tests without downloading model weights or contacting Gemini.

```sh
python -m unittest discover -s tests -v
```

This educational fan project is independent of Pokémon Infinite Fusion. The [community spriting guide](https://hackmd.io/@PIF-Staff/SpritingGuidelines) informed the pixel grid and outline choices. Pokémon and the original sprites belong to their respective rights holders.
