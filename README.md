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

The two optional local fine-tunes use PEFT UNet weights with unprefixed keys and alpha equal to rank. Restart Streamlit after installing or replacing weights. The training images and experimental adapters are kept local.

| File in `models/` | Rank | Prompt shared by A and B |
| --- | --- | --- |
| `fusion-pilot.safetensors` | 8 | Names in selection order |
| `fusion-10k.safetensors` | 16 | Explicit head and body roles, reversed in B head mode |

Under **Training**, select **Compare A/B** to draw the same pair twice. **A · Original** keeps the standard pixel-art LoRA. **B · Fusion LoRA** adds the experimental adapter. The parents, design, seed, influence and feature prompt stay fixed. A filtered output is reported without retrying. You can also use either version alone with **Compare all**.

To browse your own reference archive, set `POKEFUSION_ARCHIVE` to its path or use `dataset/fusoes.zip`. Include PNG files and a UTF-8 `index.csv` with columns `file,head,body,artist`. Use the names in the local catalog. **Show community references** displays both directions when available, with artist credits and the original PNGs. Browsing does not load the diffusion model.

### Visual guidance

Enable **Use both visual references** to try [IP-Adapter Plus](https://huggingface.co/h94/IP-Adapter). The first use requires the SD 1.5 adapter and CLIP vision encoder. The encoder runs on the CPU to conserve VRAM. A and B both use the same guidance setting. Start at 0.45, then check whether the result retains distinctive traits of both parents. The spatial weights follow the design setting and the influence slider.

The default server keeps the Stable Diffusion image safety checker active. For a private local session, setting `POKEFUSION_LOCAL_CATALOG=1` before launch exposes a catalog-only checkbox that skips the check by default for fixed prompts. Uncheck it to restore filtering. Custom descriptions always use the checker. A fixed prompt cannot guarantee that every output is appropriate. Keep this option off on public or shared servers.

### Four-way evaluation

With the balanced adapter installed, select **Compare A–D** to render all four configurations. To try D separately, select **A · Original** and enable IP-Adapter. To try C, select **B · Fusion LoRA** with the balanced weights and enable IP-Adapter. D also works without any local fusion weights.

We tested 50 held-out pairs and two seeds per pair (1863 and 7654) at 50% influence using **A head**. All four configurations used explicit head and body prompts. The optional fusion LoRA was trained on 10,000 distinct fusion drawings and ordered captions, with both directions of the test pairs excluded. IP-Adapter uses the two parent sprites at inference time. The artist references were only used to evaluate these pairs.

| Variant | Additional fusion LoRA | IP-Adapter | Mean reference similarity | Images with separate regions |
| --- | --- | --- | ---: | ---: |
| A | Off | Off | 0.6975 | 9/100 |
| B | On | Off | 0.7022 | 14/100 |
| C | On | 0.45 | 0.7415 | 13/100 |
| D | Off | 0.45 | 0.7322 | 7/100 |

Similarity is the cosine between DINOv2-small embeddings of the output and the artist reference on white backgrounds. Compared with A, C and D each had higher average similarity on 39 of 50 pairs. C scored higher than D on 30 pairs. The small gap between C and D does not establish a clear winner. A separate region means a second connected group of at least 20 opaque pixels. Some sprites intentionally have floating parts. Neither measure directly evaluates anatomy or artistic quality.

### What the original gallery shows

The gallery compares [the previous generator](https://github.com/LeonardoAlmeida21/PokeFusion/tree/77a5c76) with **one manually selected design per pair**. Both versions use the same pair, seed and 50% influence, without extra feature prompts. Across these ten pairs, the model's image filter withheld 17 of 40 attempts. Each pair had at least one result. The results describe these ten development examples only.

Some designs still have awkward anatomy or favor one parent too strongly. Arcanine × Gyarados, for example, retains much more of Arcanine. Try another design or a new seed if the output is filtered or the fusion is hard to read.

### Optional Pokédex entry

Copy `.env.example` to `.env`, set `GOOGLE_API_KEY` and enable **Include Pokédex entry**. Only this option sends the parents' names and Pokédex information to Gemini. Keep the key out of Git.

Run the tests without downloading model weights or contacting Gemini.

```sh
python -m unittest discover -s tests -v
```

This educational fan project is independent of Pokémon Infinite Fusion. The [community spriting guide](https://hackmd.io/@PIF-Staff/SpritingGuidelines) informed the pixel grid and outline choices. Pokémon and the original sprites belong to their respective rights holders.
