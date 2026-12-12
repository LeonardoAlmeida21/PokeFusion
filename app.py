import os
import random
from io import BytesIO
from zipfile import BadZipFile

import streamlit as st
from PIL import Image

from src.sprites import (
    BALANCED_WEIGHTS, DESIGNS, FUSION_ARCHIVE, FUSION_WEIGHTS, catalog, load_sprite, reference_fusions,
)

st.set_page_config(page_title="PokéFusion", page_icon="🧬", layout="wide")


@st.cache_resource
def load_engine():
    from src.image_gen import PokemonGenerator

    return PokemonGenerator()


def label(name):
    return name.replace("_shiny", " ✦").replace("-", " ").title()


def random_pair():
    st.session_state.first, st.session_state.second = random.sample(names, 2)


def new_seed():
    st.session_state.seed = random.randrange(2**32)


def enlarge(image, scale):
    return image.resize((96 * scale, 96 * scale), Image.Resampling.NEAREST)


def download(sprite, filename, scale):
    png = BytesIO()
    image = enlarge(sprite, scale)
    image.save(png, format="PNG")
    st.download_button(
        f"PNG · {image.width} × {image.height}", png.getvalue(),
        f"{filename}-{image.width}.png", "image/png", width="stretch", on_click="ignore",
    )


names = sorted(catalog())
st.title("PokéFusion")
st.caption("Choose two parents and compare different ways to combine their shapes and colors.")

with st.sidebar:
    st.header("Parents")
    st.button("Random pair", on_click=random_pair, width="stretch")
    first = st.selectbox("Parent A", names, index=names.index("charmander"), key="first", format_func=label)
    second = st.selectbox("Parent B", names, index=names.index("piplup"), key="second", format_func=label)
    weight = st.slider("Parent B influence (%)", 0, 100, 50, 5)
    training = "A · Original"
    balanced = BALANCED_WEIGHTS.is_file()
    if balanced and FUSION_WEIGHTS.is_file():
        weights = st.radio("Fusion weights", ["10,000 · Balanced", "320 · Pilot"], horizontal=True)
        balanced = weights == "10,000 · Balanced"
    if FUSION_WEIGHTS.is_file() or balanced:
        choices = ["A · Original", "B · Fusion LoRA", "Compare A/B"]
        if balanced:
            choices.append("Compare A–D")
        training = st.radio(
            "Training", choices,
            help="A uses the original pixel model. B adds the local fine-tune on custom fusions.",
        )
    mode = st.selectbox(
        "Design", DESIGNS if training.startswith("Compare") else [*DESIGNS, "Compare all"],
        help="Blend combines colors first. A head and B head favor one parent at the top left. "
             "Remix gives the model more freedom to redraw the shape.",
    )
    options = {}
    if training == "Compare A–D" or st.checkbox("Use both visual references (IP-Adapter)", key="visual"):
        options["visual_strength"] = st.slider("Visual guidance", 0.1, 1.0, 0.45, 0.05)
    if balanced or ("visual_strength" in options and not FUSION_WEIGHTS.is_file()):
        options["balanced"] = True
        st.caption("The prompt names the first parent as the head, except in B head mode.")
    details = st.text_input("Features to emphasize", placeholder="Optional, e.g. blue wings, flame tail", max_chars=120)
    if os.getenv("POKEFUSION_LOCAL_CATALOG") == "1":
        if details.strip():
            st.caption("Image safety check active for custom descriptions.")
        elif st.checkbox("Catalog only · skip image safety check", value=True, key="catalog_mode"):
            options["local_catalog"] = True
    seed = st.number_input("Seed", 0, 2**32 - 1, 2028, key="seed")
    st.button("Random seed", on_click=new_seed, width="stretch")
    lore = st.checkbox("Include Pokédex entry", help="Uses Gemini and requires GOOGLE_API_KEY.")
    generate = st.button("Fuse sprites", type="primary", width="stretch")

left, right = st.columns(2)
for column, name, share in [(left, first, 100 - weight), (right, second, weight)]:
    with column.container(border=True, horizontal_alignment="center"):
        st.image(enlarge(load_sprite(name), 2), caption=f"{label(name)} · {share}%")

if FUSION_ARCHIVE.is_file() and st.toggle("Show community references"):
    st.caption("Local artist references for the selected parents. Viewing them does not change generation.")
    try:
        references = reference_fusions(first, second)
    except (OSError, BadZipFile, KeyError, UnicodeError):
        st.warning("Could not read the local reference archive or its index.")
    else:
        if not references:
            st.caption("No reference for this pair in the local archive.")
        for column, (head, body, artist, png) in zip(st.columns(2), references):
            with column.container(border=True, horizontal_alignment="center"):
                st.subheader(f"{label(head)} head · {label(body)} body")
                st.image(enlarge(Image.open(BytesIO(png)), 3))
                st.text(f"Artist · {artist}")
                st.download_button(
                    "Save reference PNG", png, f"reference-{head}-{body}.png",
                    "image/png", key=f"ref-{head}-{body}", on_click="ignore",
                )

if generate:
    designs = DESIGNS if mode == "Compare all" else [mode]
    sprites = {}
    with st.spinner("Loading the sprite model on CUDA…"):
        try:
            engine = load_engine()
        except Exception as error:
            st.error(f"Could not load the model. {error}")
            st.stop()
    if training == "Compare A–D":
        plain = {**options, "visual_strength": 0.0}
        runs = [
            ("A · Original", mode, False, plain),
            ("B · Fusion LoRA", mode, True, plain),
            ("C · LoRA + IP", mode, True, options),
            ("D · IP only", mode, False, options),
        ]
    elif training == "Compare A/B":
        runs = [("A · Original", mode, False, options), ("B · Fusion LoRA", mode, True, options)]
    else:
        runs = [(d, d, training == "B · Fusion LoRA", options) for d in designs]
    for i, (title, design, use_fusions, settings) in enumerate(runs, 1):
        with st.spinner(f"Drawing {title} · {i} of {len(runs)}"):
            try:
                sprites[title] = engine.generate_fusion(
                    first, second, weight / 100, seed, design, details, use_fusions=use_fusions, **settings
                )
            except (OSError, ValueError) as error:
                st.caption(f"{title} · {error}")
    if not sprites:
        st.warning("No usable design this time. Try another design, a different seed or Compare all.")
        st.stop()

    info = "10k" if balanced else "pilot"
    if training == "A · Original":
        info = "head-body" if options.get("balanced") else "base"
    if "visual_strength" in options:
        info += f" · IP {options['visual_strength']:.2f}"
    st.session_state.result = (sprites, first, second, weight, seed, details, training, mode, info)
    st.session_state.entry = None
    if lore:
        try:
            from src.lore_gen import generate_fusion_lore

            st.session_state.entry = generate_fusion_lore(first, second)
            if not st.session_state.entry:
                st.warning("Gemini did not return an entry. Your sprites are ready.")
        except (ValueError, ImportError) as error:
            st.warning(str(error))

if "result" in st.session_state:
    sprites, a, b, mix, used_seed, notes, run_type, used_mode, info = st.session_state.result
    st.subheader(f"{label(a)} × {label(b)}")
    st.caption(f"{run_type} · {info} · {used_mode} · {100 - mix}% A / {mix}% B · seed {used_seed}")
    if notes:
        st.text(notes)
    for column, (design, sprite) in zip(st.columns(len(sprites)), sprites.items()):
        with column.container(border=True, horizontal_alignment="center"):
            st.subheader(design)
            st.image(enlarge(sprite, 3))
            variant = design if run_type.startswith("Compare") else run_type
            method = used_mode if run_type.startswith("Compare") else design
            tag = info.replace(" · IP ", "-ip")
            filename = f"{a}-{b}-{mix}-{used_seed}-{method.replace(' ', '-')}-{variant[0]}-{tag}"
            download(sprite, filename, 1)
            download(sprite, filename, 3)
    entry = st.session_state.entry
    if entry:
        st.subheader(entry["name"])
        st.write(entry["type"])
        st.write(entry["description"])
