import random
from io import BytesIO

import streamlit as st
from PIL import Image

from src.sprites import DESIGNS, catalog, load_sprite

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
    mode = st.selectbox(
        "Design", [*DESIGNS, "Compare all"],
        help="Blend combines colors first. A head and B head favor one parent at the top left. "
             "Remix gives the model more freedom to redraw the shape.",
    )
    details = st.text_input("Features to emphasize", placeholder="Optional, e.g. blue wings, flame tail", max_chars=120)
    seed = st.number_input("Seed", 0, 2**32 - 1, 2028, key="seed")
    st.button("Random seed", on_click=new_seed, width="stretch")
    lore = st.checkbox("Include Pokédex entry", help="Uses Gemini and requires GOOGLE_API_KEY.")
    generate = st.button("Fuse sprites", type="primary", width="stretch")

left, right = st.columns(2)
for column, name, share in [(left, first, 100 - weight), (right, second, weight)]:
    with column.container(border=True, horizontal_alignment="center"):
        st.image(enlarge(load_sprite(name), 2), caption=f"{label(name)} · {share}%")

if generate:
    designs = DESIGNS if mode == "Compare all" else [mode]
    sprites = {}
    with st.spinner("Loading the sprite model on CUDA…"):
        try:
            engine = load_engine()
        except Exception as error:
            st.error(f"Could not load the model. {error}")
            st.stop()
    for i, design in enumerate(designs, 1):
        with st.spinner(f"Drawing {design} · {i} of {len(designs)}"):
            try:
                sprites[design] = engine.generate_fusion(first, second, weight / 100, seed, design, details)
            except ValueError as error:
                st.caption(f"{design} · {error}")
    if not sprites:
        st.warning("No usable design this time. Try another design, a different seed or Compare all.")
        st.stop()

    st.session_state.result = (sprites, first, second, weight, seed, details)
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
    sprites, a, b, mix, used_seed, notes = st.session_state.result
    st.subheader(f"{label(a)} × {label(b)}")
    st.caption(f"Last fusion · {100 - mix}% A / {mix}% B · seed {used_seed}")
    if notes:
        st.text(notes)
    for column, (design, sprite) in zip(st.columns(len(sprites)), sprites.items()):
        with column.container(border=True, horizontal_alignment="center"):
            st.subheader(design)
            st.image(enlarge(sprite, 3))
            filename = f"{a}-{b}-{mix}-{used_seed}-{design.lower().replace(' ', '-')}"
            download(sprite, filename, 1)
            download(sprite, filename, 3)
    entry = st.session_state.entry
    if entry:
        st.subheader(entry["name"])
        st.write(entry["type"])
        st.write(entry["description"])
