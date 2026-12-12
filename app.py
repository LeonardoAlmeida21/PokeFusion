import random
from io import BytesIO

import streamlit as st
from PIL import Image

from src.sprites import catalog, load_sprite

st.set_page_config(page_title="PokéFusion", page_icon="🧬")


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


def preview(image, scale):
    return image.resize((96 * scale, 96 * scale), Image.Resampling.NEAREST)


names = sorted(catalog())
st.title("PokéFusion")
st.caption("Choose two sprites. Keep the seed fixed to compare different mixes.")

with st.sidebar:
    st.header("Parents")
    st.button("Random pair", on_click=random_pair, width="stretch")
    first = st.selectbox("Parent A", names, index=names.index("charmander"), key="first", format_func=label)
    second = st.selectbox("Parent B", names, index=names.index("piplup"), key="second", format_func=label)
    weight = st.slider("Parent B influence (%)", 0, 100, 50, 5)
    seed = st.number_input("Seed", 0, 2**32 - 1, 2028, key="seed")
    st.button("Random seed", on_click=new_seed, width="stretch")
    lore = st.checkbox("Include Pokédex entry", help="Uses Gemini and requires GOOGLE_API_KEY.")
    generate = st.button("Fuse sprites", type="primary", width="stretch")

left, right = st.columns(2)
for column, name, share in [(left, first, 100 - weight), (right, second, weight)]:
    with column.container(border=True):
        st.image(preview(load_sprite(name), 2), caption=f"{label(name)} · {share}%")

if generate:
    with st.spinner("Generating on CUDA… The first run downloads the models."):
        try:
            sprite = load_engine().generate_fusion(first, second, weight / 100, seed)
        except Exception as error:
            st.error(f"Could not generate the sprite. {error}")
            st.stop()
    st.session_state.result = (sprite, first, second, weight, seed)
    st.session_state.entry = None
    if lore:
        try:
            from src.lore_gen import generate_fusion_lore

            st.session_state.entry = generate_fusion_lore(first, second)
            if not st.session_state.entry:
                st.warning("Gemini did not return an entry. Your sprite is ready.")
        except (ValueError, ImportError) as error:
            st.warning(str(error))

if "result" in st.session_state:
    sprite, a, b, mix, used_seed = st.session_state.result
    st.subheader(f"{label(a)} × {label(b)}")
    st.caption(f"Last fusion · {100 - mix}% A / {mix}% B · seed {used_seed}")
    art, details = st.columns([3, 2])
    art.image(preview(sprite, 4))
    with details:
        png = BytesIO()
        sprite.save(png, format="PNG")
        st.download_button(
            "Download PNG", png.getvalue(), f"{a}-{b}-{mix}-{used_seed}.png", "image/png"
        )
        st.caption("96 × 96 pixels · transparent background")
        entry = st.session_state.entry
        if entry:
            st.subheader(entry["name"])
            st.write(entry["type"])
            st.write(entry["description"])
